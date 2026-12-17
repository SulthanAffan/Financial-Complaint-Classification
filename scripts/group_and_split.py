"""Group English CFPB narratives by TF-IDF and reviewed matches, then split whole groups."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

from audit_source import COLUMNS, LABELS, ROOT, SEED, SUBSET_V2_SHA256, experiment_path, normalized, require_new_destination, sha256
from prepare_english_subset import SUBSET, save_verified_csv

SPLIT_FILE = ROOT / "data/complaints_split_5000_en_v2.csv"
PAIR_REVIEW = ROOT / "reviews/near_duplicate_review_en_v2.csv"
SPLIT_COLUMNS = ("Complaint ID", "Product", "group_id", "split")
REVIEW_COLUMNS = ("left_id", "right_id", "word_score", "char_score", "decision", "reason")
REVIEW_DECISIONS = {"group", "separate", "uncertain"}
QUOTAS = {"train": 700, "validation": 150, "test": 150}
TOTAL_TARGETS = {split: quota * len(LABELS) for split, quota in QUOTAS.items()}
OLD_EXAMPLE = ("11656205", "11664454")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_subset(path=SUBSET):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        require(tuple(next(reader)) == COLUMNS, "Unexpected subset columns")
        records = [tuple(row) for row in reader]
    require(len(records) == len({row[0] for row in records}) == 5000, "Expected 5,000 unique subset IDs")
    require(Counter(row[1] for row in records) == dict.fromkeys(LABELS, 1000), "Subset is not class-balanced")
    return records


def score_pairs(texts):
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=False).fit_transform(texts)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=False).fit_transform(texts)
    require(not any(np.count_nonzero(np.diff(matrix.indptr) == 0) for matrix in (word, char)),
            "A retained narrative has an empty TF-IDF vector")

    # Both grouping and manual review require a word score of at least 0.84.
    for start in range(0, len(texts), 128):
        end = min(start + 128, len(texts))
        block = (word[start:end] @ word[start:].T).tocoo()
        keep = (block.col > block.row) & (block.data >= 0.84)
        left = block.row[keep] + start
        right = block.col[keep] + start
        char_scores = np.asarray(char[left].multiply(char[right]).sum(axis=1)).ravel()
        for i, j, word_score, char_score in zip(left, right, block.data[keep], char_scores, strict=True):
            yield (int(i), int(j)), (float(word_score), float(char_score))


def hybrid(word, char):
    return word >= 0.90 or (word >= 0.85 and char >= 0.95)


def near_threshold(word, char):
    return not hybrid(word, char) and (word >= 0.89 or (word >= 0.84 and char >= 0.94))


def read_pair_review(path, id_to_index, near_pairs):
    if not path.is_file():
        return {}
    decisions = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        require(tuple(reader.fieldnames or ()) == REVIEW_COLUMNS, f"Unexpected review columns in {path}")
        for row in reader:
            ids = (row["left_id"], row["right_id"])
            require(row["decision"] in REVIEW_DECISIONS and bool(row["reason"].strip()), f"Invalid decision for {ids}")
            require(all(value in id_to_index for value in ids), f"Pair review references an ID outside v2: {ids}")
            pair = tuple(sorted(id_to_index[value] for value in ids))
            require(pair in near_pairs and pair not in decisions, f"Unscored or repeated manual pair: {ids}")
            scores = (float(row["word_score"]), float(row["char_score"]))
            require(all(abs(a - b) <= 0.00000051 for a, b in zip(scores, near_pairs[pair], strict=True)),
                    f"Saved review scores differ from computed scores: {ids}")
            decisions[pair] = row["decision"]
    return decisions


def make_groups(edges, count):
    """Keep chains of near-duplicates together, even when the endpoints differ."""
    left, right = zip(*sorted(edges)) if edges else ([], [])
    graph = csr_matrix((np.ones(len(edges)), (left, right)), shape=(count, count))
    _, membership = connected_components(graph, directed=False)
    groups = defaultdict(list)
    for index, group in enumerate(membership):
        groups[int(group)].append(index)
    return membership, groups


def allocate(groups, labels):
    rng = random.Random(SEED)
    multi = [members for members in groups.values() if len(members) > 1]
    rng.shuffle(multi)
    multi.sort(key=len, reverse=True)
    multi_counts = Counter(labels[index] for members in multi for index in members)
    allocated = {split: Counter() for split in QUOTAS}
    assignments = {}

    def assign(members, composition):
        options = list(QUOTAS)
        rng.shuffle(options)

        def cost(split):
            current = allocated[split]
            quota = QUOTAS[split]
            total_over = max(0, current.total() + len(members) - TOTAL_TARGETS[split])
            category_over = sum(max(0, current[label] + count - quota) for label, count in composition.items())
            if len(members) == 1:
                # A singleton can fill an exact category quota without moving other groups.
                return total_over, category_over, 0
            balance = sum(
                (2 * (current[label] - multi_counts[label] * quota / 1000) + count) * count / multi_counts[label]
                for label, count in composition.items()
            )
            return total_over, category_over, balance

        split = min(options, key=cost)
        allocated[split].update(composition)
        assignments.update(dict.fromkeys(members, split))

    for members in multi:
        assign(members, Counter(labels[index] for index in members))

    singletons = defaultdict(list)
    for members in groups.values():
        if len(members) == 1:
            singletons[labels[members[0]]].append(members[0])
    for label in sorted(LABELS):
        indices = singletons[label]
        rng.shuffle(indices)
        start = 0
        for split, quota in QUOTAS.items():
            remaining = min(quota - allocated[split][label], TOTAL_TARGETS[split] - allocated[split].total())
            stop = start + max(0, remaining)
            selected = indices[start:stop]
            assignments.update(dict.fromkeys(selected, split))
            allocated[split][label] += len(selected)
            start += len(selected)
        for index in indices[start:]:
            assign([index], Counter({label: 1}))
    require(len(assignments) == len(labels), "Allocation did not include every row")
    return assignments


def verify_split(path, records, groups, assignments, matched, reviewed):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        require(tuple(next(reader)) == SPLIT_COLUMNS, "Unexpected split export columns")
        rows = list(reader)
    require(len(rows) == 5000 and all(len(row) == 4 for row in rows), "Wrong number of split rows or fields")
    by_id = {row[0]: row for row in rows}
    require(len(by_id) == 5000 and by_id.keys() == {row[0] for row in records}, "Missing or duplicate split ID")
    require(all(by_id[row[0]][1] == row[1] for row in records), "Product differs from subset")
    group_splits = defaultdict(set)
    counts = {label: Counter() for label in LABELS}
    for index, (complaint_id, label, _) in enumerate(records):
        _, _, group, split = by_id[complaint_id]
        require(group == str(groups[index]) and split == assignments[index], f"Saved assignment differs for {complaint_id}")
        group_splits[group].add(split)
        counts[label][split] += 1
    groups_crossing = sum(len(splits) > 1 for splits in group_splits.values())

    def pair_crossings(pairs):
        return sum(by_id[records[i][0]][3] != by_id[records[j][0]][3] for i, j in pairs)

    base_crossing = pair_crossings(matched)
    manual_crossing = pair_crossings(reviewed)
    require(groups_crossing == base_crossing == manual_crossing == 0, "A group or confirmed pair crosses splits")
    require(all(by_id[records[i][0]][2] == by_id[records[j][0]][2] for i, j in matched | reviewed),
            "An automatic or confirmed pair has two different group IDs")
    actual = {label: {split: values[split] for split in QUOTAS} for label, values in counts.items()}
    totals = {split: sum(values[split] for values in actual.values()) for split in QUOTAS}
    return {
        "rows": len(rows), "unique_ids": len(by_id), "matching_products": len(by_id),
        "counts": actual, "totals": totals, "exact_totals": totals == TOTAL_TARGETS,
        "exact_per_category": all(values == QUOTAS for values in actual.values()),
        "cross_split_groups": groups_crossing, "cross_split_hybrid_pairs": base_crossing,
        "cross_split_manual_pairs": manual_crossing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-queue", type=Path, help="Write pending near-threshold pairs here, without finalizing.")
    args = parser.parse_args()
    subset = experiment_path(SUBSET.relative_to(ROOT))
    output = experiment_path(SPLIT_FILE.relative_to(ROOT))
    subset_hash = sha256(subset)
    require(subset_hash == SUBSET_V2_SHA256, "Unexpected rebuilt subset checksum")
    records = read_subset(subset)
    ids = {row[0]: index for index, row in enumerate(records)}
    labels = [row[1] for row in records]
    old_pair = tuple(sorted(ids[value] for value in OLD_EXAMPLE if value in ids))
    old_scores = None
    automatic = set()
    near = {}
    for pair, scores in score_pairs([normalized(row[2]) for row in records]):
        if pair == old_pair:
            old_scores = scores
        if hybrid(*scores):
            automatic.add(pair)
        elif near_threshold(*scores):
            near[pair] = scores

    decisions = read_pair_review(PAIR_REVIEW, ids, near)
    confirmed = {pair for pair, decision in decisions.items() if decision == "group"}
    _, baseline_groups = make_groups(automatic, len(records))
    trial = allocate(baseline_groups, labels)
    group_ids, groups = make_groups(automatic | confirmed, len(records))
    assigned = allocate(groups, labels)
    crossing = {pair for pair in near if assigned[pair[0]] != assigned[pair[1]]}
    pending = crossing - decisions.keys()
    queue = [
        {
            "left_id": records[i][0], "right_id": records[j][0],
            "word_score": round(near[i, j][0], 6), "char_score": round(near[i, j][1], 6),
        }
        for i, j in sorted(pending, key=lambda pair: (records[pair[0]][0], records[pair[1]][0]))
    ]
    result = {
        "subset_sha256": subset_hash,
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "total_possible_pairs": len(records) * (len(records) - 1) // 2,
        "hybrid_pairs": len(automatic),
        "all_near_threshold_pairs": len(near),
        "initial_near_threshold_crossing": sum(trial[i] != trial[j] for i, j in near),
        "reviewed_pairs": Counter(decisions.values()),
        "pending_near_threshold_crossing": len(queue),
        "uncertain_pairs_still_crossing": sum(decisions.get(pair) == "uncertain" for pair in crossing),
        "reviewed_separate_pairs_still_crossing": sum(decisions.get(pair) == "separate" for pair in crossing),
        "groups": len(groups),
        "initial_groups": len(baseline_groups),
        "multi_member_groups": sum(len(members) > 1 for members in groups.values()),
        "largest_group": max(map(len, groups.values())),
        "old_example": {
            "ids_present_in_v2": [complaint_id for complaint_id in OLD_EXAMPLE if complaint_id in ids],
            "scores_v2_word_char": old_scores,
            "trial_splits": {records[index][0]: trial[index] for index in old_pair},
            "latest_splits": {records[index][0]: assigned[index] for index in old_pair},
            "latest_groups": {records[index][0]: int(group_ids[index]) for index in old_pair},
        },
    }
    if args.pair_queue:
        require_new_destination(args.pair_queue)
        args.pair_queue.write_text(json.dumps(queue, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        return
    if queue:
        print(json.dumps(result, indent=2))
        raise SystemExit("Near-threshold review is incomplete. Use --pair-queue to inspect the pending pairs.")
    rows = [
        (complaint_id, label, int(group_ids[index]), assigned[index])
        for index, (complaint_id, label, _) in enumerate(records)
    ]
    require(sha256(subset) == subset_hash, "Subset changed during grouping")
    result.update(save_verified_csv(
        output, SPLIT_COLUMNS, rows,
        lambda path: verify_split(path, records, group_ids, assigned, automatic, confirmed),
    ))
    result["split_file"] = str(output)
    result["split_sha256"] = sha256(output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
