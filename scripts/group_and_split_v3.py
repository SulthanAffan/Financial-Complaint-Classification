"""Review token-order and containment matches and export the verified v3 split."""

import argparse
import csv
import json
import math
import platform
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import scipy
import sklearn
from scipy.sparse import csr_matrix

from audit_source import (
    LABELS, ROOT, SEED, SOURCE, audit, experiment_path, normalized, require_new_destination, sha256, verify_protected,
)
from group_and_split import (
    PAIR_REVIEW, QUOTAS, SPLIT_COLUMNS, SPLIT_FILE, allocate, hybrid, make_groups,
    near_threshold, read_pair_review, read_subset, require, score_pairs, verify_split,
)
from prepare_english_subset import LANGUAGE_REVIEW, SUBSET, save_verified_csv

REVIEW = ROOT / "reviews/near_duplicate_review_en_v3.csv"
TOKENS = re.compile(r"[a-z0-9]+")
EXAMPLES = (
    ("11419793", "11512521"), ("11666243", "11664985"),
    ("11365422", "11365450"), ("11666750", "11651648"), ("11664454", "11656205"),
)
EVIDENCE_FIELDS = (
    "left_id", "right_id", "methods", "token_score", "overlap_chars", "contained_id",
    "word_score", "char_score", "v2_decision",
)
REVIEW_COLUMNS = EVIDENCE_FIELDS + ("decision", "reviewer", "reason")


def token_matches(tokens):
    # Count repeated tokens separately to bound how many can match in order.
    vocabulary = {}
    indices = []
    pointers = [0]
    lengths = np.asarray([len(row) for row in tokens], dtype=np.int64)
    empty = np.flatnonzero(lengths == 0).tolist()
    for row in tokens:
        for token, count in Counter(row).items():
            for occurrence in range(count):
                key = (token, occurrence)
                indices.append(vocabulary.setdefault(key, len(vocabulary)))
        pointers.append(len(indices))
    matrix = csr_matrix(
        (np.ones(len(indices), dtype=np.int32), indices, pointers),
        shape=(len(tokens), len(vocabulary)),
    )
    matrix.sort_indices()
    matches = {
        (i, j): SequenceMatcher(None, tokens[i], tokens[j], autojunk=False).ratio()
        for i, j in combinations(empty, 2)
    }
    exact_calls = len(matches)
    for start in range(0, len(tokens), 128):
        end = min(start + 128, len(tokens))
        intersection = (matrix[start:end] @ matrix[start:].T).tocoo()
        left, right = intersection.row + start, intersection.col + start
        # 2 * shared / total >= 0.95, using exact integer arithmetic.
        shared = intersection.data.astype(np.int64, copy=False)
        keep = (left < right) & (40 * shared >= 19 * (lengths[left] + lengths[right]))
        for i, j in zip(left[keep].tolist(), right[keep].tolist(), strict=True):
            exact_calls += 1
            score = SequenceMatcher(None, tokens[i], tokens[j], autojunk=False).ratio()
            if score >= 0.95:
                matches[i, j] = score
    return matches, exact_calls


def containment_matches(texts):
    matches = {}
    ordered = sorted(range(len(texts)), key=lambda index: (len(texts[index]), index))
    for position, short in enumerate(ordered):
        needle = texts[short]
        for long in ordered[position + 1:]:
            offset = texts[long].find(needle)
            if offset >= 0:
                matches[tuple(sorted((short, long)))] = (short, len(needle), offset)
    return matches


def read_v2_split(records, path):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        require(tuple(reader.fieldnames or ()) == SPLIT_COLUMNS, "Invalid v2 split header")
        rows = list(reader)
    by_id = {row["Complaint ID"]: row for row in rows}
    require(len(rows) == len(by_id) == len(records), "V2 split has missing or duplicate IDs")
    require(all(by_id[row[0]]["Product"] == row[1] for row in records), "V2 Product does not match subset")
    assignments = {index: by_id[row[0]]["split"] for index, row in enumerate(records)}
    groups = {index: by_id[row[0]]["group_id"] for index, row in enumerate(records)}
    require(set(assignments.values()) == QUOTAS.keys(), "V2 contains an unknown or missing split")
    require(all(len(sizes) == 1 for sizes in split_memberships(groups, assignments).values()), "V2 group crosses splits")
    return groups, assignments


def split_memberships(groups, assigned):
    result = defaultdict(set)
    for index, group in groups.items():
        result[group].add(assigned[index])
    return result


def evidence_row(pair, records, token, contained, near, history):
    i, j = pair
    methods = []
    if pair in token:
        methods.append("token_order")
    if pair in contained:
        methods.append("containment")
    if pair in near:
        methods.append("cosine_review")
    shorter, length, _ = contained.get(pair, (None, None, None))
    return {
        "left_id": records[i][0], "right_id": records[j][0], "methods": "|".join(methods),
        "token_score": f"{token[pair]:.9f}" if pair in token else "",
        "overlap_chars": str(length) if length is not None else "",
        "contained_id": records[shorter][0] if shorter is not None else "",
        "word_score": f"{near[pair][0]:.6f}" if pair in near else "",
        "char_score": f"{near[pair][1]:.6f}" if pair in near else "",
        "v2_decision": history.get(pair, ""),
    }


def v3_decisions(path, index, evidence):
    if not path.is_file():
        return {}
    decisions = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        require(tuple(reader.fieldnames or ()) == REVIEW_COLUMNS, "Invalid v3 review header")
        for row in reader:
            pair = tuple(sorted(index[row[key]] for key in ("left_id", "right_id")))
            require(pair in evidence and pair not in decisions, f"Unmatched or duplicate v3 review: {pair}")
            require(all(row[key] == evidence[pair][key] for key in EVIDENCE_FIELDS), f"Evidence changed for review: {pair}")
            require(row["decision"] in {"group", "separate"} and row["reviewer"].strip() and row["reason"].strip(),
                    f"Incomplete review: {row['left_id']} / {row['right_id']}")
            decisions[pair] = row
    return decisions


def concentration(groups, assigned, labels):
    result = {}
    for split in QUOTAS:
        rows = [index for index, partition in assigned.items() if partition == split]
        whole_sizes = Counter(groups[index] for index in rows)
        per_label = {}
        for label in LABELS:
            sizes = Counter(groups[index] for index in rows if labels[index] == label)
            largest = max(sizes.values(), default=0)
            total = sizes.total()
            per_label[label] = {
                "rows": total, "groups": len(sizes), "largest_group_rows": largest,
                "largest_group_share": largest / total if total else None,
                "size_histogram": dict(sorted(Counter(sizes.values()).items())),
            }
        result[split] = {
            "rows": len(rows), "groups": len(whole_sizes),
            "size_histogram": dict(sorted(Counter(whole_sizes.values()).items())), "labels": per_label,
        }
    return result


def lengths_summary(numbers):
    ordered = sorted(numbers)
    return {
        "min": ordered[0], "median": median(ordered),
        "p95_nearest_rank": ordered[math.ceil(0.95 * len(ordered)) - 1], "max": ordered[-1],
    }


def eda(records, texts, tokens, assigned):
    result = {}
    for label in LABELS:
        indices = [index for index, row in enumerate(records) if row[1] == label]
        result[label] = {
            "count": len(indices),
            "normalized_characters": lengths_summary(len(texts[index]) for index in indices),
            "ascii_tokens": lengths_summary(len(tokens[index]) for index in indices),
        }
    result["by_split"] = {
        split: {
            "normalized_characters": lengths_summary(len(texts[i]) for i in assigned if assigned[i] == split),
            "ascii_tokens": lengths_summary(len(tokens[i]) for i in assigned if assigned[i] == split),
        }
        for split in QUOTAS
    }
    return result


def count_crossing(pairs, assignment):
    return sum(assignment[i] != assignment[j] for i, j in pairs)


def write_json(path, data):
    require_new_destination(path)
    with TemporaryDirectory(dir=path.parent) as work:
        staged = Path(work) / path.name
        with staged.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-queue", type=Path, help="Write pending review evidence without saving a split.")
    args = parser.parse_args()
    subset = experiment_path(SUBSET.relative_to(ROOT))
    split_v2 = experiment_path(SPLIT_FILE.relative_to(ROOT))
    rebuilt = {SUBSET.relative_to(ROOT).as_posix(): subset, SPLIT_FILE.relative_to(ROOT).as_posix(): split_v2}
    output = experiment_path("data/complaints_split_5000_en_v3.csv")
    audit_output = experiment_path("reports/dataset_audit_v3.json")
    before = verify_protected(rebuilt)
    history_checksums = {path.relative_to(ROOT).as_posix(): sha256(path) for path in (LANGUAGE_REVIEW, PAIR_REVIEW)}
    records = read_subset(subset)
    index = {row[0]: i for i, row in enumerate(records)}
    texts = [normalized(row[2]) for row in records]
    require(all(texts) and len(set(texts)) == len(records), "Subset has blank or identical normalized texts")
    v2_groups, v2_assigned = read_v2_split(records, split_v2)
    labels = [row[1] for row in records]
    tokens = [TOKENS.findall(text) for text in texts]

    token, exact_calls = token_matches(tokens)
    contained = containment_matches(texts)
    extra = token.keys() | contained.keys()
    automatic = set()
    near = {}
    for pair, scores in score_pairs(texts):
        if hybrid(*scores):
            automatic.add(pair)
        elif near_threshold(*scores):
            near[pair] = scores
    history = read_pair_review(PAIR_REVIEW, index, near)
    historic_confirmed = {pair for pair, decision in history.items() if decision == "group"}
    require(all(v2_groups[i] == v2_groups[j] for i, j in automatic | historic_confirmed),
            "V2 groups are inconsistent with their verified automatic or manual pairs")
    different_v2 = {(i, j) for i, j in extra if v2_groups[i] != v2_groups[j]}
    evidence = {pair: evidence_row(pair, records, token, contained, near, history) for pair in extra | near.keys()}
    reviewed = v3_decisions(REVIEW, index, evidence)
    manual = dict(history)
    for pair, review in reviewed.items():
        manual[pair] = review["decision"]
    confirmed = {pair for pair, decision in manual.items() if decision == "group"}
    membership, groups = make_groups(automatic | confirmed, len(records))
    assigned = allocate(groups, labels)
    checkpoints = {
        "hybrid_cosine": automatic, "v2_cosine_band": near, "token_order": token, "containment": contained,
    }
    crossing = {(i, j) for i, j in evidence if assigned[i] != assigned[j]}
    pending = (different_v2 - reviewed.keys()) | (crossing - manual.keys())
    pending |= {pair for pair, decision in manual.items() if decision == "uncertain"}
    queue = [
        dict(evidence[pair], v2_same_split=v2_assigned[pair[0]] == v2_assigned[pair[1]],
             v3_same_split=assigned[pair[0]] == assigned[pair[1]])
        for pair in sorted(pending)
    ]
    examples = []
    for left, right in EXAMPLES:
        pair = tuple(sorted((index[left], index[right])))
        i, j = pair
        examples.append({
            **evidence.get(pair, {"left_id": left, "right_id": right}),
            "v2_groups": [v2_groups[i], v2_groups[j]],
            "v2_splits": [v2_assigned[i], v2_assigned[j]],
            "v3_groups": [int(membership[i]), int(membership[j])],
            "v3_splits": [assigned[i], assigned[j]],
        })
        if pair in contained:
            short, _, offset = contained[pair]
            examples[-1].update(containment_offset=offset, containing_chars=len(texts[j if short == i else i]))
    with PAIR_REVIEW.open(encoding="utf-8", newline="") as handle:
        old_reasons = {
            tuple(sorted(index[row[key]] for key in ("left_id", "right_id"))): row["reason"]
            for row in csv.DictReader(handle)
        }
    separate_pairs = [
        dict(evidence[pair], reason=reviewed[pair]["reason"] if pair in reviewed else old_reasons[pair],
             v3_crossing=pair in crossing)
        for pair in sorted(manual) if manual[pair] == "separate"
    ]
    result = {
        "seed": SEED,
        "versions": {
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "pair_counts": {name: len(pairs) for name, pairs in checkpoints.items()},
        "unordered_pairs": len(records) * (len(records) - 1) // 2,
        "sequence_matcher_exact_calls": exact_calls,
        "extra_methods_union": len(extra),
        "extra_methods_between_v2_groups": len(different_v2),
        "extra_between_v2_groups_by_method": {
            "token_order": len(different_v2 & token.keys()), "containment": len(different_v2 & contained.keys()),
        },
        "crossing_v2": {name: count_crossing(pairs, v2_assigned) for name, pairs in checkpoints.items()},
        "crossing_v3": {name: count_crossing(pairs, assigned) for name, pairs in checkpoints.items()},
        "examples": examples,
        "v3_review_totals": dict(Counter(row["decision"] for row in reviewed.values())),
        "v2_review_changes": [
            row for pair, row in reviewed.items() if pair in history and row["decision"] != history[pair]
        ],
        "active_confirmed_pairs": len(confirmed),
        "pending": len(queue),
        "reviewed_separate_pairs": separate_pairs,
        "deliberately_separate_crossing": [row for row in separate_pairs if row["v3_crossing"]],
        "groups": len(groups),
    }
    if args.pair_queue:
        write_json(args.pair_queue, queue)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    require(not queue, "Review incomplete. Use --pair-queue to list undecided candidates.")
    old_left, old_right = EXAMPLES[-1]
    require(membership[index[old_left]] == membership[index[old_right]], "Confirmed v2 reference pair was separated")
    source_audit = audit(SOURCE, {row[0]: (row[1], row[2]) for row in records})
    require(source_audit["matches_reference_sha256"] and source_audit["rows_delta"] == 0, "Raw source verification failed")
    audit_output.parent.mkdir(parents=True, exist_ok=True)
    require(verify_protected(rebuilt) == before, "Protected file changed before split export")
    rows = [
        (complaint_id, label, int(membership[i]), assigned[i]) for i, (complaint_id, label, _) in enumerate(records)
    ]
    result["verified_split"] = save_verified_csv(
        output, SPLIT_COLUMNS, rows,
        lambda path: verify_split(path, records, membership, assigned, automatic, confirmed),
    )
    # Audit the assignments read back from disk.
    with output.open(encoding="utf-8", newline="") as handle:
        saved = {row["Complaint ID"]: row["split"] for row in csv.DictReader(handle)}
    saved_assigned = {i: saved[row[0]] for i, row in enumerate(records)}
    require(saved_assigned == assigned, "Saved split assignments differ")
    result["crossing_v3"] = {name: count_crossing(pairs, saved_assigned) for name, pairs in checkpoints.items()}
    result["concentration_v2"] = concentration(v2_groups, v2_assigned, labels)
    result["concentration_v3"] = concentration(dict(enumerate(map(int, membership))), saved_assigned, labels)
    result["lengths"] = eda(records, texts, tokens, saved_assigned)
    result["source_audit"] = source_audit
    result["checksums"] = {
        "protected_before": before, "protected_after": verify_protected(rebuilt), "historical_reviews": history_checksums,
        "review_v3": sha256(REVIEW), "split_v3": sha256(output),
    }
    require(result["checksums"]["protected_after"] == before, "Protected file changed during export")
    require(all(sha256(ROOT / name) == expected for name, expected in history_checksums.items()),
            "Historical review changed during export")
    write_json(audit_output, result)
    print(json.dumps({"split": str(output), "audit": str(audit_output), "verified": result["verified_split"],
                      "crossing": result["crossing_v3"], "sha256": result["checksums"]["split_v3"]}, indent=2))


if __name__ == "__main__":
    main()
