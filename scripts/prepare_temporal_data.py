"""Build a separate January-to-February experiment without reusing official subset IDs."""
import csv
import json
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.model_selection import StratifiedGroupKFold

from audit_source import (
    LABELS, ROOT, SEED, SOURCE, SOURCE_SHA256, SUBSET_V2_SHA256, experiment_path,
    normalized, require_new_destination, sha256, source_records,
)
from group_and_split import hybrid, make_groups, near_threshold, read_subset, require, score_pairs
from group_and_split_v3 import TOKENS, containment_matches, token_matches
from prepare_english_subset import (
    LANGUAGE_REVIEW, LANGUAGE_RULES, SUBSET, clean_candidates, language_candidates, read_capture,
    read_language_review,
)

CAPTURE = ROOT / "reports/language_detection_v2.jsonl"
JAN = "2025-01"
FEB = "2025-02"
JAN_PER_LABEL = 450
FEB_CANDIDATES_PER_LABEL = 250
FEB_TEST_PER_LABEL = 150
FIELDS = ("Complaint ID", "Product", "Date received", "Consumer complaint narrative", "group_id", "split")


def eligible_rows():
    require(sha256(SOURCE) == SOURCE_SHA256, "Source checksum differs from verified export.")
    require(sha256(SUBSET) == SUBSET_V2_SHA256, "Official subset checksum differs.")
    previously_sampled = {row[0] for row in read_subset()}
    candidates, stats = clean_candidates(SOURCE)
    metadata = {
        "format": 1, "candidate_count": 36514, "source_sha256": SOURCE_SHA256,
        "review_sha256": sha256(LANGUAGE_REVIEW), "expected_subset_sha256": SUBSET_V2_SHA256,
        "language_rules": LANGUAGE_RULES,
    }
    captured = read_capture(CAPTURE, metadata)
    _, eligible, queue, _ = language_candidates(candidates, read_language_review(LANGUAGE_REVIEW), stats, captured)
    require(not queue, "Language review replay is incomplete.")
    fresh = {row[0] for rows in eligible.values() for row in rows} - previously_sampled
    dates = {row.complaint_id: row.received for row in source_records(SOURCE) if row.complaint_id in fresh}
    require(set(dates) == fresh, "Could not join all eligible rows to their receipt dates.")
    pool = {(month, label): [] for month in (JAN, FEB) for label in LABELS}
    for label, rows in eligible.items():
        for complaint_id, _, narrative in rows:
            if complaint_id in fresh:
                received = dates[complaint_id]
                pool[received[:7], label].append((complaint_id, label, received, narrative))
    return pool, previously_sampled


def sample_candidates(pool):
    rng = random.Random(SEED)
    selected = []
    for month, quota in ((JAN, JAN_PER_LABEL), (FEB, FEB_CANDIDATES_PER_LABEL)):
        for label in LABELS:
            rows = pool[month, label]
            require(len(rows) >= quota, f"Not enough eligible {month} examples for {label}: {len(rows)}.")
            selected.extend(rng.sample(rows, quota))
    return selected


def group_candidates(rows):
    texts = [normalized(row[3]) for row in rows]
    require(len(set(texts)) == len(texts), "Candidate sample contains duplicate normalized text.")
    cosine = {
        pair for pair, scores in score_pairs(texts)
        if hybrid(*scores) or near_threshold(*scores)
    }
    order, _ = token_matches([TOKENS.findall(text) for text in texts])
    contained = containment_matches(texts)
    edges = cosine | order.keys() | contained.keys()
    membership, _ = make_groups(edges, len(rows))
    return membership, {
        "cosine_including_near_threshold": len(cosine),
        "token_order": len(order),
        "containment": len(contained),
        "union": len(edges),
        "cross_month_pairs": sum(rows[i][2][:7] != rows[j][2][:7] for i, j in edges),
    }


def assign_splits(rows, membership):
    jan_indices = [i for i, row in enumerate(rows) if row[2].startswith(JAN)]
    jan_groups = {int(membership[i]) for i in jan_indices}
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    labels = [rows[i][1] for i in jan_indices]
    groups = [int(membership[i]) for i in jan_indices]
    position_train, position_val = next(splitter.split(jan_indices, labels, groups))
    assignment = {jan_indices[int(i)]: "train" for i in position_train}
    assignment.update({jan_indices[int(i)]: "validation" for i in position_val})

    # Exclude February rows linked to January before sampling the holdout.
    feb = {label: [] for label in LABELS}
    purged = Counter()
    for i, row in enumerate(rows):
        label, received = row[1:3]
        if not received.startswith(FEB):
            continue
        if int(membership[i]) in jan_groups:
            purged[label] += 1
        else:
            feb[label].append(i)
    rng = random.Random(SEED)
    for label, pool in feb.items():
        require(len(pool) >= FEB_TEST_PER_LABEL, f"Too few {label} test cases after similarity purge: {len(pool)}.")
        assignment.update({i: "test" for i in rng.sample(pool, FEB_TEST_PER_LABEL)})
    return assignment, {label: purged[label] for label in LABELS}


def verify_split(export, previously_sampled):
    ids = [row[0] for row in export]
    require(len(set(ids)) == len(ids), "Duplicate IDs in new split.")
    require(not set(ids) & previously_sampled, "Official subset IDs must stay excluded.")
    groups = {}
    distribution = {split: Counter() for split in ("train", "validation", "test")}
    for _, label, date, _, group, split in export:
        require(date.startswith(FEB if split == "test" else JAN), "A row is in the wrong month.")
        require(groups.setdefault(group, split) == split, "A detected group crosses partitions.")
        distribution[split][label] += 1
    require(all(set(counts) == set(LABELS) for counts in distribution.values()), "A split lacks a target label.")
    require(distribution["test"] == dict.fromkeys(LABELS, FEB_TEST_PER_LABEL), "Test quota mismatch.")
    return {split: dict(counts) for split, counts in distribution.items()}


def main():
    pool, previously_sampled = eligible_rows()
    rows = sample_candidates(pool)
    membership, match_counts = group_candidates(rows)
    assignment, purged = assign_splits(rows, membership)
    export = [(*rows[i], int(membership[i]), assignment[i]) for i in sorted(assignment)]
    distribution = verify_split(export, previously_sampled)
    output = experiment_path("temporal_probe")
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "split.csv"
    audit_path = output / "split_audit.json"
    for path in (destination, audit_path):
        require_new_destination(path)
    with TemporaryDirectory(prefix=".temporal-data-", dir=output) as temporary:
        staging = Path(temporary)
        csv_stage = staging / "split.csv"
        with csv_stage.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(FIELDS)
            writer.writerows(export)
        with csv_stage.open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            require(tuple(next(reader)) == FIELDS, "Split header mismatch.")
            verify_split(list(reader), previously_sampled)
        audit = {
            "seed": SEED, "source_sha256": SOURCE_SHA256, "official_subset_sha256": SUBSET_V2_SHA256,
            "split_sha256": sha256(csv_stage), "excluded_official_ids": len(previously_sampled),
            "eligible_after_official_id_exclusion": {
                month: {label: len(pool[month, label]) for label in LABELS} for month in (JAN, FEB)
            },
            "candidate_sample_per_class": {JAN: JAN_PER_LABEL, FEB: FEB_CANDIDATES_PER_LABEL},
            "similarity_pairs": match_counts, "february_rows_purged_by_class": purged,
            "final_counts": distribution,
        }
        audit_stage = staging / "split_audit.json"
        audit_stage.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        csv_stage.replace(destination)
        audit_stage.replace(audit_path)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
