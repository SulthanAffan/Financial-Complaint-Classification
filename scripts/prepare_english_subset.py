"""Deduplicate, review language locally, and sample 1,000 English narratives per label."""

import argparse
import csv
import hashlib
import json
import math
import plistlib
import random
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_source import (
    COLUMNS, LABELS, ROOT, SEED, SOURCE, SOURCE_SHA256, SUBSET_V2_SHA256,
    experiment_path, normalized, require_new_destination, sha256, source_records,
)

SUBSET = ROOT / "data/complaints_subset_5000_en_v2.csv"
LANGUAGE_REVIEW = ROOT / "reviews/language_review_en_v2.csv"
FRAMEWORK = Path("/System/Library/Frameworks/NaturalLanguage.framework/Resources/Info.plist")
REVIEW_COLUMNS = ("Complaint ID", "decision", "reason")
DECISIONS = {"include_english", "exclude_non_english", "exclude_uncertain"}
REDACTION = re.compile(r"\b[xX]{2,}\b")
WORDS = re.compile(r"[^\W\d_]+")
ENGLISH_CUES = frozenset(
    "the and that they their there have has had was were this with from when while would could which "
    "your about not been will into before after them these those my our".split()
)
LANGUAGE_RULES = {
    "minimum_words": 5,
    "english_score": 0.85,
    "second_pass_agreement_score": 0.55,
    "minimum_english_cues": 3,
    "both_passes_non_english_score": 0.95,
    "english_cues": sorted(ENGLISH_CUES),
}
KNOWN_EXCLUSIONS = {
    "11756653": "exclude_non_english",
    "11478802": "exclude_uncertain",
    "12270032": "auto_non_english",
}

# Apple's language detector runs locally to keep narratives on this machine.
APPLE_SCORER = """
#import <Foundation/Foundation.h>
#import <NaturalLanguage/NaturalLanguage.h>

int main(void) {
    @autoreleasepool {
        NSError *error = nil;
        NSData *input = [[NSFileHandle fileHandleWithStandardInput] readDataToEndOfFile];
        NSArray *texts = [NSJSONSerialization JSONObjectWithData:input options:0 error:&error];
        if (![texts isKindOfClass:[NSArray class]]) return 2;
        NSMutableArray *scores = [NSMutableArray arrayWithCapacity:texts.count];
        NLLanguageRecognizer *recognizer = [[NLLanguageRecognizer alloc] init];
        for (NSString *text in texts) {
            @autoreleasepool {
                [recognizer reset];
                [recognizer processString:text];
                [scores addObject:[recognizer languageHypothesesWithMaximum:3]];
            }
        }
        NSData *output = [NSJSONSerialization dataWithJSONObject:scores options:0 error:&error];
        if (output == nil) return 3;
        [[NSFileHandle fileHandleWithStandardOutput] writeData:output];
    }
    return 0;
}
"""


@dataclass
class ExactGroup:
    first: tuple
    counts: Counter = field(default_factory=Counter)
    outside_label: bool = False


def clean_candidates(source):
    """Keep the first exact match unless labels conflict, even outside the five products."""
    stats = {label: Counter() for label in LABELS}
    groups = {}
    for complaint_id, label, narrative, _ in source_records(source):
        if label not in stats:
            continue
        count = stats[label]
        count["raw"] += 1
        key = normalized(narrative)
        if not key:
            count["blank_removed"] += 1
            continue
        count["filled"] += 1
        if key not in groups:
            groups[key] = ExactGroup((complaint_id, label, narrative))
        groups[key].counts[label] += 1

    for _, label, narrative, _ in source_records(source):
        if label not in stats and narrative:
            group = groups.get(normalized(narrative))
            if group is not None:
                group.outside_label = True

    candidates = []
    for group in groups.values():
        if len(group.counts) > 1 or group.outside_label:
            for label, count in group.counts.items():
                stats[label]["conflict_removed"] += count
            continue
        label = group.first[1]
        stats[label]["same_label_removed"] += group.counts[label] - 1
        stats[label]["clean"] += 1
        candidates.append(group.first)

    for label, count in stats.items():
        if count["raw"] != count["blank_removed"] + count["same_label_removed"] + count["conflict_removed"] + count["clean"]:
            raise ValueError(f"Cleaning counts do not reconcile for {label}")
    return sorted(candidates, key=lambda row: int(row[0])), stats


def score_language(texts):
    if not FRAMEWORK.is_file():
        raise RuntimeError("Live detection requires macOS NaturalLanguage and clang. Replay uses recorded results.")
    with FRAMEWORK.open("rb") as handle:
        bundle = plistlib.load(handle)
    detector = {
        "name": "Apple NaturalLanguage NLLanguageRecognizer",
        "framework_version": bundle["CFBundleShortVersionString"],
        "framework_build": bundle["CFBundleVersion"],
        "macos": subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip(),
        "macos_build": subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip(),
    }
    with TemporaryDirectory(prefix="cfpb-language-") as work:
        source = Path(work) / "recognize.m"
        program = Path(work) / "recognize"
        source.write_text(APPLE_SCORER, encoding="utf-8")
        subprocess.run(
            ["clang", "-framework", "Foundation", "-framework", "NaturalLanguage", str(source), "-o", str(program)],
            check=True,
        )
        output = subprocess.run(
            [str(program)],
            input=json.dumps(texts, ensure_ascii=False).encode("utf-8"),
            stdout=subprocess.PIPE,
            check=True,
        )
    hypotheses = json.loads(output.stdout)
    if len(hypotheses) != len(texts):
        raise ValueError("Language detector did not score every candidate")
    return detector, hypotheses


def read_language_review(path):
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if tuple(reader.fieldnames or ()) != REVIEW_COLUMNS:
            raise ValueError(f"Wrong review columns in {path}")
        decisions = {}
        for row in reader:
            complaint_id = row["Complaint ID"]
            if complaint_id in decisions or row["decision"] not in DECISIONS or not row["reason"].strip():
                raise ValueError(f"Invalid or repeated language review for {complaint_id}")
            decisions[complaint_id] = row["decision"]
        return decisions


def top_language(hypotheses):
    return min(hypotheses.items(), key=lambda pair: (-pair[1], pair[0]), default=("", 0.0))


def needs_second_pass(words, first):
    language, score = top_language(first)
    return len(words) < LANGUAGE_RULES["minimum_words"] or language != "en" or score < LANGUAGE_RULES["english_score"]


def automatic_decision(words, first, second):
    if second is None:
        return "auto_english"
    if len(words) < LANGUAGE_RULES["minimum_words"]:
        return "review"

    first_label, first_score = top_language(first)
    second_label, second_score = top_language(second)
    if second_label == "en":
        if second_score >= LANGUAGE_RULES["english_score"]:
            return "auto_english"
        if (
            first_label == "en"
            and second_score >= LANGUAGE_RULES["second_pass_agreement_score"]
            and len(ENGLISH_CUES.intersection(words)) >= LANGUAGE_RULES["minimum_english_cues"]
        ):
            return "auto_english"
    elif first_label and first_label == second_label:
        if min(first_score, second_score) >= LANGUAGE_RULES["both_passes_non_english_score"]:
            return "auto_non_english"
    return "review"


def encode_record(record):
    return (json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def read_capture(path, metadata):
    with path.open("rb") as handle:
        header = json.loads(next(handle))
        if any(header.get(key) != value for key, value in metadata.items()):
            raise ValueError("Capture metadata differs from the current source, review, or language rules")
        if header["detector"]["name"] != "Apple NaturalLanguage NLLanguageRecognizer":
            raise ValueError("Unexpected detector in capture")
        digest = hashlib.sha256()
        rows = []
        for line in handle:
            digest.update(line)
            rows.append(json.loads(line))
    if digest.hexdigest() != header["records_sha256"] or len(rows) != metadata["candidate_count"]:
        raise ValueError("Capture row checksum or record count does not match")
    return header["detector"], rows


def check_hypotheses(scores):
    if not isinstance(scores, dict) or len(scores) > 3 or any(
        not name or not isinstance(score, (float, int)) or not math.isfinite(score) or not 0 <= score <= 1
        for name, score in scores.items()
    ):
        raise ValueError("Invalid recorded language hypotheses")


def language_candidates(candidates, decisions, stats, captured=None):
    texts = [" ".join(REDACTION.sub(" ", row[2]).split()) for row in candidates]
    tokens = [WORDS.findall(text.casefold()) for text in texts]
    if captured is None:
        detector, hypotheses = score_language(texts)
        second_pass = [
            index for index, (words, scores) in enumerate(zip(tokens, hypotheses, strict=True))
            if needs_second_pass(words, scores)
        ]
        _, rescored = score_language([" ".join(tokens[index]) for index in second_pass])
        second_scores = dict(zip(second_pass, rescored, strict=True))
    else:
        detector, replay_rows = captured
        hypotheses = [row["first_hypotheses"] for row in replay_rows]
        second_scores = {
            index: row["second_hypotheses"] for index, row in enumerate(replay_rows)
            if row["second_hypotheses"] is not None
        }
    eligible = {label: [] for label in LABELS}
    queue = []
    used = set()
    records = []
    for index, record in enumerate(candidates):
        complaint_id, label, narrative = record
        counts = stats[label]
        words, scores = tokens[index], hypotheses[index]
        second = second_scores.get(index)
        check_hypotheses(scores)
        if second is not None:
            check_hypotheses(second)
        if (second is not None) != needs_second_pass(words, scores):
            raise ValueError(f"Wrong detector pass coverage for {complaint_id}")
        automatic = automatic_decision(words, scores, second)
        status = automatic
        if status == "review":
            counts["manual_review"] += 1
            status = decisions.get(complaint_id, "pending")
            if status == "pending":
                queue.append({
                    "Complaint ID": complaint_id, "Product": label, "words": len(words),
                    "hypotheses": scores, "second_hypotheses": second, "narrative": narrative,
                })
            else:
                used.add(complaint_id)
        counts[status] += 1
        if status in {"auto_english", "include_english"}:
            eligible[label].append(record)
        snapshot = {
            "complaint_id": complaint_id, "product": label, "words": len(words),
            "first_hypotheses": scores, "second_hypotheses": second, "automatic": automatic,
            "final": status,
        }
        if captured is not None and replay_rows[index] != snapshot:
            raise ValueError(f"Wrong captured ID, label, score coverage, or decision at candidate {complaint_id}")
        records.append(snapshot)
    if unused := decisions.keys() - used:
        raise ValueError(f"Review does not match the current language queue: {sorted(unused)}")
    for label, rows in eligible.items():
        stats[label]["english_eligible"] = len(rows)
        stats[label]["language_excluded"] = sum(
            stats[label][key] for key in ("auto_non_english", "exclude_non_english", "exclude_uncertain")
        )
    return detector, eligible, queue, records


def write_capture(path, metadata, records):
    require_new_destination(path)
    payload = b"".join(map(encode_record, records))
    header = dict(metadata, records_sha256=hashlib.sha256(payload).hexdigest())
    with TemporaryDirectory(dir=path.parent) as work:
        staged = Path(work) / path.name
        with staged.open("wb") as handle:
            handle.write(encode_record(header))
            handle.write(payload)
        staged.replace(path)


def save_verified_csv(path, header, rows, verify):
    with TemporaryDirectory(dir=path.parent) as work:
        staged = Path(work) / path.name
        with staged.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
        verify(staged)
        staged.replace(path)
    return verify(path)


def verify_subset(path, expected):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        if tuple(next(reader)) != COLUMNS:
            raise ValueError("Subset has incorrect columns")
        rows = [tuple(row) for row in reader]
    if rows != expected or len(rows) != 5000 or len({row[0] for row in rows}) != 5000:
        raise ValueError("Subset rows differ from the selected original source records")
    if Counter(row[1] for row in rows) != dict.fromkeys(LABELS, 1000):
        raise ValueError("Subset category counts are incorrect")
    if len({normalized(row[2]) for row in rows} - {""}) != 5000:
        raise ValueError("Subset contains empty or identical normalized narratives")
    return sha256(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--language-queue", type=Path, help="Write pending private review text here and skip sampling.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--capture-language", type=Path, help="Save the real detector results and decisions for replay.")
    mode.add_argument("--replay-language", type=Path, help="Rebuild and verify v2 using a capture, without the detector.")
    args = parser.parse_args()
    if sha256(args.source) != SOURCE_SHA256:
        raise SystemExit(f"Raw source SHA-256 does not match the verified export: {args.source}")
    candidates, stats = clean_candidates(args.source)
    if len(candidates) != 36514 or len({row[0] for row in candidates}) != len(candidates):
        raise ValueError("Expected exactly 36,514 unique candidates from the verified cleaning procedure")
    metadata = {
        "format": 1, "candidate_count": len(candidates), "source_sha256": SOURCE_SHA256,
        "review_sha256": sha256(LANGUAGE_REVIEW), "expected_subset_sha256": SUBSET_V2_SHA256,
        "language_rules": LANGUAGE_RULES,
    }
    captured = read_capture(args.replay_language, metadata) if args.replay_language else None
    detector, eligible, queue, records = language_candidates(
        candidates, read_language_review(LANGUAGE_REVIEW), stats, captured,
    )
    result = {
        "mode": "replay" if captured else "live",
        "detector": detector, "language_rules": LANGUAGE_RULES, "candidate_count": len(records),
        "counts": stats, "pending_language_review": len(queue),
    }
    if args.language_queue:
        require_new_destination(args.language_queue)
        args.language_queue.write_text(json.dumps(queue, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        return
    if queue:
        print(json.dumps(result, indent=2))
        raise SystemExit("Language review is incomplete. Use --language-queue to inspect the remaining candidates.")
    exclusions = {row["complaint_id"]: row["final"] for row in records if row["final"].startswith(("exclude_", "auto_non_"))}
    if exclusions != KNOWN_EXCLUSIONS:
        raise ValueError(f"Exclusions differ from verified v2: {exclusions}")
    rng = random.Random(SEED)
    subset = []
    for label in LABELS:
        if len(eligible[label]) < 1000:
            raise SystemExit(f"Only {len(eligible[label])} English candidates for {label}")
        subset.extend(rng.sample(eligible[label], 1000))
        stats[label]["sampled"] = 1000
    rng.shuffle(subset)
    result["source_sha256"] = sha256(args.source)
    if result["source_sha256"] != SOURCE_SHA256:
        raise SystemExit("The raw source changed during preparation.")
    rebuilt = experiment_path(SUBSET.relative_to(ROOT))
    rebuilt.parent.mkdir(parents=True, exist_ok=True)

    def verify_rebuilt(path):
        digest = verify_subset(path, subset)
        if digest != SUBSET_V2_SHA256:
            raise ValueError("Reconstructed subset does not match the protected v2 SHA-256")
        return digest

    result["subset_sha256"] = save_verified_csv(rebuilt, COLUMNS, subset, verify_rebuilt)
    if args.capture_language:
        write_capture(args.capture_language, dict(metadata, detector=detector), records)
    capture = args.capture_language or args.replay_language
    if capture:
        result["capture_sha256"] = sha256(capture)
    result["excluded_ids"] = exclusions
    result["subset"] = str(rebuilt)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
