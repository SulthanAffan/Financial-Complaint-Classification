"""Audit the exact CFPB January–February 2025 export used by Group 6."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "CCDB_Export_9_January_2025_through_February_2025.csv"
COLUMNS = ("Complaint ID", "Product", "Consumer complaint narrative")
LABELS = (
    "Checking or savings account",
    "Credit card",
    "Debt collection",
    "Mortgage",
    "Student loan",
)
REFERENCE = dict(zip(LABELS, ((23819, 17070), (15286, 6958), (40862, 15288), (3958, 2330), (4100, 2201))))
SOURCE_SHA256 = "b1a6a0d3b5f3a09723da8cce28a595342b586aa1629bbc8ed1e103cb295c8b06"
SUBSET_V2_SHA256 = "ef6fb11335835a97f68a645cc6c06eb88bbb1e7fa1364453d876e01d9d45367f"
PROTECTED = {
    SOURCE.name: SOURCE_SHA256,
    "data/complaints_subset_5000.csv": "211e9627563a5a7cd445b2ba0c6587206839ab95765c98d54f823ad1d43f70fe",
    "data/complaints_split_5000.csv": "5924a55d1ce3d86f8084f24f55cf3e2f75b3c3b9538d6aaf2bdab85576e851fa",
    "data/complaints_subset_5000_en_v2.csv": SUBSET_V2_SHA256,
    "data/complaints_split_5000_en_v2.csv": "ecfd6f6d3cd782c54b43a56e0f239741c42aea4f3468460699af5355b68e6c0b",
}
SEED = 42


class SourceRecord(NamedTuple):
    complaint_id: str
    label: str
    narrative: str
    received: str


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def experiment_path(relative):
    base = ROOT / "experiments"
    path = base / relative
    if not path.resolve().is_relative_to(base) or base.is_symlink():
        raise ValueError(f"Experiment output escapes the experiments directory: {path}")
    return path


def verify_protected(rebuilt=None):
    rebuilt = rebuilt or {}
    actual = {name: sha256(rebuilt.get(name, ROOT / name)) for name in PROTECTED}
    if mismatches := [name for name in actual if actual[name] != PROTECTED[name]]:
        raise ValueError(f"Protected source or reference file changed: {mismatches}")
    return actual


def require_new_destination(path):
    official_dirs = [ROOT / name for name in ("data", "reviews", "models", "reports")]
    if any(path.resolve().is_relative_to(directory) for directory in official_dirs):
        raise ValueError(f"Destination is in an official artifact directory: {path}")
    preserved = [SOURCE, *(file for directory in official_dirs for file in directory.glob("*") if file.is_file())]
    if path.resolve() in preserved or any(item.exists() and path.exists() and path.samefile(item) for item in preserved):
        raise ValueError(f"Destination is a protected input: {path}")


def normalized(text):
    return " ".join(text.casefold().split())


def source_records(path):
    csv.field_size_limit(16 * 1024 * 1024)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        header = next(reader)
        fields = COLUMNS + ("Date received",)
        if any(header.count(name) != 1 for name in fields):
            raise ValueError("Expected exactly one column for each of " + ", ".join(fields))
        indices = [header.index(name) for name in fields]
        for number, row in enumerate(reader, 1):
            if len(row) != len(header):
                raise ValueError(f"Wrong field count in source record {number}")
            yield SourceRecord(*(row[index] for index in indices))


def audit(path, subset=None):
    checksum = sha256(path)
    months = Counter()
    raw = Counter()
    nonempty = Counter()
    ids = set()
    matched = 0
    earliest = date.max
    latest = date.min
    for complaint_id, label, narrative, received in source_records(path):
        if not complaint_id.strip() or complaint_id in ids or not label.strip():
            raise ValueError("Source includes blank Product or blank/repeated Complaint ID")
        ids.add(complaint_id)
        if subset is not None and complaint_id in subset:
            if subset[complaint_id] != (label, narrative):
                raise ValueError(f"Subset Product or original narrative differs for {complaint_id}")
            matched += 1
        received_date = date.fromisoformat(received)
        earliest = min(earliest, received_date)
        latest = max(latest, received_date)
        months[received[:7]] += 1
        raw[label] += 1
        nonempty[label] += bool(narrative.strip())

    if subset is not None and matched != len(subset):
        raise ValueError(f"Only {matched}/{len(subset)} subset IDs matched the source")
    return {
        "source": str(path.resolve()),
        "sha256": checksum,
        "matches_reference_sha256": checksum == SOURCE_SHA256,
        "dates": [earliest.isoformat(), latest.isoformat()],
        "rows": len(ids),
        "rows_delta": len(ids) - 811019,
        "months": dict(sorted(months.items())),
        "all_filled_narratives": nonempty.total(),
        "all_products": {
            label: {"rows": raw[label], "filled_narratives": nonempty[label]} for label in sorted(raw)
        },
        "matched_subset_records": matched if subset is not None else None,
        "categories": {
            label: {
                "rows": raw[label],
                "filled_narratives": nonempty[label],
                "rows_delta": raw[label] - REFERENCE[label][0],
                "filled_delta": nonempty[label] - REFERENCE[label][1],
            }
            for label in LABELS
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    result = audit(args.source)
    print(json.dumps(result, indent=2))
    if (
        result["rows_delta"]
        or not result["matches_reference_sha256"]
        or result["dates"] != ["2025-01-01", "2025-02-28"]
        or any(row["rows_delta"] or row["filled_delta"] for row in result["categories"].values())
    ):
        raise SystemExit("Source differs from the verified CFPB export.")


if __name__ == "__main__":
    main()
