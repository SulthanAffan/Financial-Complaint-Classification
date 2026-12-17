"""Train the Group 6 classifiers on train and select one using validation."""

import argparse
import csv
import json
import math
import platform
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import scipy
import sklearn
import threadpoolctl
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from audit_source import LABELS, ROOT, SEED, SUBSET_V2_SHA256, experiment_path, sha256
from group_and_split import QUOTAS, SPLIT_COLUMNS, read_subset, require
from prepare_english_subset import SUBSET

SPLIT = ROOT / "data/complaints_split_5000_en_v3.csv"
SPLIT_SHA256 = "841081a498a8ee844bedc9efa764c8c60f320b2d77001096402eb0079e709a9c"
MODEL_NAME = "validation_winner.joblib"
TFIDF = {"analyzer": "word", "ngram_range": (1, 2), "lowercase": True, "norm": "l2"}


def workflow_dirs(workflow):
    """Keep rebuilt runs independent of the official inputs."""
    if workflow == "official":
        return ROOT / "data", experiment_path(".")
    if workflow == "rebuilt":
        return experiment_path("data"), experiment_path("rebuilt")
    raise ValueError(f"Unknown workflow: {workflow}")


def add_workflow(parser):
    parser.add_argument("--workflow", choices=("official", "rebuilt"), default="official",
                        help="Select official inputs or rebuilt data/model and the corresponding experiment output.")


def input_hashes(data_dir=SUBSET.parent):
    actual = {path.name: sha256(data_dir / path.name) for path in (SUBSET, SPLIT)}
    expected = {SUBSET.name: SUBSET_V2_SHA256, SPLIT.name: SPLIT_SHA256}
    require(actual == expected, f"Training input SHA-256 mismatch: {actual}")
    return actual


def read_split_rows(data_dir, shape_error):
    """Join by complaint ID while keeping the subset's original order."""
    subset = read_subset(data_dir / SUBSET.name)
    with (data_dir / SPLIT.name).open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        require(tuple(next(reader)) == SPLIT_COLUMNS, "Unexpected split CSV header")
        rows = list(reader)
    require(len(rows) == 5000 and all(len(row) == 4 for row in rows), shape_error)
    by_id = {row[0]: row[1:] for row in rows}
    require(len(by_id) == 5000 and by_id.keys() == {row[0] for row in subset}, "Split IDs do not join one-to-one")
    return subset, by_id


def group_weights(groups):
    """Give each group a total weight of one in the sensitivity analysis."""
    sizes = Counter(groups)
    return sizes, [1.0 / sizes[group] for group in groups]


def load_train_validation(data_dir=SUBSET.parent):
    subset, by_id = read_split_rows(data_dir, "Wrong split row or field count")
    counts = {split: Counter() for split in QUOTAS}
    group_splits = defaultdict(set)
    selected = {"train": [], "validation": []}
    for complaint_id, target, narrative in subset:
        label, group_id, split = by_id[complaint_id]
        require(label == target and narrative.strip(), f"Product mismatch or empty narrative for {complaint_id}")
        require(group_id.isdecimal() and split in QUOTAS, f"Invalid group or split for {complaint_id}")
        group_splits[group_id].add(split)
        counts[split][target] += 1
        if split in selected:
            selected[split].append((narrative, target, group_id))

    require(all(counts[split] == dict.fromkeys(LABELS, quota) for split, quota in QUOTAS.items()),
            "Expected 700/150/150 rows per label")
    require(all(len(splits) == 1 for splits in group_splits.values()), "A group crosses splits")
    return selected["train"], selected["validation"], len(group_splits)


def candidates():
    return {
        "DummyClassifier": Pipeline([("classifier", DummyClassifier(strategy="most_frequent"))]),
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF)),
            ("classifier", LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=SEED)),
        ]),
        "LinearSVC": Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF)),
            ("classifier", LinearSVC(C=1.0, dual="auto", max_iter=10000, random_state=SEED)),
        ]),
    }


def warning_messages(captured):
    return list(dict.fromkeys(f"{item.category.__name__}: {item.message}" for item in captured))


def evaluate_models(train_text, train_y, val_text, val_y, weights, group_indices):
    results = []
    for name, pipeline in candidates().items():
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            pipeline.fit(train_text, train_y)
            pred = pipeline.predict(val_text)
            precision, recall, f1, support = precision_recall_fscore_support(
                val_y, pred, labels=LABELS, zero_division=0,
            )
            macro = f1_score(val_y, pred, labels=LABELS, average="macro", zero_division=0)
            weighted_macro = f1_score(
                val_y, pred, labels=LABELS, average="macro", sample_weight=weights, zero_division=0,
            )
            accuracy = accuracy_score(val_y, pred)
            matrix = confusion_matrix(val_y, pred, labels=LABELS)
        require(matrix.sum() == len(val_y) and np.array_equal(matrix.sum(axis=1), support),
                f"Confusion matrix does not reconcile for {name}")
        require(math.isclose(matrix.trace() / len(val_y), accuracy), f"Accuracy mismatch for {name}")
        results.append({
            "name": name, "pipeline": pipeline, "predictions": pred, "macro_f1": float(macro),
            "accuracy": float(accuracy), "group_weighted_macro_f1": float(weighted_macro),
            "per_label": list(zip(LABELS, precision, recall, f1, support, strict=True)),
            "confusion_matrix": matrix,
            "large_group_correct": sum(pred[i] == val_y[i] for i in group_indices),
            "warnings": warning_messages(captured),
        })
    return results


def write_table(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def metric_rows(results):
    for row in results:
        yield row["name"], row["macro_f1"], row["accuracy"], row["group_weighted_macro_f1"]


def render_report(results, winner, hashes, num_groups, group, model_sha256, reload_warnings):
    official = sorted(results, key=lambda result: -result["macro_f1"])
    weighted = sorted(results, key=lambda result: -result["group_weighted_macro_f1"])
    official_order = [result["name"] for result in official]
    weighted_order = [result["name"] for result in weighted]
    official_names = " → ".join(official_order)
    weighted_names = " → ".join(weighted_order)
    order_note = (
        f"Urutan tetap **{official_names}** dengan dan tanpa bobot."
        if official_order == weighted_order
        else f"Urutan berubah dari **{official_names}** tanpa bobot menjadi **{weighted_names}** dengan bobot."
    )
    tied = {result["name"] for result in results if result["macro_f1"] == winner["macro_f1"]}
    tie_note = ""
    if {"Logistic Regression", "LinearSVC"}.issubset(tied):
        tie_note = " Logistic Regression dipilih karena keduanya seri persis di skor terbaik, sesuai aturan proyek."
    elif len(tied) > 1:
        tie_note = f" Skor terbaik juga dicapai {', '.join(sorted(tied - {winner['name']}))}."
    dummy_label = str(results[0]["predictions"][0])
    group_total = f"{num_groups:,}".replace(",", ".")
    versions = {
        "Python": platform.python_version(), "scikit-learn": sklearn.__version__,
        "NumPy": np.__version__, "SciPy": scipy.__version__, "joblib": joblib.__version__,
        "threadpoolctl": threadpoolctl.__version__,
    }
    configuration = {
        "TF-IDF bersama": results[1]["pipeline"].named_steps["tfidf"].get_params(deep=False),
        **{
            row["name"]: row["pipeline"].named_steps["classifier"].get_params(deep=False)
            for row in results
        },
    }
    lines = [
        "# Training dan validation · Group 6",
        "",
        f"**{winner['name']}** dipilih berdasarkan macro-F1 validation tanpa bobot "
        f"sebesar **{winner['macro_f1']:.6f}**.{tie_note}",
        "",
        "## Data dan fit",
        "",
        f"Join satu-ke-satu menghasilkan 5.000 ID unik dan semua nilai Product cocok. "
        f"Setiap label punya 700 train, 150 validation, dan 150 test. "
        f"Masing-masing dari {group_total} grup berada di satu split.",
        "",
        "Ketiga model menerima 3.500 narasi train yang sama. Fitur satu-satunya adalah "
        "`Consumer complaint narrative`, dan targetnya `Product`. TF-IDF kata unigram dan bigram "
        "untuk dua classifier memakai konfigurasi identik dan dipelajari di dalam Pipeline "
        "saat fit di train. Keduanya memakai C=1. Seluruh prediksi dan metrik berasal dari validation.",
        "",
        f"Dummy memakai `most_frequent`. Kelima label punya 700 baris train, dan model yang di-fit "
        f"memprediksi **{dummy_label}** untuk semua 750 baris validation. "
        "Precision untuk label yang tidak pernah diprediksi dicatat sebagai 0 lewat `zero_division=0`.",
        "",
        "## Hasil validation",
        "",
        "| Model | Macro-F1 | Accuracy | Macro-F1 berbobot grup | Benar di grup Checking terbesar |",
        "|---|---:|---:|---:|---:|",
        *[
            f"| {row['name']} | {row['macro_f1']:.6f} | {row['accuracy']:.6f} | "
            f"{row['group_weighted_macro_f1']:.6f} | {row['large_group_correct']}/{group['checking_rows']} |"
            for row in results
        ],
        "",
        "Confusion matrix memakai baris label aktual dan kolom label prediksi. "
        "[Ringkasan metrik](validation_summary.csv) · [Metrik per label](validation_per_label.csv) · "
        "[Confusion matrix](validation_confusion_matrices.csv)",
        "",
        "## Pengaruh grup",
        "",
        f"Validation punya {group['validation_groups']} grup. Bobot per baris adalah kebalikan jumlah "
        "baris grupnya di validation, sehingga total bobot tiap grup menjadi satu. "
        f"Untuk Checking or savings account, grup `{group['id']}` mencakup {group['checking_rows']} "
        f"dari 150 contoh ({group['checking_rows'] / 150:.1%}). Dengan pembobotan, kontribusinya terhadap "
        f"bobot kelas menjadi {group['checking_weight']:.2f}/{group['class_weight']:.2f} "
        f"({group['checking_weight'] / group['class_weight']:.2%}).",
        "",
        order_note + " "
        "Peringkat resmi memakai macro-F1 tanpa bobot. Pembobotan mengubah kontribusi semua grup, "
        "termasuk pengaruh grup Checking yang besar.",
        "",
        "## Konfigurasi dan verifikasi",
        "",
        "Versi yang dipakai " + ", ".join(f"{name} {version}" for name, version in versions.items()) + ".",
        "",
        "```json",
        json.dumps(configuration, indent=2, default=str),
        "```",
        "",
        "Warning yang tercatat saat fit dan evaluasi",
        "",
        *[
            f"- {row['name']} — " + (", ".join(row["warnings"]) or "tidak ada warning")
            for row in results
        ],
        "- Load ulang pipeline — " + (", ".join(reload_warnings) or "tidak ada warning"),
        "",
        "Setelah pipeline diserialisasi dan dimuat ulang, seluruh **750 prediksi validation** "
        "identik dengan prediksi sebelum serialisasi. [Pipeline terpilih](../models/validation_winner.joblib)",
        "",
        "SHA-256 yang diverifikasi",
        "",
        *[f"- `{name}` sebelum dan sesudah run `{digest}`." for name, digest in hashes.items()],
        f"- `{MODEL_NAME}` `{model_sha256}`.",
        "",
        "Test disimpan untuk evaluasi final terpisah. Metrik tahap ini mengukur validation.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_workflow(parser)
    data_dir, output = workflow_dirs(parser.parse_args().workflow)
    hashes = input_hashes(data_dir)
    train, validation, total_groups = load_train_validation(data_dir)
    train_text, train_y, _ = zip(*train)
    val_text, val_y, val_groups = zip(*validation)
    group_sizes, weights = group_weights(val_groups)
    require(math.isclose(math.fsum(weights), len(group_sizes)), "Validation weights do not sum to one per group")
    checking = LABELS[0]
    checking_groups = Counter(group for label, group in zip(val_y, val_groups, strict=True) if label == checking)
    large_group = checking_groups.most_common(1)[0][0]
    large_indices = [
        i for i, (label, group) in enumerate(zip(val_y, val_groups, strict=True))
        if label == checking and group == large_group
    ]
    group = {
        "id": large_group, "validation_groups": len(group_sizes), "checking_rows": len(large_indices),
        "class_weight": math.fsum(weight for label, weight in zip(val_y, weights, strict=True) if label == checking),
        "checking_weight": math.fsum(weights[i] for i in large_indices),
    }

    results = evaluate_models(train_text, train_y, val_text, val_y, weights, large_indices)
    require(len(set(results[0]["predictions"])) == 1, "Dummy must make the same prediction on every row")
    winner = max(results, key=lambda row: (row["macro_f1"], row["name"] == "Logistic Regression"))
    model_path = experiment_path(output / "models" / MODEL_NAME)
    reports = experiment_path(output / "reports")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".validation-", dir=ROOT) as staging:
        work = Path(staging)
        saved_model = work / MODEL_NAME
        joblib.dump(winner["pipeline"], saved_model, compress=3)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            restored = joblib.load(saved_model)
            identical = np.array_equal(restored.predict(val_text), winner["predictions"])
        require(isinstance(restored, Pipeline) and identical, "Reloaded pipeline predictions differ")
        require(input_hashes(data_dir) == hashes, "A dataset changed during training")

        write_table(work / "validation_summary.csv",
                    ("model", "macro_f1", "accuracy", "group_weighted_macro_f1"), metric_rows(results))
        write_table(work / "validation_per_label.csv", ("model", "Product", "precision", "recall", "f1", "support"),
                    ((row["name"], *label) for row in results for label in row["per_label"]))
        write_table(work / "validation_confusion_matrices.csv", ("model", "actual_Product", *LABELS),
                    ((row["name"], label, *counts) for row in results
                     for label, counts in zip(LABELS, row["confusion_matrix"], strict=True)))
        report = render_report(results, winner, hashes, total_groups, group, sha256(saved_model), warning_messages(captured))
        (work / "validation_report.md").write_text(report, encoding="utf-8", newline="\n")
        saved_model.replace(model_path)
        for path in sorted(work.iterdir()):
            path.replace(reports / path.name)

    print((reports / "validation_summary.csv").read_text(), end="")
    print(f"Selected {winner['name']}. Reload matched {len(val_y)} validation predictions.")


if __name__ == "__main__":
    main()
