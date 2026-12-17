"""Shared CSV, validation, and inference logic for the local demo."""

import csv
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from scripts.audit_source import LABELS

MODEL_PATH = Path(__file__).resolve().parent / "models" / "validation_winner.joblib"
MODEL_SHA256 = "d7d2d0d2523b43ad49c26ba80b3259e03afdad4b6c50f770822085179d07f02f"
MAX_BYTES = 10_000_000
MAX_ROWS = 5_000
MAX_CHARS = 30_000
PROCESSED = "Processed"
UNPROCESSED = "Unprocessed"

# Flag long narratives per row instead of rejecting the whole upload.
csv.field_size_limit(max(csv.field_size_limit(), MAX_BYTES))


class CsvInputError(ValueError):
    """An uploaded CSV cannot be processed."""


class ModelError(RuntimeError):
    """The verified demo model cannot be loaded."""


@dataclass(frozen=True)
class Prediction:
    product: str
    status: str
    reason: str = ""


def load_pipeline(path=MODEL_PATH):
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise ModelError("The model file could not be read. Check models/validation_winner.joblib.") from exc
    if hashlib.sha256(payload).hexdigest() != MODEL_SHA256:
        raise ModelError("The model checksum (SHA-256) does not match the verified LinearSVC pipeline.")
    pipeline = joblib.load(io.BytesIO(payload))
    if not isinstance(pipeline, Pipeline) or not isinstance(pipeline.named_steps.get("classifier"), LinearSVC):
        raise ModelError("The model file does not contain the expected LinearSVC pipeline.")
    return pipeline


def feature_predictions(pipeline, texts):
    """Classify only rows that activate the fitted vocabulary, in original order."""
    vectors = pipeline.named_steps["tfidf"].transform(texts)
    active = np.flatnonzero(np.diff(vectors.indptr))
    labels = [None] * len(texts)
    if len(active):
        predictions = pipeline.named_steps["classifier"].predict(vectors[active])
        for index, label in zip(active, predictions, strict=True):
            labels[index] = str(label)
    return labels


def top_features(pipeline):
    classifier = pipeline.named_steps["classifier"]
    features = pipeline.named_steps["tfidf"].get_feature_names_out()
    if tuple(classifier.classes_) != tuple(LABELS) or classifier.coef_.shape != (len(LABELS), len(features)):
        raise ModelError("Model labels or coefficients do not match the five product categories.")
    rows = []
    for label, weights in zip(classifier.classes_, classifier.coef_, strict=True):
        for rank, index in enumerate(np.argsort(-weights, kind="stable")[:12], 1):
            if weights[index] <= 0:
                raise ModelError("The model has fewer than 12 positive features for this category.")
            rows.append((label, rank, features[index], weights[index]))
    return pd.DataFrame(rows, columns=["Product", "Rank", "Feature", "Coefficient"])


def predict_narratives(texts, predict):
    """Pass valid inputs through unchanged, preserving positions of skipped inputs."""
    results = []
    valid_texts = []
    valid_positions = []
    for index, text in enumerate(texts):
        if not text:
            results.append(Prediction("", UNPROCESSED, "The narrative is empty."))
        elif not text.strip():
            results.append(Prediction("", UNPROCESSED, "The narrative contains only whitespace."))
        elif len(text) > MAX_CHARS:
            results.append(Prediction("", UNPROCESSED, "The narrative exceeds 30,000 characters."))
        else:
            valid_positions.append(index)
            valid_texts.append(text)
            results.append(None)
    if valid_texts:
        predictions = predict(valid_texts)
        for position, label in zip(valid_positions, predictions, strict=True):
            if label is None:
                results[position] = Prediction("", UNPROCESSED, "No terms match the model’s TF-IDF vocabulary.")
            else:
                results[position] = Prediction(str(label), PROCESSED)
    return results


def parse_csv(payload):
    """Read UTF-8 CSV values as text, including leading zeroes and empty fields."""
    if len(payload) > MAX_BYTES:
        raise CsvInputError("The file exceeds the 10 MB limit (10,000,000 bytes).")
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CsvInputError("The file could not be decoded. Save it as a UTF-8 CSV.") from exc
    if "\x00" in text:
        raise CsvInputError("The CSV contains a null character. Export it again as a UTF-8 CSV.")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    rows = []
    try:
        header = next(reader, [])
        has_blank_name = any(not name.strip() for name in header)
        has_duplicates = len(set(header)) != len(header)
        if not header or has_blank_name or has_duplicates:
            raise CsvInputError("Include a header with a unique, nonempty name for each column.")
        for number, row in enumerate(reader, start=1):
            if number > MAX_ROWS:
                raise CsvInputError("The CSV exceeds the limit of 5,000 data rows, excluding the header.")
            if not row:
                row = [""] * len(header)
            if len(row) != len(header):
                raise CsvInputError(f"Data row {number} has a different number of columns from the header.")
            rows.append(row)
    except csv.Error as exc:
        raise CsvInputError(f"Malformed CSV near line {reader.line_num}. Check the quotes and commas.") from exc
    if not rows:
        raise CsvInputError("The CSV contains only a header. Add at least one data row.")
    return pd.DataFrame(rows, columns=header, dtype=str)


def annotate_batch(frame, narrative_column, predict):
    results = predict_narratives(frame[narrative_column], predict)
    output = frame.copy()
    for base, values in (
        ("Predicted Product", [result.product for result in results]),
        ("Status", [result.status for result in results]),
        ("Reason", [result.reason for result in results]),
    ):
        column = base
        suffix = 2
        while column in output.columns:
            column = f"{base} ({suffix})"
            suffix += 1
        output[column] = values
    return output


def category_counts(output):
    product_column, status_column, _ = output.columns[-3:]
    counts = output[product_column].value_counts()
    totals = [int(counts.get(label, 0)) for label in LABELS]
    totals.append(int(output[status_column].eq(UNPROCESSED).sum()))
    return pd.DataFrame({
        "Category": [*LABELS, UNPROCESSED],
        "Count": totals,
    })


def filter_results(output, product=None, status=None):
    product_column, status_column, _ = output.columns[-3:]
    if product is not None:
        output = output.loc[output[product_column].eq(product)]
    if status is not None:
        output = output.loc[output[status_column].eq(status)]
    return output


def download_csv(output):
    return output.to_csv(index=False, lineterminator="\r\n").encode("utf-8")
