"""Compare January-trained classifiers on a February holdout with selective prediction."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC

from audit_source import LABELS, SEED, SUBSET_V2_SHA256, experiment_path, require_new_destination, sha256
from group_and_split import read_subset, require
from prepare_english_subset import SUBSET
from prepare_temporal_data import FIELDS, verify_split
from temporal_review import accept_predictions, choose_threshold, top_two_margin
from train_validate import candidates

ENCODER = "distilbert/distilbert-base-uncased"
REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
MAX_TOKENS = 128
BATCH_SIZE = 24


def load_split(output):
    split_file = output / "split.csv"
    audit = json.loads((output / "split_audit.json").read_text(encoding="utf-8"))
    require(sha256(split_file) == audit["split_sha256"], "Split differs from split audit.")
    require(sha256(SUBSET) == SUBSET_V2_SHA256, "Official subset differs from its protected hash.")
    old_ids = {row[0] for row in read_subset()}
    with split_file.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        require(tuple(next(reader)) == FIELDS, "Unexpected temporal split columns.")
        rows = list(reader)
    require(verify_split(rows, old_ids) == audit["final_counts"], "Split counts differ from audit.")
    return {name: [row for row in rows if row[-1] == name] for name in ("train", "validation", "test")}, audit


def encode_texts(texts, tokenizer, encoder, device):
    import torch
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(texts), BATCH_SIZE):
            batch = tokenizer(
                texts[start:start + BATCH_SIZE], return_tensors="pt",
                padding=True, truncation=True, max_length=MAX_TOKENS,
            ).to(device)
            hidden = encoder(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            chunks.append(((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)).cpu().numpy())
            if start % (BATCH_SIZE * 20) == 0:
                print(f"Encoded {min(start + BATCH_SIZE, len(texts))}/{len(texts)} narratives.", flush=True)
    return np.concatenate(chunks, axis=0)


def fit_model(model_name, partitions, device_name, threads, encoder_path=None):
    train = partitions["train"]
    texts = [row[3] for row in train]
    labels = [row[1] for row in train]
    if model_name == "linear":
        model = candidates()["LinearSVC"].fit(texts, labels)
        return model, model.decision_function, {"model": "word TF-IDF + LinearSVC"}

    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    device = torch.device(device_name)
    origin = str(encoder_path) if encoder_path is not None else ENCODER
    options = {"local_files_only": True} if encoder_path is not None else {"revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(origin, **options)
    encoder = AutoModel.from_pretrained(origin, use_safetensors=True, **options).to(device).eval()
    require(encoder.config.model_type == "distilbert", "The encoder must be a DistilBERT checkpoint.")
    featurize = lambda batch: encode_texts(batch, tokenizer, encoder, device)
    head = make_pipeline(Normalizer(), LinearSVC(C=1.0, max_iter=10000, random_state=SEED))
    head.fit(featurize(texts), labels)
    return head, lambda batch: head.decision_function(featurize(batch)), {
        "model": "frozen DistilBERT + LinearSVC",
        "encoder": ENCODER, "encoder_revision": REVISION if encoder_path is None else None,
        "supplied_local_encoder": encoder_path is not None,
        "max_tokens": MAX_TOKENS, "pooling": "attention-masked mean",
        "pytorch": torch.__version__, "transformers": transformers.__version__, "device": str(device),
    }


def metrics(labels, scores, classes, threshold):
    predicted = classes[np.argmax(scores, axis=1)]
    accepted = accept_predictions(scores, threshold)
    n_accepted = int(accepted.sum())
    by_class = {}
    for label in LABELS:
        actual = labels == label
        accepted_class = actual & accepted
        by_class[label] = {
            "rows": int(actual.sum()),
            "accepted": int(accepted_class.sum()),
            "accepted_errors": int((accepted_class & (labels != predicted)).sum()),
        }
    return {
        "rows": len(labels), "coverage": n_accepted / len(labels),
        "accepted": n_accepted, "needs_review": len(labels) - n_accepted,
        "all_accuracy": float(accuracy_score(labels, predicted)),
        "all_macro_f1": float(f1_score(labels, predicted, labels=LABELS, average="macro", zero_division=0)),
        "accepted_accuracy": float(accuracy_score(labels[accepted], predicted[accepted])) if n_accepted else None,
        "accepted_errors": int(np.count_nonzero(labels[accepted] != predicted[accepted])),
        "by_actual_class": by_class,
    }, predicted, accepted


def persist(output, model_name, model, result, rows):
    prefix = f"{model_name}_"
    names = [prefix + suffix for suffix in ("model.joblib", "summary.json", "test_predictions.csv")]
    for name in names:
        require_new_destination(output / name)
    with TemporaryDirectory(prefix=".temporal-model-", dir=output) as stage:
        work = Path(stage)
        joblib.dump(model, work / names[0], compress=3)
        result["model_sha256"] = sha256(work / names[0])
        (work / names[1]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        with (work / names[2]).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("Complaint ID", "Product", "Candidate", "Prediction", "Status", "Margin"))
            writer.writerows(rows)
        for name in (names[2], names[0], names[1]):
            (work / name).replace(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("linear", "distilbert"), default="linear")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--encoder-path", type=Path, help="Optional local DistilBERT weights.")
    args = parser.parse_args()
    output = experiment_path("temporal_probe")
    partitions, audit = load_split(output)
    model, predict_scores, info = fit_model(args.model, partitions, args.device, args.threads, args.encoder_path)
    classes = np.asarray(model.classes_)
    require(tuple(classes) == LABELS, "Classifier labels or their order differ.")
    validation = partitions["validation"]
    holdout = partitions["test"]
    val_scores = predict_scores([row[3] for row in validation])
    threshold = choose_threshold(val_scores)
    val, _, _ = metrics(np.array([row[1] for row in validation]), val_scores, classes, threshold)
    test_scores = predict_scores([row[3] for row in holdout])
    test, predicted, accepted = metrics(np.array([row[1] for row in holdout]), test_scores, classes, threshold)
    result = {
        **info, "split_sha256": audit["split_sha256"], "seed": SEED,
        "threshold_source": "January validation", "target_validation_coverage": 0.80,
        "top_two_margin_threshold": threshold, "validation": val, "february_test": test,
    }
    rows = (
        (row[0], row[1], guess, guess if keep else "", "Processed" if keep else "Needs review", float(margin))
        for row, guess, keep, margin in zip(holdout, predicted, accepted, top_two_margin(test_scores), strict=True)
    )
    persist(output, args.model, model, result, rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
