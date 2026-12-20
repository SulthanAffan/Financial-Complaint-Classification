import hashlib
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from complaint_demo import (
    MAX_BYTES, PROCESSED, UNPROCESSED, CsvInputError, annotate_batch, download_csv,
    filter_results, parse_csv, predict_narratives,
)
from scripts.audit_source import LABELS
from scripts.temporal_review import REVIEW, accept_predictions

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
RUN = ROOT / "experiments/temporal_probe"
REVIEW_REASON = "The two leading product scores are too close for automatic classification."
ALL = "All"
EXAMPLES = {
    "Checking or savings account": "I was charged an overdraft fee on my checking account after a deposit reached the bank.",
    "Credit card": "A merchant charged my credit card twice for the same purchase and the card issuer denied my billing dispute.",
    REVIEW: "A debt collector keeps contacting me about a credit card charge I disputed with my bank.",
}


def render_header():
    st.html(ASSETS / "temporal.css")
    with st.container(key="finance-header", gap=None):
        st.image(ASSETS / "finance-background.png", width="stretch")
        st.title("Financial Complaint Classifier", anchor=False)


@st.cache_resource
def model_policy():
    summary = json.loads((RUN / "linear_summary.json").read_text(encoding="utf-8"))
    payload = (RUN / "linear_model.joblib").read_bytes()
    if hashlib.sha256(payload).hexdigest() != summary["model_sha256"]:
        raise ValueError("Temporal model checksum does not match its evaluation record.")
    model = joblib.load(io.BytesIO(payload))
    if (
        not isinstance(model, Pipeline)
        or not isinstance(model.named_steps.get("classifier"), LinearSVC)
        or tuple(model.classes_) != LABELS
    ):
        raise ValueError("The temporal model artifact has an unexpected type or label order.")
    return model, float(summary["top_two_margin_threshold"])


def predict_temporal(texts, model, threshold, *, review_reasons=None):
    features = model.named_steps["tfidf"].transform(texts)
    active = np.flatnonzero(np.diff(features.indptr))
    answers = [None] * len(texts)
    if len(active):
        scores = model.named_steps["classifier"].decision_function(features[active])
        accepted = accept_predictions(scores, threshold)
        top_two = np.argsort(-scores, axis=1, kind="stable")[:, :2]
        for index, (first, second), keep in zip(active, top_two, accepted, strict=True):
            leader = str(model.classes_[first])
            answers[index] = leader if keep else REVIEW
            if not keep and review_reasons is not None:
                runner_up = str(model.classes_[second])
                review_reasons[texts[index]] = (
                    f"The scores for {leader} and {runner_up} are too close "
                    "to choose a category automatically."
                )
    return answers


def batch_predictions(frame, column, predict, review_reasons=None):
    output = annotate_batch(frame, column, predict)
    product, status, reason = output.columns[-3:]
    flagged = output[product].eq(REVIEW)
    output.loc[flagged, [product, status]] = ["", REVIEW]
    if flagged.any():
        reasons = review_reasons or {}
        output.loc[flagged, reason] = [
            reasons.get(text, REVIEW_REASON) for text in frame.loc[flagged, column]
        ]
    return output


def load_example():
    example = st.session_state["temporal_example"]
    if example is not None:
        st.session_state["temporal_narrative"] = EXAMPLES[example]
        st.session_state["temporal_example"] = None


def single(predict, review_reasons):
    with st.container(key="single-complaint"):
        form_column, result_column = st.columns([3, 2], gap="medium")

    with form_column:
        st.selectbox(
            "Try an example", list(EXAMPLES), index=None, key="temporal_example", on_change=load_example,
            placeholder="Try an example", label_visibility="collapsed", width=220,
        )
        with st.form("single", border=False):
            narrative = st.text_area(
                "Please put your complaint below.", key="temporal_narrative", max_chars=30_000, height=160,
                placeholder="Describe the complaint in English.",
            )
            submitted = st.form_submit_button("Classify complaint", type="primary")

    with result_column, st.container(key="single-result"):
        st.subheader("Classification result", anchor=False)
        if not submitted:
            st.write("Enter a complaint, then select Classify complaint.")
            return
        result = predict_narratives([narrative], predict)[0]
        if result.product == REVIEW:
            with st.container(key="review-status"):
                st.warning(f"**{REVIEW}**\n\n{review_reasons.get(narrative, REVIEW_REASON)}")
        elif result.status == UNPROCESSED:
            with st.container(key="unprocessed-status"):
                st.info(f"**{UNPROCESSED}**\n\n{result.reason}")
        else:
            st.success(
                f"**{PROCESSED}** · {result.product}\n\n"
                "The top product score cleared the required margin over the next score."
            )


def review_color(status):
    return "background-color: #fff0cc; color: #67450e" if status == REVIEW else ""


def batch(predict, review_reasons):
    upload = st.file_uploader("Upload CSV", type="csv", help=f"Up to {MAX_BYTES:,} bytes and 5,000 rows.")
    if upload is None:
        return
    payload = upload.getvalue()
    try:
        frame = parse_csv(payload)
    except CsvInputError as exc:
        st.error(str(exc))
        return
    headers = {
        name: " ".join(name.casefold().replace("_", " ").replace("-", " ").split())
        for name in frame.columns
    }
    narratives = [name for name, label in headers.items() if label == "narrative"]
    if not narratives:
        narratives = [name for name, label in headers.items() if label == "consumer complaint narrative"]

    if len(narratives) == 1:
        column = narratives[0]
        st.text(f"Complaint text column: {column}")
    else:
        candidates = narratives or [
            name for name, label in headers.items()
            if label not in {"id", "caseid", "complaintid", "customerid", "recordid", "ticketid", "rowid"}
            and not label.endswith(" id")
            and any(any(ch.isalpha() for ch in value) for value in frame[name])
        ]
        if not candidates:
            st.warning("No complaint text found. Upload a CSV with a column of written complaints.")
            return
        column = st.selectbox(
            "Complaint text column", candidates, index=None,
            placeholder="Choose the column containing the complaints",
        )
        if column is None:
            return

    if not any(value.strip() for value in frame[column]):
        st.warning("The narrative column is empty. Please provide complaint text.")
        return

    key = (hashlib.sha256(payload).hexdigest(), column)
    if st.button("Classify CSV", type="primary"):
        st.session_state["temporal_batch"] = (key, batch_predictions(frame, column, predict, review_reasons))
    saved = st.session_state.get("temporal_batch")
    if saved is None or saved[0] != key:
        return
    show_batch_results(saved[1], frame.columns)


def show_batch_results(output, input_columns):
    product, status, reason = output.columns[-3:]
    counts = output[status].value_counts()
    st.html(f"""
        <ul class="batch-summary" aria-label="Classification totals">
            <li>{PROCESSED} <strong>{counts.get(PROCESSED, 0)}</strong></li>
            <li class="batch-summary-review">{REVIEW} <strong>{counts.get(REVIEW, 0)}</strong></li>
            <li>{UNPROCESSED} <strong>{counts.get(UNPROCESSED, 0)}</strong></li>
        </ul>
    """)
    product_filter, status_filter = st.columns(2)
    selected_product = product_filter.selectbox("Product", (ALL, *LABELS))
    selected_status = status_filter.selectbox("Status", (ALL, PROCESSED, REVIEW, UNPROCESSED))
    shown = filter_results(
        output,
        product=None if selected_product == ALL else selected_product,
        status=None if selected_status == ALL else selected_status,
    )
    display = shown
    if shown.size <= pd.options.styler.render.max_elements:
        display = shown.style.map(review_color, subset=[status])
    st.dataframe(
        display,
        hide_index=True,
        column_order=[product, status, reason, *input_columns],
        column_config={reason: st.column_config.TextColumn(width=270)},
    )
    st.download_button("Download filtered CSV", download_csv(shown), "temporal_predictions.csv", "text/csv")


def main():
    st.set_page_config(page_title="Financial Complaint Classifier")
    render_header()
    try:
        model, threshold = model_policy()
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Temporal artifacts are unavailable. See README_temporal.md. {exc}")
        return

    # Keep explanations local to this run. Identical inputs have identical scores.
    review_reasons = {}

    def predict(texts):
        return predict_temporal(texts, model, threshold, review_reasons=review_reasons)

    with st.container(key="complaint-workspace"):
        mode = st.radio("Demo mode", ("Single Complaint", "Batch CSV"), horizontal=True, label_visibility="collapsed")
        if mode == "Single Complaint":
            single(predict, review_reasons)
        else:
            batch(predict, review_reasons)


if __name__ == "__main__":
    main()
