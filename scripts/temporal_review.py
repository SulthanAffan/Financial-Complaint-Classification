"""Use the gap between the top two scores to flag ambiguous complaints."""
import numpy as np

REVIEW = "Needs review"


def top_two_margin(scores):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2 or scores.shape[1] < 2 or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores for at least two classes.")
    ordered = np.partition(scores, -2, axis=1)
    return ordered[:, -1] - ordered[:, -2]


def choose_threshold(validation_scores, target_coverage=0.80):
    margins = top_two_margin(validation_scores)
    if not len(margins) or not 0 < target_coverage <= 1:
        raise ValueError("Expected validation samples and target coverage in (0, 1].")
    # Choose the cutoff on validation only. Equal margins share the same decision.
    target_count = int(np.ceil(target_coverage * len(margins)))
    reject_count = len(margins) - target_count
    return float(np.sort(margins)[reject_count])


def accept_predictions(scores, threshold):
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Expected a finite nonnegative margin threshold.")
    margins = top_two_margin(scores)
    # Tied leaders always need review, even at a zero cutoff.
    return (margins >= threshold) & (margins > 0)
