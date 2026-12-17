"""Regression checks for the review status and optional January-model demo."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from app_temporal import batch_predictions
from complaint_demo import PROCESSED, UNPROCESSED
from scripts.temporal_review import REVIEW, accept_predictions, choose_threshold, top_two_margin


class TemporalReviewTests(unittest.TestCase):
    def test_threshold_and_tie_policy(self):
        scores = np.array([[x, 0, -1] for x in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.assertAlmostEqual(choose_threshold(scores), 0.2)
        np.testing.assert_allclose(top_two_margin([[2, 1.5, -1]]), [0.5])
        self.assertEqual(accept_predictions([[2, 2, -1], [2, 1.5, -1]], 0.0).tolist(), [False, True])

    def test_batch_status_keeps_original_columns_and_distinguishes_unprocessed(self):
        source = pd.DataFrame({"case_id": ["001", "002", "003"], "narrative": ["ambiguous", "clear", ""]})
        result = batch_predictions(source, "narrative", lambda texts: [REVIEW, "Mortgage"])
        pd.testing.assert_frame_equal(result[source.columns], source)
        self.assertEqual(result["Status"].tolist(), [REVIEW, PROCESSED, UNPROCESSED])
        self.assertEqual(result["Predicted Product"].tolist(), ["", "Mortgage", ""])

    def test_single_demo_shows_review_with_real_january_model(self):
        root = Path(__file__).resolve().parents[1]
        app = AppTest.from_file(str(root / "app_temporal.py")).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        app.text_area[0].set_value(
            "A debt collector keeps contacting me about a credit card charge I disputed with my bank."
        )
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIn(REVIEW, app.warning[0].value)
        self.assertFalse(app.success)


if __name__ == "__main__":
    unittest.main()
