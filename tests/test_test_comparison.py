import unittest
import warnings

import numpy as np

from src.models.final_evaluation import score_metrics
from src.models.test_comparison import reliability_bins


class TestComparisonTests(unittest.TestCase):
    def test_reliability_bins_count_extreme_scores_and_skip_empty_bins(self):
        labels = np.array([0, 1, 1])
        predictions = np.array([0, 0, 1])
        scores = np.array([[0.52, 0.48], [0.58, 0.42], [0, 1.0]])

        bins = reliability_bins(labels, predictions, scores)
        self.assertEqual(bins["count"].tolist(), [2, 1])
        np.testing.assert_allclose(bins["mean_confidence"], [0.55, 1.0])
        np.testing.assert_allclose(bins["accuracy"], [0.5, 1.0])

    def test_probability_metrics_handle_float_rounding_and_exclude_margin_scores(self):
        labels = np.arange(5)
        scores = (np.eye(5) * 0.75 + 0.05).astype(np.float32) * np.float32(1.0000002)

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            probability, per_class = score_metrics(labels, scores, "probability")
        np.testing.assert_allclose(per_class["average_precision"], np.ones(5))
        self.assertAlmostEqual(probability["log_loss"], -np.log(0.8), places=6)

        margins, _ = score_metrics(labels, np.log(scores), "decision_score")
        self.assertEqual(margins["macro_roc_auc_ovr"], 1.0)
        self.assertNotIn("log_loss", margins)


if __name__ == "__main__":
    unittest.main()
