import unittest

import numpy as np

from src.models.evaluate import bootstrap_confusion_intervals, bootstrap_metric_intervals, metric_summary


class EvaluationTests(unittest.TestCase):
    def test_confusion_bootstrap_matches_metric_at_point_estimate(self):
        truth = np.repeat(np.arange(5), 4)
        predictions = np.array([0, 0, 0, 1, 1, 1, 0, 2, 2, 2, 2, 2, 3, 3, 0, 3, 4, 4, 4, 4])
        intervals = bootstrap_metric_intervals(truth, predictions, n_bootstrap=200)
        summary = metric_summary(truth, predictions, "candidate", "validation")
        for row in intervals.itertuples(index=False):
            self.assertAlmostEqual(row.estimate, summary[row.metric])
            self.assertLessEqual(row.ci_lower_95, row.ci_upper_95)

    def test_perfect_confusion_matrix_has_degenerate_intervals(self):
        intervals = bootstrap_confusion_intervals(np.diag([10, 3, 2]))
        np.testing.assert_equal(intervals[["estimate", "ci_lower_95", "ci_upper_95"]].to_numpy(), 1)


if __name__ == "__main__":
    unittest.main()
