import unittest

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from src.models.classical import ModelSpec, select_model, tune_class_score_weights


class ClassicalModelSelectionTests(unittest.TestCase):
    def test_select_model_uses_training_cross_validation(self) -> None:
        rng = np.random.default_rng(42)
        labels = np.repeat(np.arange(3), 30)
        features = rng.normal(size=(len(labels), 4))
        features[:, 0] += labels * 3
        spec = ModelSpec(
            name="decision_tree",
            estimator=DecisionTreeClassifier(random_state=42),
            param_grid=[{"max_depth": [1]}, {"max_depth": [None]}],
            cv_splits=3,
        )

        model, parameters, tuning_rows = select_model(spec, features, labels)

        self.assertIn(parameters["max_depth"], (1, None))
        self.assertEqual(len(model.classes_), 3)
        self.assertEqual(len(tuning_rows), 2)
        self.assertTrue(all(row["split"] == "cross_validation" for row in tuning_rows))
        self.assertTrue(all(row["cv_folds"] == 3 for row in tuning_rows))
        self.assertTrue(all("macro_f1_std" in row for row in tuning_rows))

    def test_tune_class_scores_recovers_a_conservatively_scored_minority(self) -> None:
        labels = np.array([0, 0, 0, 1, 1])
        classes = np.array([0, 1])
        scores = np.array([[.95, .05], [.93, .07], [.88, .12], [.6, .4], [.55, .45]])
        weights, score = tune_class_score_weights(scores, labels, classes)
        self.assertEqual(weights[0], 1)
        self.assertGreater(weights[1], 1)
        self.assertEqual(score, 1)
        np.testing.assert_array_equal(classes[(weights * scores).argmax(axis=1)], labels)

    def test_select_model_rejects_too_few_examples_per_fold(self) -> None:
        spec = ModelSpec(
            name="decision_tree",
            estimator=DecisionTreeClassifier(random_state=42),
            param_grid=[{"max_depth": [1]}],
            cv_splits=3,
        )

        with self.assertRaisesRegex(ValueError, "at least one sample per cross-validation fold"):
            select_model(
                spec,
                np.arange(12, dtype=float).reshape(6, 2),
                np.array([0, 0, 1, 1, 1, 1]),
            )


if __name__ == "__main__":
    unittest.main()
