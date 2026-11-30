import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone

from src.models.morphology_forest import MorphologyRandomForestClassifier


class MorphologyForestTests(unittest.TestCase):
    def test_fit_distances_exclude_self_and_inference_uses_training_references(self):
        features = np.array([[0], [1], [3], [10], [11], [15]], dtype=np.float32)
        labels = np.repeat([0, 1], 3)
        forest = MorphologyRandomForestClassifier((0,), n_neighbors=1, n_estimators=8, random_state=42)
        forest = clone(forest).fit(features, labels)
        fit_distances = forest._template_features(features, fit_labels=labels)
        query_distances = forest._template_features(features)
        np.testing.assert_allclose(fit_distances[0, :4], [1, 1, 10, 10])
        np.testing.assert_allclose(query_distances[0, :4], [0, 0, 10, 10])
        np.testing.assert_allclose(fit_distances[3, :4], [7, 7, 1, 1])

        query = np.array([[0.1], [10.1]], dtype=np.float32)
        probabilities = forest.predict_proba(query)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        np.testing.assert_array_equal(forest.predict(query), [0, 1])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forest.joblib"
            joblib.dump(forest, path)
            np.testing.assert_allclose(joblib.load(path).predict_proba(query), probabilities)

    def test_waveform_reranking_keeps_the_same_self_exclusion(self):
        features = np.r_[np.arange(6), np.arange(10, 16),].astype(np.float32)[:, None]
        labels = np.repeat([0, 1], 6)
        forest = MorphologyRandomForestClassifier(
            (0,), search_columns=(0,), n_neighbors=1, n_estimators=8, random_state=42
        ).fit(features, labels)
        coordinates = forest._coordinates(features)
        training = forest._template_features(coordinates, features, fit_labels=labels)
        external = forest._template_features(coordinates, features)
        np.testing.assert_allclose(training[0, :2], [2.5, 2.5])
        np.testing.assert_allclose(training[0, 6:8], [1, 2])
        np.testing.assert_allclose(external[0, 6:8], [0, 1])

    def test_hard_example_weighting_shares_the_tree_budget(self):
        features = np.r_[np.arange(24), np.arange(30, 54)].astype(np.float32)[:, None]
        labels = np.repeat([0, 1], 24)
        model = MorphologyRandomForestClassifier(
            (0,), n_neighbors=1, n_estimators=65, max_samples=0.85,
            random_state=42, hard_example_strength=5.0,
        ).fit(features, labels)
        self.assertEqual(len(model.forest_.estimators_), 32)
        self.assertEqual(len(model.focused_forest_.estimators_), 33)
        query = np.array([[0.2], [31.4]], dtype=np.float32)
        inputs = np.column_stack((query, model._template_features(query)))
        first = model.forest_.predict_proba(inputs)
        second = model.focused_forest_.predict_proba(inputs)
        np.testing.assert_allclose(model.predict_proba(query), (32 * first + 33 * second) / 65)


if __name__ == "__main__":
    unittest.main()
