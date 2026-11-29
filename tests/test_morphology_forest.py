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


if __name__ == "__main__":
    unittest.main()
