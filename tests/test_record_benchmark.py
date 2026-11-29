import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data.group_splits import grouped_cv_folds, grouped_tuning_split
from src.data.prepare_records import load_allocation
from src.features.record_context import CONTEXT_NAMES, HISTORY, record_context
from src.models.evaluate import bootstrap_metric_intervals, paired_macro_f1_interval
from src.models.morphology_forest import MorphologyRandomForestClassifier


class RecordBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.tile(np.repeat(np.arange(5), 5), 12)
        self.patients = np.repeat(np.arange(12), 25)

    def test_grouped_folds_cover_classes_without_splitting_patients(self):
        folds = grouped_cv_folds(self.labels, self.patients, n_splits=3)
        np.testing.assert_array_equal(np.sort(np.concatenate([tuning for _, tuning in folds])), np.arange(len(self.labels)))
        for fit, tuning in [*folds, grouped_tuning_split(self.labels, self.patients)]:
            self.assertFalse(set(self.patients[fit]) & set(self.patients[tuning]))
            self.assertEqual(set(self.labels[tuning]), set(range(5)))

    def test_manifest_groups_the_two_records_from_the_same_patient(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "splits.json"
            manifest.write_text('{"train":["100"],"validation":["101"],"test":["201-202"]}')
            result = load_allocation(manifest, ["100", "101", "201", "202"])
            self.assertEqual(result, {"100": "train", "101": "validation", "201-202": "test"})
            manifest.write_text('{"train":["100","201"],"validation":["101"],"test":["202"]}')
            with self.assertRaises(ValueError):
                load_allocation(manifest, ["100", "101", "201", "202"])

    def test_context_uses_rr_timestamps_and_ignores_future_waveforms(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(24, 187)).astype(np.float32)
        intervals = np.full(23, .8)
        row = HISTORY + 2
        intervals[row - 1] = .4
        intervals[row] = 1.0
        ticks = np.r_[0, np.cumsum(intervals)]
        original = record_context(x, ticks, np.array([row]))
        x[row + 1:] = 17
        modified = record_context(x, ticks, np.array([row]))
        np.testing.assert_allclose(original, modified)
        self.assertAlmostEqual(original[0, CONTEXT_NAMES.index("rr_before_ratio")], .5)
        self.assertAlmostEqual(original[0, CONTEXT_NAMES.index("rr_after_ratio")], 1.25)

    def test_patient_template_training_excludes_all_the_patients_beats(self):
        x = np.array([[0], [.1], [10], [10.1], [3], [3.1], [13], [13.1]], dtype=np.float32)
        labels = np.array([0, 0, 1, 1] * 2)
        groups = np.repeat([0, 1], 4)
        model = MorphologyRandomForestClassifier((0,), n_neighbors=1, n_estimators=5, random_state=42)
        training = []
        original = model._forest_inputs

        def capture(features, distances):
            training.append(distances.copy())
            return original(features, distances)

        model._forest_inputs = capture
        model.fit(x, labels, groups=groups)
        self.assertAlmostEqual(training[0][0, 0], 3.0)
        np.testing.assert_allclose(model.predict_proba(x).sum(axis=1), 1.0)

    def test_patient_bootstrap_preserves_identical_predictions(self):
        score = bootstrap_metric_intervals(self.labels, self.labels, patients=self.patients)
        np.testing.assert_allclose(score["estimate"], 1.0)
        np.testing.assert_allclose(score["ci_lower_95"], 1.0)
        margins = paired_macro_f1_interval(self.labels, self.labels, self.labels, patients=self.patients)
        self.assertEqual(margins["macro_f1_difference"], 0.0)
        self.assertEqual(margins["ci_upper_95"], 0.0)


if __name__ == "__main__":
    unittest.main()
