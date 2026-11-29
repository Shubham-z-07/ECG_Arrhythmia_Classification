import unittest

import numpy as np

from src.features.decomposition import ECG_FS, active_lengths, fourier_bands, reflected_beats, spline_details
from src.features.extract_features import extract_features


class SignalFeatureTests(unittest.TestCase):
    def test_fourier_components_reconstruct_and_isolate_frequency_bins(self):
        seconds = np.arange(250) / ECG_FS
        low = np.cos(2 * np.pi * 3 * seconds)
        high = 0.2 * np.sin(2 * np.pi * 18 * seconds)
        mixed = 0.4 + low + high
        bands = fourier_bands(mixed)
        np.testing.assert_allclose(bands.sum(axis=0), mixed, atol=1e-12)
        np.testing.assert_allclose(bands[0], 0.4, atol=1e-12)
        np.testing.assert_allclose(bands[1], low, atol=1e-12)
        np.testing.assert_allclose(bands[3], high, atol=1e-12)

    def test_spline_scales_and_residual_reconstruct(self):
        waveform = np.random.default_rng(42).normal(size=(4, 187))
        details, residual = spline_details(waveform)
        np.testing.assert_allclose(sum(details) + residual, waveform, atol=1e-12)
        self.assertTrue(all(detail.shape == waveform.shape for detail in details))

    def test_reflection_preserves_observed_segment(self):
        waveforms = np.array([[2, 3, 4, 0, 0], [7, 0, 0, 0, 0]], dtype=np.float32)
        lengths = active_lengths(waveforms)
        np.testing.assert_array_equal(lengths, [3, 1])
        extended = reflected_beats(waveforms, lengths)
        np.testing.assert_array_equal(extended[0, 3:10], [4, 3, 2, 3, 4, 3, 2])
        np.testing.assert_array_equal(extended[1], 7)

    def test_advanced_features_are_row_local_finite_and_keep_the_legacy_schema(self):
        beats = np.zeros((3, 187), dtype=np.float32)
        beats[1, :40] = np.linspace(0, 1, 40)
        beats[2] = 1.0
        all_values, names = extract_features(beats)
        single, single_names = extract_features(beats[1:2])
        legacy, legacy_names = extract_features(beats, feature_set="legacy")
        self.assertTrue(np.isfinite(all_values).all())
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(names, single_names)
        self.assertEqual(names[:len(legacy_names)], legacy_names)
        np.testing.assert_allclose(all_values[:, :len(legacy_names)], legacy)
        np.testing.assert_allclose(all_values[1:2], single, atol=3e-6)


if __name__ == "__main__":
    unittest.main()
