"""Duration-aware ECG shape descriptors and coordinates for template matching."""

import numpy as np
from scipy import ndimage

from src.features.decomposition import ECG_FS


def morphology_features(
    extended: np.ndarray, lengths: np.ndarray
) -> tuple[np.ndarray, list[str]]:
    """Describe early depolarization and the later observed waveform."""
    width = extended.shape[1] // 3
    crop = slice(width, 2 * width)
    smooth = ndimage.gaussian_filter1d(extended, sigma=0.8, axis=1, mode="mirror")
    observed = smooth[:, crop]
    slope = (smooth[:, width + 1 : 2 * width + 1] - smooth[:, width - 1 : 2 * width - 1]) / 2
    positions = np.arange(width)
    active = positions < lengths[:, None]
    result = {"observed_duration_s": lengths / ECG_FS}

    # Overlapping age-of-beat windows describe changes in shape and slope.
    windows = ((0, 8), (4, 14), (8, 22), (15, 32), (24, 48), (40, 72), (64, 104), (96, 144), (136, 187))
    for start, stop in windows:
        values = observed[:, start:stop]
        local_slope = slope[:, start:stop]
        mask = active[:, start:stop]
        count = mask.sum(axis=1)
        valid = count > 0
        prefix = f"morph_{start}_{stop}"
        result[f"{prefix}_mean"] = (values * mask).sum(axis=1) / np.maximum(count, 1)
        result[f"{prefix}_min"] = np.where(valid, np.min(np.where(mask, values, np.inf), axis=1), 0)
        result[f"{prefix}_max"] = np.where(valid, np.max(np.where(mask, values, -np.inf), axis=1), 0)
        result[f"{prefix}_slope_rms"] = np.sqrt(
            (local_slope**2 * mask).sum(axis=1) / np.maximum(count, 1)
        )
        result[f"{prefix}_variation"] = (np.abs(local_slope) * mask).sum(axis=1)

    early = active & (positions < 25)
    early_peak = np.argmax(np.where(early, observed, -np.inf), axis=1)
    early_trough = np.argmin(np.where(early, observed, np.inf), axis=1)
    result["morph_early_peak_s"] = early_peak / ECG_FS
    result["morph_early_trough_s"] = early_trough / ECG_FS
    result["morph_early_peak_trough_s"] = (early_trough - early_peak) / ECG_FS
    max_slope = np.max(np.abs(slope) * early, axis=1)
    rapid = early & (np.abs(slope) > 0.2 * max_slope[:, None])
    result["morph_early_rapid_duration_s"] = rapid.sum(axis=1) / ECG_FS

    # Keep a dense early-beat shape and a coarse later shape for ECG template distances.
    coordinates = (*range(0, 25, 2), *range(26, 65, 4), *range(68, 141, 9))
    for index in coordinates:
        result[f"template_sample_{index:03d}"] = np.where(active[:, index], observed[:, index], 0)
    return np.column_stack(list(result.values())), list(result)
