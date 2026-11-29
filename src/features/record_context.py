"""RR intervals and preceding-beat morphology from annotated continuous ECG."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from src.features.decomposition import ECG_FS


BEAT_CENTER = 60
HISTORY = 12
CONTEXT_NAMES = (
    "rr_before_s", "rr_after_s", "rr_history_median_s", "rr_history_mad_s",
    "rr_before_ratio", "rr_after_ratio", "rr_after_before_ratio", "rr_pair_ratio",
    "rr_before_change_s", "rr_before_robust_deviation",
    "qrs_span_mv", "qrs_proxy_duration_s", "qrs_peak_time_s", "qrs_rms_slope",
    "qrs_signed_area", "qrs_template_rmse", "qrs_template_correlation",
    "qrs_template_best_correlation", "qrs_template_width_change_s",
    "qrs_template_amplitude_ratio", "pre_qrs_template_rmse", "post_qrs_template_rmse",
)


def _morphology(beats: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    smooth = gaussian_filter1d(beats, sigma=0.65, axis=1)
    baseline = np.median(smooth[:, BEAT_CENTER - 34 : BEAT_CENTER - 23], axis=1, keepdims=True)
    centered = smooth - baseline
    qrs = centered[:, BEAT_CENTER - 10 : BEAT_CENTER + 13]
    span = np.ptp(qrs, axis=1)
    normalized = centered / np.maximum(span, 0.05)[:, None]
    return qrs, span, normalized


def _correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.sum(a * b, axis=1) / np.maximum(denominator, 1e-6)


def _duration(qrs: np.ndarray) -> np.ndarray:
    magnitude = np.abs(qrs)
    return np.sum(magnitude > 0.25 * magnitude.max(axis=1, keepdims=True), axis=1) / ECG_FS


def record_context(beats_mv: np.ndarray, beat_times: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Use past unlabeled waveforms, preceding RR history and the next beat time."""
    if (np.diff(beat_times) <= 0).any() or (rows < HISTORY + 1).any() or (rows >= len(beat_times) - 1).any():
        raise ValueError("Record context requires sorted beats and a complete history and next timestamp.")

    intervals = np.diff(beat_times)
    before = intervals[rows - 1]
    after = intervals[rows]
    history_start = rows - 1 - HISTORY
    recent = intervals[history_start[:, None] + np.arange(HISTORY)]
    median = np.maximum(np.median(recent, axis=1), 1e-3)
    mad = np.median(np.abs(recent - median[:, None]), axis=1)

    qrs, span, normalized = _morphology(beats_mv)
    previous_rows = rows[:, None] - HISTORY + np.arange(HISTORY)
    reference = np.median(normalized[previous_rows], axis=1)
    current = normalized[rows]
    qrs_slice = slice(BEAT_CENTER - 10, BEAT_CENTER + 13)
    left = current[:, qrs_slice]
    right = reference[:, qrs_slice]
    best_correlation = np.maximum.reduce([
        _correlation(left, reference[:, qrs_slice.start + lag : qrs_slice.stop + lag])
        for lag in (-2, -1, 0, 1, 2)
    ])

    def rmse(region: slice) -> np.ndarray:
        return np.sqrt(np.mean((current[:, region] - reference[:, region]) ** 2, axis=1))

    return np.column_stack((
        before, after, median, mad,
        before / median, after / median, after / np.maximum(before, 1e-3),
        (before + after) / (2 * median), before - recent[:, -1],
        np.clip((before - median) / np.maximum(1.4826 * mad, 0.025), -25, 25),
        span[rows], _duration(left), (np.abs(qrs[rows]).argmax(axis=1) - 10) / ECG_FS,
        np.sqrt(np.mean(np.diff(left, axis=1) ** 2, axis=1)),
        np.mean(left, axis=1), rmse(qrs_slice), _correlation(left, right),
        best_correlation, _duration(left) - _duration(right),
        span[rows] / np.maximum(np.median(span[previous_rows], axis=1), 0.05),
        rmse(slice(BEAT_CENTER - 27, BEAT_CENTER - 10)),
        rmse(slice(BEAT_CENTER + 13, BEAT_CENTER + 36)),
    )).astype(np.float32)
