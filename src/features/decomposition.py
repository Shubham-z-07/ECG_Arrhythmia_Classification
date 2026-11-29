"""Reconstructing Fourier and undecimated spline decompositions of ECG beats."""

import numpy as np
from scipy import fft, ndimage, signal


ECG_FS = 125.0
FDM_CUTOFFS_HZ = (0.5, 5.0, 12.0, 22.0, 40.0)
SPLINE_LOW_PASS = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16


def active_lengths(beats: np.ndarray) -> np.ndarray:
    """Locate the last nonzero sample in the dataset's zero-padded beats."""
    coordinates = np.arange(1, beats.shape[1] + 1)
    return np.maximum(np.max(np.where(beats != 0, coordinates, 0), axis=1), 1)


def reflected_beats(beats: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Mirror each observed segment once or more on each side of the beat."""
    width = beats.shape[1]
    positions = np.arange(-width, 2 * width)
    last = lengths[:, None] - 1
    wrapped = positions % np.maximum(2 * last, 1)
    indices = np.minimum(wrapped, np.maximum(2 * last - wrapped, 0))
    return np.take_along_axis(beats, indices, axis=1)


def fourier_bands(
    beats: np.ndarray,
    fs: float = ECG_FS,
    cutoffs: tuple[float, ...] = FDM_CUTOFFS_HZ,
) -> np.ndarray:
    """Partition DFT bins into fixed, zero-phase bands and invert each band."""
    if not fs > 0 or not np.all(np.diff((0.0, *cutoffs, fs / 2)) > 0):
        raise ValueError("Fourier cutoffs must increase strictly between DC and Nyquist.")
    length = beats.shape[-1]
    spectrum = fft.rfft(beats, axis=-1)
    frequency = fft.rfftfreq(length, d=1 / fs)
    assignments = np.searchsorted(cutoffs, frequency, side="right")
    masks = assignments == np.arange(len(cutoffs) + 1)[:, None]
    return fft.irfft(spectrum[..., None, :] * masks, n=length, axis=-1)


def spline_details(beats: np.ndarray, levels: int = 4) -> tuple[list[np.ndarray], np.ndarray]:
    """Compute undecimated à trous details and their final smooth residual."""
    details = []
    smooth = beats
    for level in range(levels):
        stride = 2**level
        kernel = np.zeros(4 * stride + 1, dtype=np.float32)
        kernel[::stride] = SPLINE_LOW_PASS
        coarser = ndimage.convolve1d(smooth, kernel, axis=-1, mode="mirror")
        details.append(smooth - coarser)
        smooth = coarser
    return details, smooth


def _fraction(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return numerator / np.maximum(denominator, 1e-12)


def decomposition_features(
    extended: np.ndarray, lengths: np.ndarray
) -> tuple[np.ndarray, list[str]]:
    """Summarize scale-specific energy and timing over observed samples only."""
    width = extended.shape[1] // 3
    crop = slice(width, 2 * width)
    positions = np.arange(width) / ECG_FS
    active = np.arange(width) < lengths[:, None]
    early = positions < 0.144
    middle = (positions >= 0.144) & (positions < 0.48)
    result = {}
    bands = fourier_bands(extended)
    band_totals = np.sum(bands[..., crop] ** 2 * active[:, None], axis=-1)
    total = band_totals.sum(axis=1)
    edges = (0.0, *FDM_CUTOFFS_HZ, ECG_FS / 2)

    for index, (low, high) in enumerate(zip(edges, edges[1:])):
        band = bands[:, index]
        prefix = f"fdm_{low:g}_{high:g}hz"
        power = band[:, crop] ** 2 * active
        result[f"{prefix}_energy_fraction"] = _fraction(band_totals[:, index], total)
        result[f"{prefix}_early_energy"] = _fraction(power[:, early].sum(axis=1), band_totals[:, index])
        result[f"{prefix}_middle_energy"] = _fraction(power[:, middle].sum(axis=1), band_totals[:, index])
        result[f"{prefix}_energy_centroid_s"] = _fraction(power @ positions, band_totals[:, index])

        if index > 0:
            analytic = signal.hilbert(band, axis=1)[:, crop]
            envelope = np.abs(analytic) * active
            result[f"{prefix}_envelope_peak"] = envelope.max(axis=1)
            result[f"{prefix}_envelope_peak_s"] = positions[envelope.argmax(axis=1)]
            products = analytic[:, 1:] * analytic[:, :-1].conj()
            weights = np.abs(products) * active[:, 1:]
            frequency = np.angle(products) * ECG_FS / (2 * np.pi)
            result[f"{prefix}_mean_instantaneous_hz"] = _fraction(
                np.sum(frequency * weights, axis=1), weights.sum(axis=1)
            )

    details, _ = spline_details(extended)
    for level, detail in enumerate(details, start=1):
        observed = detail[:, crop] * active
        power = observed**2
        energy = power.sum(axis=1)
        prefix = f"spline_detail_{level}"
        result[f"{prefix}_rms"] = np.sqrt(energy / lengths)
        result[f"{prefix}_max_abs"] = np.abs(observed).max(axis=1)
        result[f"{prefix}_early_energy"] = _fraction(power[:, early].sum(axis=1), energy)
        result[f"{prefix}_energy_centroid_s"] = _fraction(power @ positions, energy)

    return np.column_stack(list(result.values())), list(result)
