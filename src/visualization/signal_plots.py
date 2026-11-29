"""Plot Fourier and spline components of a representative training beat."""

import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.features.decomposition import (
    ECG_FS,
    FDM_CUTOFFS_HZ,
    active_lengths,
    fourier_bands,
    reflected_beats,
    spline_details,
)


def save_decomposition_plot(beats: np.ndarray, labels: np.ndarray, *, zero_padded: bool = True) -> None:
    ventricular = beats[labels == 2]
    if not len(ventricular):
        raise ValueError("The training split requires representative ventricular beats.")
    lengths = active_lengths(ventricular) if zero_padded else np.full(len(ventricular), ventricular.shape[1])
    index = np.argmin(np.abs(lengths - np.median(lengths)))
    length = lengths[index]
    example = ventricular[index : index + 1]
    width = example.shape[1]
    extended = reflected_beats(example, lengths[index : index + 1])[0]
    bands = fourier_bands(extended)
    details, residual = spline_details(extended)
    observed = slice(width, width + length)
    t = np.arange(length) / ECG_FS
    edges = (0.0, *FDM_CUTOFFS_HZ, ECG_FS / 2)
    reconstructed = bands[:, observed].sum(axis=0)
    error = np.max(np.abs(reconstructed - example[0, :length]))

    fig = plt.figure(figsize=(11, 8), layout="constrained")
    grid = fig.add_gridspec(7, 2, height_ratios=[1.5, 1, 1, 1, 1, 1, 1])
    waveform = fig.add_subplot(grid[0, :])
    waveform.plot(t, example[0, :length], color="#173457", label="Observed beat", linewidth=2)
    waveform.plot(t, reconstructed, "--", color="#ed7a65", label="Sum of Fourier bands", linewidth=1)
    waveform.set_title(f"Ventricular ectopic training example · max. reconstruction error {error:.1e}", loc="left")
    waveform.legend(loc="upper center", ncol=2, frameon=False)

    for index, (low, high) in enumerate(zip(edges, edges[1:])):
        axis = fig.add_subplot(grid[index + 1, 0], sharex=waveform)
        axis.plot(t, bands[index, observed], color="#25638e")
        axis.set_ylabel(f"{low:g}–{high:g} Hz", rotation=0, ha="right")
        axis.tick_params(labelbottom=index == len(bands) - 1)
        if index == 0:
            axis.set_title("Fourier bands", loc="left")
        if index == len(bands) - 1:
            axis.set_xlabel("Time since beat start (s)")

    spline_labels = [f"Scale {level}" for level in range(1, len(details) + 1)] + ["Residual"]
    for index, (detail, label) in enumerate(zip([*details, residual], spline_labels)):
        axis = fig.add_subplot(grid[index + 1, 1], sharex=waveform)
        axis.plot(t, detail[observed], color="#b74735")
        axis.set_ylabel(label, rotation=0, ha="right")
        axis.tick_params(labelbottom=index == len(details))
        if index == 0:
            axis.set_title("Undecimated spline decomposition", loc="left")
        if index == len(details):
            axis.set_xlabel("Time since beat start (s)")

    for axis in fig.axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="x", alpha=0.2)
        axis.set_xlim(t[0], max(t[-1], 1 / ECG_FS))
    fig.savefig(config.FIGURES_DIR / "ecg_signal_decomposition.png", dpi=150)
    plt.close(fig)
