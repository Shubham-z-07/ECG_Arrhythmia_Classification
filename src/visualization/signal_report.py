"""Create reproducible dataset and signal-processing figures for the benchmark."""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy import signal

from src import config
from src.features.decomposition import ECG_FS, FDM_CUTOFFS_HZ, active_lengths
from src.features.signal_processing import butterworth_filter, butterworth_sections


CLASS_COLORS = ("#226780", "#b95137", "#65569b", "#3f805d", "#9d4876")


def _finish(figure, name: str) -> None:
    figure.savefig(config.FIGURES_DIR / name, dpi=150)
    plt.close(figure)


def _plot_dataset(counts: pd.DataFrame, durations: np.ndarray, labels: np.ndarray) -> None:
    figure, (distribution, duration) = plt.subplots(1, 2, figsize=(11, 4.0), layout="constrained")
    positions = np.arange(config.EXPECTED_NUM_CLASSES)
    for offset, (name, group) in zip((-.24, 0, .24), counts.groupby("split", sort=False)):
        distribution.bar(positions + offset, group["count"], width=.22, label=name.title())
    distribution.set_xticks(positions, config.MITBIH_CLASS_LABELS)
    distribution.set(title="Class counts across splits", yscale="log", ylabel="Beats (log scale)", xlabel="Beat class")
    distribution.legend(frameon=False)
    box = duration.boxplot(
        [durations[labels == label] for label in positions],
        tick_labels=config.MITBIH_CLASS_LABELS, showfliers=False, patch_artist=True,
    )
    for patch, color in zip(box["boxes"], CLASS_COLORS):
        patch.set(facecolor=color, alpha=.7)
    duration.set(title="Observed segment length in training", ylabel="Milliseconds", xlabel="Beat class")
    for axis in (distribution, duration):
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    _finish(figure, "ecg_data_profile.png")


def _plot_filter(beats: np.ndarray, labels: np.ndarray, lengths: np.ndarray) -> None:
    indexes = np.flatnonzero(labels == 2)
    if not len(indexes):
        indexes = np.arange(len(beats))
    row = indexes[np.argmin(np.abs(lengths[indexes] - np.median(lengths[indexes])))]
    example = beats[row : row + 1]
    valid = lengths[row]
    time = np.arange(example.shape[1]) / ECG_FS
    filtered = butterworth_filter(example)[0]
    frequencies, response = signal.freqz_sos(butterworth_sections(), worN=4096, fs=ECG_FS)
    gain = 20 * np.log10(np.maximum(np.abs(response), 1e-7))

    figure, (waveform, frequency) = plt.subplots(1, 2, figsize=(11, 4.0), layout="constrained")
    first_padded_time = valid / ECG_FS
    if valid < len(time):
        waveform.axvspan(first_padded_time, time[-1], color="#e4eaf0", label="CSV padding")
    waveform.plot(time, example[0], color="#226780", label="CSV waveform")
    waveform.plot(time, filtered, color="#b95137", label="Forward–backward filtered")
    waveform.set(title="Same beat before and after filtering", xlabel="Time (s)", ylabel="Scaled amplitude")
    waveform.legend(frameon=False, fontsize=8)
    frequency.axvspan(.5, 45, color="#ecf1f3")
    frequency.plot(frequencies, gain, color="#226780", label="One pass")
    frequency.plot(frequencies, 2 * gain, color="#b95137", label="Forward–backward")
    frequency.set(title="Butterworth frequency response", xlabel="Frequency (Hz)", ylabel="Gain (dB)",
                  xlim=(.1, ECG_FS / 2), ylim=(-65, 5), xscale="log")
    frequency.set_xticks([.1, .5, 1, 5, 10, 25, 45], ["0.1", "0.5", "1", "5", "10", "25", "45"])
    frequency.legend(frameon=False, fontsize=8, loc="lower center")
    for axis in (waveform, frequency):
        axis.grid(alpha=.18)
        axis.spines[["top", "right"]].set_visible(False)
    _finish(figure, "ecg_filter_design.png")


def _plot_feature_signatures(features: np.ndarray, names: list[str], labels: np.ndarray) -> None:
    edges = (0.0, *FDM_CUTOFFS_HZ, ECG_FS / 2)
    bands = [f"{low:g}–{high:g}" for low, high in zip(edges, edges[1:])]
    fdm = [f"fdm_{low:g}_{high:g}hz" for low, high in zip(edges, edges[1:])]
    panels = (
        ([f"{band}_energy_fraction" for band in fdm], bands, "Fourier band energy share", "Median share", "log"),
        ([f"{band}_early_energy" for band in fdm], bands, "Energy in the first 144 ms", "Median within-band share", "linear"),
        ([f"spline_detail_{level}_rms" for level in range(1, 5)], ["1", "2", "3", "4"],
         "Undecimated spline detail", "Median RMS amplitude", "log"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.0), layout="constrained")
    for axis, (columns, ticks, title, ylabel, scale) in zip(axes, panels):
        subset = features[:, [names.index(column) for column in columns]]
        x = np.arange(len(columns))
        for class_id, (label, color) in enumerate(zip(config.MITBIH_CLASS_LABELS, CLASS_COLORS)):
            values = np.median(subset[labels == class_id], axis=0)
            axis.plot(x, values, ".-", label=label, color=color)
        axis.set_xticks(x, ticks, rotation=25 if len(ticks) > 4 else 0)
        axis.set(title=title, ylabel=ylabel, yscale=scale, xlabel="Band (Hz)" if len(ticks) > 4 else "Spline scale")
        if scale == "linear":
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=5, frameon=False)
    _finish(figure, "ecg_feature_signatures.png")


def main() -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    beats = np.load(config.X_TRAIN_RAW_NPY, mmap_mode="r")
    labels = np.load(config.Y_TRAIN_NPY)
    lengths = np.concatenate([active_lengths(beats[i:i + 2048]) for i in range(0, len(beats), 2048)])
    split_paths = (("train", config.Y_TRAIN_NPY), ("validation", config.Y_VAL_NPY), ("test", config.Y_TEST_NPY))
    rows = []
    for name, path in split_paths:
        split_labels = np.load(path)
        counts = np.bincount(split_labels, minlength=config.EXPECTED_NUM_CLASSES)
        rows.extend(
            {"split": name, "class_label": label, "count": count, "share": count / len(split_labels)}
            for label, count in zip(config.MITBIH_CLASS_LABELS, counts)
        )
    counts = pd.DataFrame(rows)
    counts.to_csv(config.TABLES_DIR / "ecg_split_class_summary.csv", index=False)
    _plot_dataset(counts, 1_000 * lengths / ECG_FS, labels)
    _plot_filter(beats, labels, lengths)
    features = np.load(config.FEATURES_TRAIN_NPY, mmap_mode="r")
    names = config.FEATURE_NAMES_TXT.read_text(encoding="utf-8").splitlines()
    _plot_feature_signatures(features, names, labels)
    print("Wrote dataset, filter response and class feature figures.")


if __name__ == "__main__":
    main()
