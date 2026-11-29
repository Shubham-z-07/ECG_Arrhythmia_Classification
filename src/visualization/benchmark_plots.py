"""Comparison figures for frozen ECG checkpoints."""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from src import config
from src.visualization.result_plots import MODEL_LABELS


COLORS = ("#226780", "#bd5d32", "#7061a8", "#3d824d", "#aa4872", "#857331", "#4f6475")


def plot_test_confusions(matrices: dict[str, np.ndarray], winner: str) -> None:
    rows = (len(matrices) + 1) // 2
    figure, axes = plt.subplots(rows, 2, figsize=(10, 2.55 * rows), layout="constrained", squeeze=False)
    labels = config.MITBIH_CLASS_LABELS
    for axis, (name, counts) in zip(axes.flat, matrices.items()):
        fractions = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        image = axis.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
        axis.set_xticks(range(len(labels)), labels)
        axis.set_yticks(range(len(labels)), labels)
        title = MODEL_LABELS.get(name, name)
        axis.set_title(f"{title} · selected" if name == winner else title, fontsize=10)
        for actual, predicted in np.ndindex(fractions.shape):
            value = fractions[actual, predicted]
            if counts[actual, predicted]:
                axis.text(predicted, actual, f"{value:.1%}" if value >= .001 else "<0.1%",
                          color="white" if value > .60 else "#19304a", ha="center", va="center", fontsize=8)
    for axis in list(axes.flat)[len(matrices):]:
        axis.set_visible(False)
    figure.supxlabel("Predicted beat class")
    figure.supylabel("True beat class")
    figure.suptitle("Test confusion matrices · each row sums to 100% before rounding")
    figure.colorbar(image, ax=list(axes.flat), format=PercentFormatter(xmax=1), fraction=.025, shrink=.76)
    figure.savefig(config.FIGURES_DIR / "candidate_test_confusions.png", dpi=150)
    plt.close(figure)


def plot_test_score_curves(labels: np.ndarray, scores: dict[str, np.ndarray], *, precision_recall: bool) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True, sharey=True, layout="constrained")
    for class_id, (axis, letter, title) in enumerate(
        zip(axes.flat, config.MITBIH_CLASS_LABELS, config.MITBIH_CLASS_NAMES)
    ):
        targets = labels == class_id
        for index, (name, matrix) in enumerate(scores.items()):
            if precision_recall:
                precision, recall, _ = precision_recall_curve(targets, matrix[:, class_id])
                x, y = recall, precision
            else:
                x, y, _ = roc_curve(targets, matrix[:, class_id])
            axis.step(x, y, where="post", color=COLORS[index % len(COLORS)],
                      label=MODEL_LABELS.get(name, name), linewidth=1.3)
        if precision_recall:
            axis.axhline(targets.mean(), linestyle=":", color="#637083", label="Class prevalence", linewidth=1)
        else:
            axis.plot([0, 1], [0, 1], ":", color="#637083", label="Chance ranking", linewidth=1)
        axis.set(title=f"{letter} · {title}", xlim=(0, 1), ylim=(0, 1.025))
        axis.grid(alpha=.18)
    handles, names = axes[0, 0].get_legend_handles_labels()
    axes[-1, -1].set_axis_off()
    axes[-1, -1].legend(handles, names, loc="center left", frameon=False, fontsize=9)
    if precision_recall:
        figure.supxlabel("Recall")
        figure.supylabel("Precision")
        figure.suptitle("One-vs-rest precision–recall on test beats")
        filename = "candidate_test_precision_recall.png"
    else:
        figure.supxlabel("False-positive rate")
        figure.supylabel("Sensitivity")
        figure.suptitle("One-vs-rest ROC on test beats")
        filename = "candidate_test_roc.png"
    figure.savefig(config.FIGURES_DIR / filename, dpi=150)
    plt.close(figure)


def plot_test_reliability(bins: pd.DataFrame, summary: pd.DataFrame) -> None:
    figure, (reliability, distribution) = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    reliability.plot([.2, 1], [.2, 1], "--", color="#657284", linewidth=1)
    for index, (name, model_bins) in enumerate(bins.groupby("model", sort=False)):
        color = COLORS[index % len(COLORS)]
        ece = summary.loc[summary["model"] == name, "top_label_ece"].iloc[0]
        label = f"{MODEL_LABELS.get(name, name)} · ECE {ece:.3f}"
        reliability.plot(model_bins["mean_confidence"], model_bins["accuracy"], ".-", color=color, label=label)
        fraction = model_bins["count"] / model_bins["count"].sum()
        distribution.plot(model_bins["bin_lower"] + .05, fraction, ".-", color=color)
    reliability.set(xlabel="Mean predicted confidence", ylabel="Observed accuracy", xlim=(.2, 1.01), ylim=(0, 1.02))
    distribution.set(xlabel="Confidence bin midpoint", ylabel="Share of test predictions", xlim=(.2, 1))
    distribution.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for axis in (reliability, distribution):
        axis.grid(alpha=.2)
        axis.spines[["right", "top"]].set_visible(False)
    reliability.legend(frameon=False, fontsize=8, loc="upper left")
    figure.suptitle("Top-label confidence on test beats · probability outputs")
    figure.savefig(config.FIGURES_DIR / "candidate_test_reliability.png", dpi=150)
    plt.close(figure)


def plot_ablation(results: pd.DataFrame) -> None:
    labels = {
        "legacy": "Legacy features",
        "all_engineered_features": "Full feature set",
        "without_fourier_bands": "Without Fourier bands",
        "without_spline_details": "Without spline details",
        "waveform_only": "Waveform features only",
        "without_rr_context": "Without RR features",
        "without_qrs_context": "Without local QRS features",
    }
    metrics = [("macro_f1", "Macro F1")]
    if {"f1_S", "f1_F"}.issubset(results.columns):
        metrics.extend([("f1_S", "S beat F1"), ("f1_F", "F beat F1")])
    figure, axes = plt.subplots(
        1, len(metrics), figsize=(13, 3.8) if len(metrics) > 1 else (9, 3.2),
        sharey=True, squeeze=False, layout="constrained",
    )
    position = np.arange(len(results))
    full = results.loc[results["feature_set"].eq("all_engineered_features")].iloc[0]
    for axis, (metric, label) in zip(axes[0], metrics):
        scores = results[metric]
        span = max(scores.max() - scores.min(), 0.02)
        axis.axvline(full[metric], linestyle="--", color="#687286")
        axis.scatter(scores, position, s=38, color="#226780", zorder=3)
        for x, y in zip(scores, position):
            axis.annotate(f"{x:.4f}", (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
        left = max(0, scores.min() - span * .12)
        right = min(1, scores.max() + span * .34)
        if scores.nunique() == 1:
            left, right = 0, 1
        axis.set(xlabel=f"Validation {label}", xlim=(left, right))
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="x", alpha=.18)
    ticks = [f"{labels[name]} ({count} features)" for name, count in zip(results["feature_set"], results["feature_count"])]
    axes[0, 0].set_yticks(position, ticks)
    axes[0, 0].invert_yaxis()
    figure.suptitle("Random Forest feature ablation")
    figure.savefig(config.FIGURES_DIR / "random_forest_ablation.png", dpi=150)
    plt.close(figure)


def plot_paired_differences(results: pd.DataFrame, filename: str) -> None:
    reference = results["reference"].iloc[0]
    reference_label = MODEL_LABELS.get(reference, reference)
    split = results["split"].iloc[0]
    figure, axis = plt.subplots(figsize=(9, 3.7), layout="constrained")
    y = np.arange(len(results))
    axis.axvline(0, color="#59677b", linestyle="--", linewidth=1)
    axis.hlines(y, results["ci_lower_95"], results["ci_upper_95"], color="#226780", linewidth=2)
    axis.scatter(results["macro_f1_difference"], y, color="#226780", zorder=3)
    axis.set_yticks(y, [MODEL_LABELS.get(name, name) for name in results["comparison"]])
    axis.invert_yaxis()
    units = "patient" if "method" in results else "beat-level"
    axis.set(title=f"Paired {split} comparisons · 95% {units} intervals",
             xlabel=f"{reference_label} minus comparison model · macro F1")
    axis.tick_params(axis="y", length=0)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.grid(axis="x", alpha=.18)
    figure.savefig(config.FIGURES_DIR / filename, dpi=150)
    plt.close(figure)


def plot_patient_minority(per_class: pd.DataFrame, order: list[str]) -> None:
    import seaborn as sns

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True, layout="constrained")
    for axis, label, name in zip(axes, ("S", "F"), ("Supraventricular ectopic", "Fusion")):
        selected = per_class.loc[per_class["class_label"] == label]
        values = selected.pivot(index="model", columns="patient", values="f1").reindex(order)
        values = values.rename(index=MODEL_LABELS)
        support = selected.groupby("patient")["support"].first()
        values.columns = [f"{patient}\n({support[patient]})" for patient in values.columns]
        sns.heatmap(
            values, ax=axis, annot=True, fmt=".2f", cmap="crest", vmin=0, vmax=1,
            cbar=label == "F", cbar_kws={"label": "F1"},
        )
        axis.set(title=f"{label} · {name}", xlabel="Test patient (support)", ylabel="")
    axes[0].tick_params(axis="y", rotation=0)
    figure.suptitle("Rare-beat test F1 by patient")
    figure.savefig(config.FIGURES_DIR / "candidate_test_patient_minority.png", dpi=150)
    plt.close(figure)
