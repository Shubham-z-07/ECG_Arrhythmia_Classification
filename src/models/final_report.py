"""Publish shared-validation comparisons and held-out test results for the winner."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from src import config
from src.models.evaluate import bootstrap_confusion_intervals
from src.visualization.benchmark_plots import plot_ablation, plot_paired_differences
from src.visualization.result_plots import MODEL_LABELS



def _validation_diagnostics(candidates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_class = pd.concat(
        [
            pd.read_csv(config.CLASSICAL_PER_CLASS_CSV).assign(family="classical"),
            pd.read_csv(config.DEEP_LEARNING_VALIDATION_PER_CLASS_CSV),
        ],
        ignore_index=True,
    )
    labels = list(range(config.EXPECTED_NUM_CLASSES))
    expected_rows = pd.MultiIndex.from_product([candidates["model"], labels])
    actual_rows = pd.MultiIndex.from_frame(per_class[["model", "class"]])
    if (
        not per_class["split"].eq("validation").all()
        or not actual_rows.is_unique
        or not expected_rows.sort_values().equals(actual_rows.sort_values())
    ):
        raise ValueError("Validation diagnostics must contain one row per candidate and class.")

    candidate_support = None
    intervals = []
    patient_intervals = (
        pd.read_csv(config.VALIDATION_PATIENT_INTERVALS_CSV) if config.RECORD_BENCHMARK else None
    )
    for candidate in candidates.itertuples(index=False):
        path = config.METRICS_DIR / f"{candidate.model}_validation_confusion_matrix.csv"
        matrix = pd.read_csv(path, index_col=0).to_numpy()
        support = matrix.sum(axis=1)
        if candidate_support is None:
            candidate_support = support
        class_support = per_class.loc[per_class["model"] == candidate.model].sort_values("class")["support"]
        if not np.array_equal(support, candidate_support) or not np.array_equal(support, class_support):
            raise ValueError("All candidates must have the same validation class supports.")
        rows = (
            bootstrap_confusion_intervals(matrix, random_seed=config.RANDOM_SEED)
            if patient_intervals is None else patient_intervals.loc[patient_intervals["model"] == candidate.model]
        )
        for row in rows.itertuples(index=False):
            if not np.isclose(row.estimate, getattr(candidate, row.metric)):
                raise ValueError(f"{candidate.model} validation scores and confusion counts disagree.")
        intervals.append(rows.assign(model=candidate.model, family=candidate.family))

    return per_class, pd.concat(intervals, ignore_index=True)


def plot_model_intervals(
    candidates: pd.DataFrame, intervals: pd.DataFrame, output: Path, title: str
) -> None:
    order = candidates["model"].tolist()
    family_colors = {"classical": "#166d80", "deep_learning": "#b74e36"}
    figure, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, layout="constrained")
    for axis, metric, label in zip(
        axes, ("macro_f1", "balanced_accuracy"), ("Macro F1", "Balanced accuracy")
    ):
        intervals_by_model = intervals.loc[intervals["metric"] == metric].set_index("model").loc[order]
        colors = [family_colors[family] for family in intervals_by_model["family"]]
        position = np.arange(len(order))
        axis.hlines(position, intervals_by_model["ci_lower_95"], intervals_by_model["ci_upper_95"], color=colors)
        axis.scatter(intervals_by_model["estimate"], position, color=colors, zorder=3)
        axis.set_xlabel(label)
        axis.set_xlim(max(0, intervals_by_model["ci_lower_95"].min() - 0.03), 1)
        axis.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        axis.grid(axis="x", alpha=0.2)
        axis.spines[["top", "right", "left"]].set_visible(False)
    model_labels = [MODEL_LABELS.get(name, name) for name in order]
    axes[0].set_yticks(np.arange(len(order)), labels=model_labels)
    for axis in axes:
        axis.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    for label, family in zip(axes[0].get_yticklabels(), candidates["family"]):
        label.set_color(family_colors[family])
    figure.suptitle(title)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def plot_class_f1(order: list[str], per_class: pd.DataFrame, output: Path, title: str) -> None:
    scores = per_class.pivot(index="model", columns="class_label", values="f1")
    scores = scores.reindex(index=order, columns=config.MITBIH_CLASS_LABELS).rename(index=MODEL_LABELS)
    figure, axis = plt.subplots(figsize=(8, 4.7), layout="constrained")
    sns.heatmap(scores, ax=axis, annot=True, fmt=".3f", cmap="crest", vmin=0, vmax=1, cbar_kws={"label": "F1"})
    axis.set(title=title, xlabel="MIT-BIH label", ylabel="")
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main() -> None:
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    candidates = pd.read_csv(config.MODEL_CANDIDATE_VALIDATION_CSV)
    test_metrics = pd.read_csv(config.FINAL_TEST_METRICS_CSV)
    per_class = pd.read_csv(config.FINAL_TEST_PER_CLASS_CSV)
    confidence_intervals = pd.read_csv(config.FINAL_TEST_CONFIDENCE_INTERVALS_CSV)
    selection = json.loads(config.SELECTED_MODEL_JSON.read_text(encoding="utf-8"))
    if (
        len(test_metrics) != 1
        or test_metrics.iloc[0]["model"] != selection["model"]
        or candidates.iloc[0]["model"] != selection["model"]
        or not per_class["model"].eq(selection["model"]).all()
    ):
        raise ValueError("The leaderboard, selection record and final test metrics must share one winner.")

    validation_per_class, validation_intervals = _validation_diagnostics(candidates)
    candidates.to_csv(config.TABLES_DIR / "final_model_comparison.csv", index=False)
    validation_per_class.to_csv(config.TABLES_DIR / "candidate_validation_per_class_metrics.csv", index=False)
    validation_intervals.to_csv(config.TABLES_DIR / "candidate_validation_confidence_intervals.csv", index=False)
    test_metrics.to_csv(config.TABLES_DIR / "final_selected_model_test_metrics.csv", index=False)
    per_class.to_csv(config.TABLES_DIR / "final_selected_model_per_class_metrics.csv", index=False)
    confidence_intervals.to_csv(
        config.TABLES_DIR / "final_selected_model_confidence_intervals.csv", index=False
    )
    (config.TABLES_DIR / "final_model_selection.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )
    plot_model_intervals(
        candidates, validation_intervals,
        config.FIGURES_DIR / "model_candidate_validation_comparison.png",
        "Patient-disjoint validation · 95% patient-bootstrap intervals"
        if config.RECORD_BENCHMARK else "Shared validation comparison · 95% beat-level bootstrap intervals",
    )
    plot_class_f1(
        candidates["model"].tolist(), validation_per_class,
        config.FIGURES_DIR / "candidate_validation_class_f1.png",
        "Shared validation F1 by beat class",
    )

    ablation = config.TABLES_DIR / "random_forest_feature_ablation.csv"
    paired = config.TABLES_DIR / "random_forest_paired_validation.csv"
    if ablation.is_file():
        plot_ablation(pd.read_csv(ablation))
    if paired.is_file():
        plot_paired_differences(pd.read_csv(paired), "random_forest_validation_differences.png")

    per_class_plot_data = per_class.melt(
        id_vars=["class", "class_label", "class_name"],
        value_vars=["precision", "sensitivity", "specificity", "f1"],
        var_name="metric",
        value_name="score",
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=per_class_plot_data, x="class_label", y="score", hue="metric", ax=ax)
    ax.set(title="Selected model: per-class test performance", xlabel="MIT-BIH class", ylabel="Score", ylim=(0, 1))
    ax.set_xticks(range(len(config.MITBIH_CLASS_LABELS)), labels=config.MITBIH_CLASS_LABELS)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "final_selected_model_per_class.png", dpi=160)
    plt.close(fig)

    selected = test_metrics.iloc[0]
    print(
        f"Selected {selected['model']} ({selected['family']}) by validation macro F1 "
        f"={selected['validation_macro_f1']:.4f}. Checkpoint SHA-256="
        f"{selection['checkpoint_sha256']}"
    )
    print("Single held-out test result")
    print(test_metrics.to_string(index=False))


if __name__ == "__main__":
    main()
