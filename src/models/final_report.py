import matplotlib.pyplot as plt
import json
import pandas as pd
import seaborn as sns

from src import config


def main() -> None:
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    candidates = pd.read_csv(config.MODEL_CANDIDATE_VALIDATION_CSV)
    test_metrics = pd.read_csv(config.FINAL_TEST_METRICS_CSV)
    per_class = pd.read_csv(config.FINAL_TEST_PER_CLASS_CSV)
    confidence_intervals = pd.read_csv(config.FINAL_TEST_CONFIDENCE_INTERVALS_CSV)
    selection = json.loads(config.SELECTED_MODEL_JSON.read_text(encoding="utf-8"))
    if len(test_metrics) != 1:
        raise ValueError("Final report requires exactly one selected-model test result.")

    candidates.to_csv(config.TABLES_DIR / "final_model_comparison.csv", index=False)
    test_metrics.to_csv(config.TABLES_DIR / "final_selected_model_test_metrics.csv", index=False)
    per_class.to_csv(config.TABLES_DIR / "final_selected_model_per_class_metrics.csv", index=False)
    confidence_intervals.to_csv(
        config.TABLES_DIR / "final_selected_model_confidence_intervals.csv", index=False
    )
    (config.TABLES_DIR / "final_model_selection.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )

    validation_plot_data = candidates.melt(
        id_vars=["model", "family"],
        value_vars=["macro_f1", "balanced_accuracy", "accuracy", "weighted_f1"],
        var_name="metric",
        value_name="score",
    )
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(data=validation_plot_data, x="model", y="score", hue="metric", ax=ax)
    ax.set(
        title="Model candidates ranked on validation data",
        xlabel="",
        ylabel="Validation score",
        ylim=(0, 1),
    )
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "model_candidate_validation_comparison.png", dpi=160)
    plt.close(fig)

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
        f"={selected['validation_macro_f1']:.4f}; checkpoint SHA-256="
        f"{selection['checkpoint_sha256']}"
    )
    print("Single held-out test result")
    print(test_metrics.to_string(index=False))


if __name__ == "__main__":
    main()
