"""Plots for deep-learning training and evaluation artifacts."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pandas as pd
import seaborn as sns

from src import config


def plot_training_history(history: pd.DataFrame, output_path: Path | None = None) -> Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for model_name, model_history in history.groupby("model"):
        if "train_loss" in model_history and model_history["train_loss"].notna().any():
            axes[0].plot(model_history["epoch"], model_history["train_loss"], label=f"{model_name} train")
        axes[0].plot(
            model_history["epoch"], model_history["tuning_loss"],
            linestyle="--", label=f"{model_name} tuning",
        )
        axes[1].plot(model_history["epoch"], model_history["tuning_macro_f1"], marker="o", label=model_name)
    axes[0].set(title="Training and internal tuning loss", xlabel="Epoch", ylabel="Weighted cross-entropy")
    axes[0].legend(fontsize=8)
    axes[1].set(title="Internal tuning macro F1", xlabel="Epoch", ylabel="Macro F1", ylim=(0, 1))
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=160)
    return fig


def plot_model_comparison(
    summary: pd.DataFrame,
    split: str = "validation",
    output_path: Path | None = None,
) -> Figure:
    plot_data = summary.loc[summary["split"] == split].melt(
        id_vars="model",
        value_vars=["macro_f1", "balanced_accuracy", "accuracy", "weighted_f1"],
        var_name="metric",
        value_name="score",
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=plot_data, x="model", y="score", hue="metric", ax=ax)
    ax.set(title=f"Deep-learning {split} candidates", xlabel="", ylabel="Score", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=160)
    return fig


def plot_confusion_matrix(
    matrix: pd.DataFrame,
    title: str = "Confusion matrix",
    output_path: Path | None = None,
) -> Figure:
    values = matrix.astype(float).div(matrix.sum(axis=1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(values, annot=True, fmt=".2f", cmap="crest", cbar=False, ax=ax)
    ax.set(title=title, xlabel="Predicted class", ylabel="True class")
    if len(matrix.index) == len(config.MITBIH_CLASS_LABELS):
        ax.set_xticklabels(config.MITBIH_CLASS_LABELS)
        ax.set_yticklabels(config.MITBIH_CLASS_LABELS, rotation=0)
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=160)
    return fig