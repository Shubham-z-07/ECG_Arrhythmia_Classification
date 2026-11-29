import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)

from src import config


def metric_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    split: str,
) -> dict:
    return {
        "model": model_name,
        "split": split,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "matthews_corrcoef": matthews_corrcoef(y_true, y_pred),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
    }


def per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    split: str,
) -> pd.DataFrame:
    labels = list(range(config.EXPECTED_NUM_CLASSES))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    rows = []
    for index, label in enumerate(labels):
        values = report[str(label)]
        true_positive = matrix[index, index]
        false_negative = matrix[index, :].sum() - true_positive
        false_positive = matrix[:, index].sum() - true_positive
        true_negative = matrix.sum() - true_positive - false_negative - false_positive
        specificity_denominator = true_negative + false_positive
        rows.append(
            {
                "model": model_name,
                "split": split,
                "class": label,
                "class_label": config.MITBIH_CLASS_LABELS[label],
                "class_name": config.MITBIH_CLASS_NAMES[label],
                "precision": values["precision"],
                "recall": values["recall"],
                "sensitivity": values["recall"],
                "specificity": true_negative / specificity_denominator if specificity_denominator else 0.0,
                "f1": values["f1-score"],
                "support": int(values["support"]),
            }
        )
    return pd.DataFrame(rows)


def confusion_matrix_df(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[int],
) -> pd.DataFrame:
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(matrix, index=labels, columns=labels)


def bootstrap_metric_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 1000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Estimate stratified percentile intervals while preserving observed class support."""
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive.")
    labels = np.arange(config.EXPECTED_NUM_CLASSES)
    class_indices = [np.flatnonzero(y_true == label) for label in labels]
    if any(len(indices) == 0 for indices in class_indices):
        raise ValueError("Every configured class must be represented for stratified bootstrap intervals.")

    metric_values = {
        "accuracy": [],
        "balanced_accuracy": [],
        "macro_f1": [],
        "weighted_f1": [],
    }
    rng = np.random.default_rng(random_seed)
    for _ in range(n_bootstrap):
        sample_indices = np.concatenate(
            [rng.choice(indices, size=len(indices), replace=True) for indices in class_indices]
        )
        sampled_true = y_true[sample_indices]
        sampled_pred = y_pred[sample_indices]
        metric_values["accuracy"].append(accuracy_score(sampled_true, sampled_pred))
        metric_values["balanced_accuracy"].append(
            balanced_accuracy_score(sampled_true, sampled_pred)
        )
        metric_values["macro_f1"].append(
            f1_score(sampled_true, sampled_pred, labels=labels, average="macro", zero_division=0)
        )
        metric_values["weighted_f1"].append(
            f1_score(sampled_true, sampled_pred, labels=labels, average="weighted", zero_division=0)
        )

    point_estimates = metric_summary(y_true, y_pred, "selected_model", "test")
    return pd.DataFrame(
        [
            {
                "metric": metric,
                "estimate": point_estimates[metric],
                "ci_lower_95": np.quantile(values, 0.025),
                "ci_upper_95": np.quantile(values, 0.975),
                "n_bootstrap": n_bootstrap,
                "method": "stratified percentile bootstrap",
                "random_seed": random_seed,
            }
            for metric, values in metric_values.items()
        ]
    )
