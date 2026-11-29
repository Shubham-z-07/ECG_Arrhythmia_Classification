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


def _patient_draws(
    codes: np.ndarray, patients: np.ndarray, shape: tuple[int, ...], n_bootstrap: int, random_seed: int
) -> np.ndarray:
    if patients.shape != codes.shape or n_bootstrap < 1:
        raise ValueError("Patient resampling requires one patient ID per beat and positive draws.")
    unique, index = np.unique(patients, return_inverse=True)
    if len(unique) < 2:
        raise ValueError("Patient resampling requires at least two patients.")
    cells = int(np.prod(shape))
    counts = np.bincount(index * cells + codes, minlength=len(unique) * cells).reshape(len(unique), cells)
    rng = np.random.default_rng(random_seed)
    weights = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=n_bootstrap)
    draws = (weights @ counts).reshape(n_bootstrap, *shape)
    coverage = draws.reshape(n_bootstrap, shape[0], -1).sum(axis=2)
    valid = draws[(coverage > 0).all(axis=1)]
    if not len(valid):
        raise ValueError("No patient resamples contained all classes.")
    return valid


def bootstrap_metric_intervals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 1000,
    random_seed: int = 42,
    patients: np.ndarray | None = None,
) -> pd.DataFrame:
    labels = np.arange(config.EXPECTED_NUM_CLASSES)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    if patients is None:
        return bootstrap_confusion_intervals(matrix, n_bootstrap, random_seed)
    scores = _patient_draws(len(labels) * y_true + y_pred, patients, matrix.shape, n_bootstrap, random_seed)
    return _interval_table(matrix, scores, n_bootstrap, random_seed, "patient bootstrap (all classes present)").assign(
        n_valid_bootstrap=len(scores)
    )


def _confusion_scores(matrices: np.ndarray) -> dict[str, np.ndarray]:
    support = matrices.sum(axis=-1)
    predicted = matrices.sum(axis=-2)
    correct = np.diagonal(matrices, axis1=-2, axis2=-1)
    total = support.sum(axis=-1)
    per_class_f1 = (2 * correct) / (support + predicted)
    return {
        "accuracy": correct.sum(axis=-1) / total,
        "balanced_accuracy": (correct / support).mean(axis=-1),
        "macro_f1": per_class_f1.mean(axis=-1),
        "weighted_f1": (per_class_f1 * support).sum(axis=-1) / total,
    }


def bootstrap_confusion_intervals(
    matrix: np.ndarray,
    n_bootstrap: int = 1000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Bootstrap confusion counts within each true class, preserving its support."""
    matrix = np.asarray(matrix)
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive.")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("A square confusion matrix is required.")
    support = matrix.sum(axis=1)
    if (matrix < 0).any() or (support == 0).any():
        raise ValueError("Confusion counts must be nonnegative with support for every class.")

    rng = np.random.default_rng(random_seed)
    # Sampling confusion rows uses the same count distribution as resampling
    # individual predicted labels within each observed true class.
    samples = np.stack(
        [rng.multinomial(int(count), row / count, size=n_bootstrap) for count, row in zip(support, matrix)],
        axis=1,
    )
    return _interval_table(matrix, samples, n_bootstrap, random_seed, "stratified percentile bootstrap")


def _interval_table(
    matrix: np.ndarray, samples: np.ndarray, n_bootstrap: int, random_seed: int, method: str
) -> pd.DataFrame:
    estimates = _confusion_scores(matrix)
    draws = _confusion_scores(samples)
    return pd.DataFrame(
        [
            {
                "metric": metric,
                "estimate": estimate,
                "ci_lower_95": np.quantile(draws[metric], 0.025),
                "ci_upper_95": np.quantile(draws[metric], 0.975),
                "n_bootstrap": n_bootstrap,
                "method": method,
                "random_seed": random_seed,
            }
            for metric, estimate in estimates.items()
        ]
    )


def paired_macro_f1_interval(
    y_true: np.ndarray,
    reference: np.ndarray,
    comparison: np.ndarray,
    n_bootstrap: int = 1000,
    random_seed: int = 42,
    patients: np.ndarray | None = None,
) -> dict[str, float | str]:
    """Bootstrap a macro-F1 difference by resampling the same beats or patients."""

    classes = config.EXPECTED_NUM_CLASSES
    pairs = classes * reference + comparison
    counts = np.bincount(classes**2 * y_true + pairs, minlength=classes**3).reshape(
        classes, classes, classes
    )
    support = counts.sum(axis=(1, 2))
    if n_bootstrap < 1 or (support == 0).any():
        raise ValueError("Paired bootstrap requires positive draws and every configured class.")

    extra = {}
    if patients is None:
        rng = np.random.default_rng(random_seed)
        # Joint counts keep errors paired across models within each class.
        joint = np.stack(
            [
                rng.multinomial(int(total), row.ravel() / total, size=n_bootstrap)
                for total, row in zip(support, counts)
            ],
            axis=1,
        ).reshape(n_bootstrap, classes, classes, classes)
    else:
        joint = _patient_draws(classes**2 * y_true + pairs, patients, counts.shape, n_bootstrap, random_seed)
        extra = {"method": "patient bootstrap (all classes present)", "n_valid_bootstrap": len(joint)}

    reference_scores = _confusion_scores(joint.sum(axis=3))["macro_f1"]
    comparison_scores = _confusion_scores(joint.sum(axis=2))["macro_f1"]
    difference = reference_scores - comparison_scores
    estimate = _confusion_scores(counts.sum(axis=2))["macro_f1"] - _confusion_scores(counts.sum(axis=1))["macro_f1"]
    return {
        "macro_f1_difference": float(estimate),
        "ci_lower_95": float(np.quantile(difference, 0.025)),
        "ci_upper_95": float(np.quantile(difference, 0.975)),
        **extra,
    }
