"""Evaluate the single cross-family validation winner on the hold-out test set."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

from src import config
from src.deep_learning.models import MODEL_FACTORIES
from src.deep_learning.reporting import plot_confusion_matrix
from src.deep_learning.training import BeatDataset
from src.features.extract_features import extract_features
from src.models.evaluate import (
    bootstrap_metric_intervals,
    confusion_matrix_df,
    metric_summary,
    per_class_metrics,
)
from src.models.selection import load_selection, rank_validation_candidates


def _align_score_columns(scores: np.ndarray, classes: np.ndarray) -> np.ndarray:
    aligned = np.zeros((scores.shape[0], config.EXPECTED_NUM_CLASSES), dtype=np.float64)
    for column, class_id in enumerate(classes):
        aligned[:, int(class_id)] = scores[:, column]
    return aligned


def _predict_classical(model, signals: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    classes = np.asarray(model.classes_)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(signals)
        predictions = classes[probabilities.argmax(axis=1)]
        score_matrix = _align_score_columns(probabilities, classes)
        score_kind = "probability"
    elif hasattr(model, "decision_function"):
        decision_scores = np.asarray(model.decision_function(signals))
        if decision_scores.ndim == 1:
            decision_scores = np.column_stack([-decision_scores, decision_scores])
        score_matrix = _align_score_columns(decision_scores, classes)
        predictions = model.predict(signals)
        score_kind = "decision_score"
    else:
        predictions = model.predict(signals)
        score_matrix = np.zeros((len(predictions), config.EXPECTED_NUM_CLASSES), dtype=np.float64)
        score_matrix[np.arange(len(predictions)), predictions.astype(int)] = 1.0
        score_kind = "hard_prediction"
    return predictions, score_matrix, score_kind


def _predict_deep_learning(
    model_name: str,
    checkpoint_path: str,
    signals: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, str]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model_init = checkpoint.get("model_init", {"num_classes": config.EXPECTED_NUM_CLASSES})
    model = MODEL_FACTORIES[model_name](**model_init).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    loader = DataLoader(BeatDataset(signals, np.zeros(len(signals), dtype=np.int64)), batch_size=512)
    all_scores = []
    with torch.inference_mode():
        for batch_signals, _ in loader:
            logits = model(batch_signals.to(device))
            all_scores.append(torch.softmax(logits, dim=1).cpu().numpy())
    score_matrix = np.concatenate(all_scores)
    return score_matrix.argmax(axis=1), score_matrix, "probability"


def _test_score_metrics(
    y_true: np.ndarray,
    score_matrix: np.ndarray,
    score_kind: str,
) -> tuple[dict[str, float | str], pd.DataFrame]:
    labels = np.arange(config.EXPECTED_NUM_CLASSES)
    binary_targets = label_binarize(y_true, classes=labels)
    curve_rows = []
    auc_values = []
    average_precision_values = []
    for class_id, class_label in enumerate(config.MITBIH_CLASS_LABELS):
        fpr, tpr, roc_thresholds = roc_curve(binary_targets[:, class_id], score_matrix[:, class_id])
        precision, recall, pr_thresholds = precision_recall_curve(
            binary_targets[:, class_id], score_matrix[:, class_id]
        )
        class_auc = roc_auc_score(binary_targets[:, class_id], score_matrix[:, class_id])
        class_average_precision = average_precision_score(
            binary_targets[:, class_id], score_matrix[:, class_id]
        )
        auc_values.append(class_auc)
        average_precision_values.append(class_average_precision)
        curve_rows.extend(
            {
                "class": class_id,
                "class_label": class_label,
                "curve": "roc",
                "x": float(false_positive_rate),
                "y": float(true_positive_rate),
                "threshold": float(threshold),
            }
            for false_positive_rate, true_positive_rate, threshold in zip(fpr, tpr, roc_thresholds)
        )
        curve_rows.extend(
            {
                "class": class_id,
                "class_label": class_label,
                "curve": "precision_recall",
                "x": float(class_recall),
                "y": float(class_precision),
                "threshold": float(pr_thresholds[index]) if index < len(pr_thresholds) else np.nan,
            }
            for index, (class_recall, class_precision) in enumerate(zip(recall, precision))
        )

    metrics: dict[str, float | str] = {
        "score_kind": score_kind,
        "macro_roc_auc_ovr": float(np.mean(auc_values)),
        "macro_average_precision_ovr": float(np.mean(average_precision_values)),
    }
    if score_kind == "probability":
        metrics["log_loss"] = float(log_loss(y_true, score_matrix, labels=labels))
        metrics["multiclass_brier_score"] = float(
            np.mean(np.sum((score_matrix - binary_targets) ** 2, axis=1))
        )
    return metrics, pd.DataFrame(curve_rows)


def _save_test_curves(curve_points: pd.DataFrame, model_name: str) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for class_label, class_points in curve_points.groupby("class_label", sort=False):
        roc_points = class_points[class_points["curve"] == "roc"]
        pr_points = class_points[class_points["curve"] == "precision_recall"].sort_values("x")
        auc = float(np.trapezoid(roc_points["y"], roc_points["x"]))
        axes[0].plot(roc_points["x"], roc_points["y"], label=f"{class_label} (AUC {auc:.3f})")
        axes[1].plot(pr_points["x"], pr_points["y"], label=str(class_label))
    axes[0].plot([0, 1], [0, 1], linestyle=":", color="black", linewidth=1)
    axes[0].set(title="One-vs-rest ROC", xlabel="False-positive rate", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1))
    axes[1].set(title="One-vs-rest precision-recall", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    axes[0].legend(title="Class", fontsize=8)
    axes[1].legend(title="Class", fontsize=8)
    figure.suptitle(f"{model_name}: held-out test score curves")
    figure.tight_layout()
    figure.savefig(config.FIGURES_DIR / "final_selected_model_roc_pr.png", dpi=160)
    plt.close(figure)


def evaluate_selected_model() -> tuple[dict[str, object], pd.DataFrame]:
    """Rank all candidates by validation macro F1, then test only the winner."""
    ranked = rank_validation_candidates()
    selection = load_selection()
    model_name = str(selection["model"])
    family = str(selection["family"])
    checkpoint_path = str((config.PROJECT_ROOT / str(selection["checkpoint"])).resolve())
    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f"Selected model checkpoint not found: {checkpoint_path}")

    y_test = np.load(config.Y_TEST_NPY)
    if family == "classical":
        model = joblib.load(checkpoint_path)
        test_waveforms = np.load(config.X_TEST_RAW_NPY)
        feature_set = "advanced" if hasattr(model, "ecg_feature_names_") else "legacy"
        test_features, feature_names = extract_features(test_waveforms, feature_set=feature_set)
        if tuple(feature_names) != getattr(model, "ecg_feature_names_", tuple(feature_names)):
            raise ValueError("The selected checkpoint and test feature schema differ.")
        predictions, score_matrix, score_kind = _predict_classical(model, test_features)
    elif family == "deep_learning":
        x_test = np.load(config.X_TEST_RAW_NPY)
        predictions, score_matrix, score_kind = _predict_deep_learning(model_name, checkpoint_path, x_test)
    else:
        raise ValueError(f"Unsupported model family in selection record: {family}")

    if len(predictions) != len(y_test):
        raise ValueError("Selected model predictions and test labels have different lengths.")

    metrics = metric_summary(y_test, predictions, model_name, "test")
    metrics.update(
        {
            "family": family,
            "selection_metric": selection["selection_metric"],
            "validation_macro_f1": selection["validation_macro_f1"],
        }
    )
    ranking_metrics, curve_points = _test_score_metrics(y_test, score_matrix, score_kind)
    metrics.update(ranking_metrics)
    per_class = per_class_metrics(y_test, predictions, model_name, "test")
    per_class["family"] = family
    binary_targets = label_binarize(
        y_test,
        classes=np.arange(config.EXPECTED_NUM_CLASSES),
    )
    per_class["roc_auc_ovr"] = [
        roc_auc_score(binary_targets[:, class_id], score_matrix[:, class_id])
        for class_id in range(config.EXPECTED_NUM_CLASSES)
    ]
    per_class["average_precision"] = [
        average_precision_score(binary_targets[:, class_id], score_matrix[:, class_id])
        for class_id in range(config.EXPECTED_NUM_CLASSES)
    ]
    confidence_intervals = bootstrap_metric_intervals(
        y_test,
        predictions,
        n_bootstrap=1000,
        random_seed=config.RANDOM_SEED,
    )
    matrix = confusion_matrix_df(
        y_test,
        predictions,
        labels=list(range(config.EXPECTED_NUM_CLASSES)),
    )

    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(config.FINAL_TEST_METRICS_CSV, index=False)
    per_class.to_csv(config.FINAL_TEST_PER_CLASS_CSV, index=False)
    confidence_intervals.to_csv(config.FINAL_TEST_CONFIDENCE_INTERVALS_CSV, index=False)
    matrix.to_csv(config.FINAL_TEST_CONFUSION_CSV)
    curve_points.insert(0, "model", model_name)
    curve_points.to_csv(config.FINAL_TEST_CURVE_POINTS_CSV, index=False)
    score_columns = {
        f"score_{label}": score_matrix[:, index]
        for index, label in enumerate(config.MITBIH_CLASS_LABELS)
    }
    score_output = pd.DataFrame(
        {
            "true_class": y_test,
            "true_label": [config.MITBIH_CLASS_LABELS[int(label)] for label in y_test],
            "predicted_class": predictions,
            "predicted_label": [config.MITBIH_CLASS_LABELS[int(label)] for label in predictions],
            **score_columns,
        }
    )
    score_output.to_csv(config.FINAL_TEST_SCORE_MATRIX_CSV, index=False)
    _save_test_curves(curve_points, model_name)
    figure = plot_confusion_matrix(
        matrix,
        title=f"{model_name} ({family}): final test set",
        output_path=config.FIGURES_DIR / "final_selected_model_confusion_matrix.png",
    )
    plt.close(figure)
    print("Validation candidate ranking")
    print(ranked[["rank", "model", "family", "macro_f1", "accuracy"]].to_string(index=False))
    print("\nSingle selected-model test result")
    print(pd.DataFrame([metrics]).to_string(index=False))
    return selection, ranked


def main() -> None:
    evaluate_selected_model()


if __name__ == "__main__":
    main()