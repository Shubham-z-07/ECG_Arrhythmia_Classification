"""Compare frozen checkpoints on the test split after validation selects the winner."""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from src import config
from src.features.extract_features import features_for_split
from src.models.evaluate import (
    bootstrap_metric_intervals, confusion_matrix_df, metric_summary,
    paired_macro_f1_interval, per_class_metrics,
)
from src.models.final_evaluation import _predict_classical, _predict_deep_learning, score_metrics
from src.models.final_report import plot_class_f1, plot_model_intervals
from src.visualization.benchmark_plots import (
    plot_paired_differences, plot_patient_minority, plot_test_confusions, plot_test_reliability, plot_test_score_curves,
)


def reliability_bins(y_true: np.ndarray, predictions: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    """Summarize top-label confidence using ten equal-width bins."""
    confidence = scores.max(axis=1)
    correct = predictions == y_true
    edges = np.linspace(0.0, 1.0, 11)
    bins = np.searchsorted(edges[1:-1], confidence, side="right")
    rows = []
    for index in np.unique(bins):
        mask = bins == index
        rows.append({
            "bin_lower": edges[index], "bin_upper": edges[index + 1], "count": int(mask.sum()),
            "mean_confidence": float(confidence[mask].mean()),
            "accuracy": float(correct[mask].mean()),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ranking = pd.read_csv(config.MODEL_CANDIDATE_VALIDATION_CSV)
    selection = json.loads(config.SELECTED_MODEL_JSON.read_text(encoding="utf-8"))
    selected_test = pd.read_csv(config.FINAL_TEST_METRICS_CSV)
    winner = selection["model"]
    if (
        ranking.empty or len(selected_test) != 1 or selected_test.iloc[0]["model"] != winner
        or ranking.iloc[0]["model"] != winner or not ranking["split"].eq("validation").all()
        or not ranking["family"].isin(["classical", "deep_learning"]).all()
        or not ranking["model"].is_unique or len(ranking) != selection["candidate_count"]
    ):
        raise ValueError("Run final evaluation to generate matching validation and selected-test records.")

    if config.RECORD_BENCHMARK:
        with config.PATIENT_SPLIT_MANIFEST.open("rb") as manifest:
            digest = hashlib.file_digest(manifest, "sha256").hexdigest()
        if digest != selection.get("patient_split_sha256"):
            raise ValueError("The patient split manifest changed after checkpoint selection.")

    signals = np.load(config.X_TEST_RAW_NPY)
    labels = np.load(config.Y_TEST_NPY)
    patients = np.load(config.PATIENT_GROUPS["test"]) if config.RECORD_BENCHMARK else None
    class_ids = list(range(config.EXPECTED_NUM_CLASSES))
    feature_cache = {}
    summary_rows = []
    class_rows = []
    intervals = []
    all_predictions = {}
    all_scores = {}
    matrices = {}
    calibration_rows = []
    patient_rows = []

    for candidate in ranking.itertuples(index=False):
        name = candidate.model
        suffix = ".joblib" if candidate.family == "classical" else ".pt"
        path = config.CHECKPOINTS_DIR / f"{name}{suffix}"
        with path.open("rb") as checkpoint:
            digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        expected = selection.get("candidate_checkpoint_sha256", {})
        if name == winner and digest != selection["checkpoint_sha256"]:
            raise ValueError("The selected test checkpoint has changed.")
        if config.RECORD_BENCHMARK and digest != expected.get(name):
            raise ValueError(f"{name} differs from the validation-frozen checkpoint.")
        if candidate.family == "classical":
            model = joblib.load(path)
            feature_set = "advanced" if hasattr(model, "ecg_feature_names_") else "legacy"
            if feature_set not in feature_cache:
                feature_cache[feature_set] = features_for_split(signals, "test", feature_set)
            features, feature_names = feature_cache[feature_set]
            if tuple(feature_names) != getattr(model, "ecg_feature_names_", tuple(feature_names)):
                raise ValueError(f"{name} requires a different feature schema.")
            predictions, scores, kind = _predict_classical(model, features)
        else:
            predictions, scores, kind = _predict_deep_learning(name, str(path), signals)

        metrics = metric_summary(labels, predictions, name, "test")
        if name == winner and any(
            not np.isclose(metrics[key], selected_test.iloc[0][key])
            for key in ("accuracy", "balanced_accuracy", "macro_f1")
        ):
            raise ValueError("The selected checkpoint and its reported test metrics disagree.")
        ranking_metrics, class_scores = score_metrics(labels, scores, kind)
        metrics.update(ranking_metrics)
        metrics.update(
            family=candidate.family, validation_rank=candidate.rank, selected_on_validation=name == winner,
            validation_macro_f1=candidate.macro_f1, checkpoint_sha256=digest,
        )
        if kind == "probability":
            bins = reliability_bins(labels, predictions, scores)
            calibration_rows.append(bins.assign(model=name))
            metrics["top_label_ece"] = np.average(
                (bins["accuracy"] - bins["mean_confidence"]).abs(), weights=bins["count"]
            )
        summary_rows.append(metrics)
        class_rows.append(per_class_metrics(labels, predictions, name, "test").merge(class_scores, on="class"))
        if patients is not None:
            for patient in np.unique(patients):
                mask = patients == patient
                subset = per_class_metrics(labels[mask], predictions[mask], name, "test")
                patient_rows.append(subset.assign(patient=patient))
        matrix = confusion_matrix_df(labels, predictions, class_ids)
        matrices[name] = matrix.to_numpy()
        intervals.append(bootstrap_metric_intervals(
            labels, predictions, random_seed=config.RANDOM_SEED, patients=patients,
        ).assign(model=name))
        all_predictions[name] = predictions
        all_scores[name] = scores

    summary = pd.DataFrame(summary_rows)
    per_class = pd.concat(class_rows, ignore_index=True)
    confidence = pd.concat(intervals, ignore_index=True)
    confidence = confidence.merge(summary[["model", "family"]], on="model")
    calibration = pd.concat(calibration_rows, ignore_index=True) if calibration_rows else pd.DataFrame()
    paired = pd.DataFrame(
        [
            {
                "reference": winner, "comparison": name, "split": "test", "n_bootstrap": 1000,
                **paired_macro_f1_interval(
                    labels, all_predictions[winner], predictions, random_seed=config.RANDOM_SEED, patients=patients,
                ),
            }
            for name, predictions in all_predictions.items() if name != winner
        ]
    )
    confusions = pd.DataFrame(
        [
            {"model": name, "true_class": actual, "predicted_class": predicted, "count": matrix[actual, predicted]}
            for name, matrix in matrices.items()
            for actual in class_ids
            for predicted in class_ids
        ]
    )

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in {
        "metrics": summary, "per_class_metrics": per_class, "confidence_intervals": confidence,
        "confusions": confusions, "paired_differences": paired, "calibration": calibration,
    }.items():
        frame.to_csv(config.TABLES_DIR / f"candidate_test_{name}.csv", index=False)

    if patient_rows:
        by_patient = pd.concat(patient_rows, ignore_index=True)
        by_patient = by_patient.loc[by_patient["support"] > 0]
        by_patient.to_csv(config.TABLES_DIR / "candidate_test_by_patient.csv", index=False)
        plot_patient_minority(by_patient, summary["model"].tolist())

    plot_model_intervals(
        summary, confidence, config.FIGURES_DIR / "candidate_test_comparison.png",
        "Patient holdout · 95% patient-bootstrap intervals"
        if patients is not None else "Frozen checkpoints on the test split · ordered by validation rank",
    )
    plot_class_f1(
        summary["model"].tolist(), per_class, config.FIGURES_DIR / "candidate_test_class_f1.png",
        "Test F1 by beat class · ordered by validation rank",
    )
    plot_test_confusions(matrices, winner)
    plot_test_score_curves(labels, all_scores, precision_recall=True)
    plot_test_score_curves(labels, all_scores, precision_recall=False)
    if not paired.empty:
        plot_paired_differences(paired, "candidate_test_paired_differences.png")
    if not calibration.empty:
        plot_test_reliability(calibration, summary)
    print(summary[["model", "validation_rank", "macro_f1", "balanced_accuracy", "macro_average_precision_ovr"]].to_string(index=False))


if __name__ == "__main__":
    main()
