import json
import os
from dataclasses import dataclass, replace

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

from src import config
from src.data.group_splits import grouped_cv_folds
from src.features.extract_features import extract_features
from src.features.record_context import CONTEXT_NAMES
from src.models.evaluate import confusion_matrix_df, metric_summary, per_class_metrics
from src.models.morphology_forest import MorphologyRandomForestClassifier
from src.visualization.result_plots import save_confusion_matrix, save_metric_barplot

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: BaseEstimator
    param_grid: list[dict]
    uses_sample_weight: bool = False
    cv_splits: int = 3
    cv_n_estimators: int | None = None
    tune_class_scores: bool = False


def load_features() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.load(config.FEATURES_TRAIN_NPY),
        np.load(config.Y_TRAIN_NPY),
        np.load(config.FEATURES_VAL_NPY),
        np.load(config.Y_VAL_NPY),
    )


def model_specs(feature_names: list[str] | None = None) -> list[ModelSpec]:
    jobs = max(1, int(os.environ.get("ECG_CLASSICAL_JOBS", "3")))
    if feature_names is None:
        _, feature_names = extract_features(np.zeros((1, config.ECG_BEAT_LENGTH), dtype=np.float32))
        if config.RECORD_BENCHMARK:
            feature_names.extend(CONTEXT_NAMES)
    template_columns = tuple(
        index for index, name in enumerate(feature_names) if name.startswith("template_sample_")
    )
    early_shape_columns = tuple(column for column in template_columns if int(feature_names[column][-3:]) <= 24)
    window_mean_columns = tuple(
        index for index, name in enumerate(feature_names)
        if name.startswith("morph_") and name.endswith("_mean")
    )
    duration_column = feature_names.index("observed_duration_s")
    search_columns = (*early_shape_columns, *window_mean_columns, duration_column)
    specs = [
        ModelSpec(
            name="logistic_regression",
            estimator=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=800,
                            tol=1e-3,
                            random_state=config.RANDOM_SEED,
                        ),
                    ),
                ]
            ),
            param_grid=[{"model__C": [0.1, 1.0], "model__class_weight": [None, "balanced"]}],
        ),
        ModelSpec(
            name="linear_svm",
            estimator=Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        LinearSVC(
                            dual=False,
                            max_iter=2000,
                            random_state=config.RANDOM_SEED,
                        ),
                    ),
                ]
            ),
            param_grid=[{"model__C": [0.1, 1.0], "model__class_weight": [None, "balanced"]}],
        ),
        ModelSpec(
            name="random_forest_features",
            estimator=RandomForestClassifier(
                n_estimators=96, max_samples=0.70, n_jobs=jobs, random_state=config.RANDOM_SEED
            ),
            param_grid=[
                {"class_weight": [None, "balanced_subsample"], "max_features": ["sqrt"], "min_samples_leaf": [1]},
            ],
            cv_n_estimators=32,
        ),
        ModelSpec(
            name="random_forest",
            estimator=MorphologyRandomForestClassifier(
                template_columns,
                search_columns=search_columns,
                n_estimators=256,
                class_weight="balanced_subsample",
                max_samples=0.70,
                n_jobs=jobs,
                random_state=config.RANDOM_SEED,
            ),
            param_grid=[
                {"criterion": ["gini"], "max_samples": [0.70]},
                {"criterion": ["entropy"], "max_samples": [0.85]},
            ],
            cv_n_estimators=64,
            tune_class_scores=True,
        ),
    ]

    if XGBClassifier is not None:
        specs.append(
            ModelSpec(
                name="xgboost",
                estimator=XGBClassifier(
                    objective="multi:softprob",
                    num_class=config.EXPECTED_NUM_CLASSES,
                    eval_metric="mlogloss",
                    n_estimators=240,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    tree_method="hist",
                    n_jobs=jobs,
                    random_state=config.RANDOM_SEED,
                ),
                param_grid=[
                    {"max_depth": [5], "learning_rate": [0.08], "sample_weight_power": [0.0, 0.5]},
                    {"max_depth": [7], "learning_rate": [0.06], "sample_weight_power": [0.5]},
                ],
                uses_sample_weight=True,
            )
        )

    if config.RECORD_BENCHMARK:
        left = feature_names.index("morph_24_48_mean")
        middle = feature_names.index("morph_40_72_mean")
        right = feature_names.index("morph_64_104_mean")
        qrs_width = feature_names.index("qrs_proxy_duration_s")
        qrs_coordinates = tuple(
            column for column in template_columns if 32 <= int(feature_names[column][-3:]) <= 95
        )
        context_morphology = tuple(
            feature_names.index(name) for name in CONTEXT_NAMES if not name.startswith("rr_")
        )
        focused_columns = tuple(
            index for index, name in enumerate(feature_names) if not (
                name in CONTEXT_NAMES
                or name.startswith(("morph_24_48_", "morph_40_72_", "morph_64_104_"))
                or name in {"spectral_centroid", "spectral_rolloff_85", "spectral_entropy"}
                or (name.startswith("fdm_") and name.endswith("_energy_fraction"))
                or (name.startswith("spline_detail_") and name.endswith("_rms"))
            )
        )
        for i, spec in enumerate(specs):
            if spec.name == "random_forest":
                specs[i] = replace(
                    spec,
                    estimator=spec.estimator.set_params(
                        search_columns=(*qrs_coordinates, left, middle, right, qrs_width)
                    ),
                    cv_n_estimators=40,
                    param_grid=[
                        {"criterion": ["entropy"], "min_samples_leaf": [2],
                         "class_weight": ["balanced_subsample"], "max_samples": [0.85]},
                        {"criterion": ["entropy"], "min_samples_leaf": [3], "max_features": [0.12],
                         "class_weight": [None], "max_samples": [0.85]},
                        {"criterion": ["entropy"], "min_samples_leaf": [2],
                         "class_weight": ["balanced_subsample"], "max_samples": [0.85],
                         "drop_columns": [context_morphology]},
                        {"criterion": ["entropy"], "min_samples_leaf": [2],
                         "class_weight": ["balanced_subsample"], "max_samples": [0.85],
                         "patient_weight_power": [0.5]},
                        {"criterion": ["entropy"], "min_samples_leaf": [3], "max_features": [0.5],
                         "class_weight": [None], "max_samples": [0.85], "drop_columns": [focused_columns],
                         "use_template_distances": [False], "patient_weight_power": [0.0, 0.5]},
                    ],
                )
            elif spec.name == "xgboost":
                specs[i] = replace(spec, cv_n_estimators=112)
    return specs


def fit_with_optional_weights(
    estimator: BaseEstimator,
    x: np.ndarray,
    y: np.ndarray,
    uses_sample_weight: bool,
    sample_weight_power: float = 1.0,
) -> BaseEstimator:
    if uses_sample_weight and sample_weight_power:
        sample_weight = compute_sample_weight(class_weight="balanced", y=y) ** sample_weight_power
        estimator.fit(x, y, sample_weight=sample_weight / sample_weight.mean())
    else:
        estimator.fit(x, y)
    return estimator


def _fit_candidate(
    spec: ModelSpec, params: dict, x: np.ndarray, y: np.ndarray, *,
    cross_validation: bool = False, patients: np.ndarray | None = None,
    fit_distances: np.ndarray | None = None
) -> BaseEstimator:
    estimator_params = params.copy()
    if cross_validation and spec.cv_n_estimators is not None:
        estimator_params["n_estimators"] = spec.cv_n_estimators
    weight_power = estimator_params.pop("sample_weight_power", 1.0)
    estimator = clone(spec.estimator).set_params(**estimator_params)
    if patients is not None and isinstance(estimator, MorphologyRandomForestClassifier):
        if fit_distances is not None and estimator.use_template_distances:
            estimator._fit_forest(x, y, patients, fit_distances)
            return estimator
        return estimator.fit(x, y, groups=patients)
    return fit_with_optional_weights(estimator, x, y, spec.uses_sample_weight, weight_power)


def tune_class_score_weights(
    scores: np.ndarray, labels: np.ndarray, classes: np.ndarray
) -> tuple[np.ndarray, float]:
    """Optimize label decisions using only out-of-fold training probabilities."""
    class_count = len(classes)
    classes = np.asarray(classes)
    class_indices = np.searchsorted(classes, labels)
    support = np.bincount(class_indices, minlength=class_count)
    weights = np.ones(class_count)
    scales = np.geomspace(0.25, 4.0, 17)

    def macro_f1() -> float:
        predicted = (scores * weights).argmax(axis=1)
        correct = predicted == class_indices
        true_positive = np.bincount(predicted[correct], minlength=class_count)
        predicted_count = np.bincount(predicted, minlength=class_count)
        return float(np.mean(2 * true_positive / (support + predicted_count)))

    best = macro_f1()
    majority_class = support.argmax()
    minority_classes = [index for index in np.argsort(support) if index != majority_class]
    for _ in range(2):
        for index in minority_classes:
            best_weight = weights[index]
            for weight in scales:
                weights[index] = weight
                score = macro_f1()
                if score > best:
                    best, best_weight = score, weight
            weights[index] = best_weight
    return weights, best


def select_model(
    spec: ModelSpec,
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    patients: np.ndarray | None = None,
    folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[BaseEstimator, dict, list[dict]]:
    if spec.cv_splits < 2:
        raise ValueError("Cross-validation requires at least two folds.")
    classes, class_counts = np.unique(y_train, return_counts=True)
    if len(class_counts) < 2:
        raise ValueError("Cross-validation requires at least two classes.")
    if class_counts.min() < spec.cv_splits:
        raise ValueError("Each class must have at least one sample per cross-validation fold.")

    cross_validator = StratifiedKFold(
        n_splits=spec.cv_splits,
        shuffle=True,
        random_state=config.RANDOM_SEED,
    )
    best_params = None
    best_macro_f1 = -np.inf
    best_class_score_weights = None
    tuning_rows = []

    if folds is not None:
        splits = folds
    elif patients is not None:
        splits = grouped_cv_folds(y_train, patients, spec.cv_splits)
    else:
        splits = list(cross_validator.split(x_train, y_train))
    grids = list(ParameterGrid(spec.param_grid))
    fold_distances = [(None, None)] * len(splits)
    if (
        patients is not None and spec.tune_class_scores
        and isinstance(spec.estimator, MorphologyRandomForestClassifier) and any(params.get("use_template_distances", spec.estimator.use_template_distances) for params in grids)
    ):
        for index, (fit, tuning) in enumerate(splits):
            matcher = clone(spec.estimator)
            fit_distances = matcher._prepare_templates(x_train[fit], y_train[fit], patients[fit])
            fold_distances[index] = (fit_distances, matcher._query_templates(x_train[tuning]))

    for params in grids:
        fold_scores = []
        oof_scores = np.empty((len(y_train), len(classes))) if spec.tune_class_scores else None
        pooled_predictions = np.empty_like(y_train) if patients is not None else None
        for (train_indices, validation_indices), (fit_distances, validation_distances) in zip(splits, fold_distances):
            estimator = _fit_candidate(
                spec, params, x_train[train_indices], y_train[train_indices], cross_validation=True,
                patients=None if patients is None else patients[train_indices],
                fit_distances=fit_distances,
            )
            x_fold = x_train[validation_indices]
            if oof_scores is None:
                predictions = estimator.predict(x_fold)
            else:
                if validation_distances is not None and estimator.use_template_distances:
                    probabilities = estimator._weighted_scores(x_fold, validation_distances)
                else:
                    probabilities = estimator.predict_proba(x_fold)
                oof_scores[validation_indices] = probabilities
                predictions = classes[probabilities.argmax(axis=1)]
            if pooled_predictions is not None:
                pooled_predictions[validation_indices] = predictions
            fold_scores.append(
                metric_summary(
                    y_train[validation_indices],
                    predictions,
                    spec.name,
                    "cross_validation",
                )
            )

        scores = pd.DataFrame(fold_scores)
        row = {
            "model": spec.name,
            "split": "cross_validation",
            "cv_folds": len(splits),
            "grouped_by_patient": patients is not None,
            "cv_n_estimators": spec.cv_n_estimators,
            "params": json.dumps(params, sort_keys=True),
        }
        for metric in (
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "weighted_f1",
            "matthews_corrcoef",
            "cohen_kappa",
        ):
            row[metric] = float(scores[metric].mean())
            row[f"{metric}_std"] = float(scores[metric].std(ddof=0))
        comparison_score = row["macro_f1"]
        if pooled_predictions is not None:
            comparison_score = f1_score(y_train, pooled_predictions, average="macro")
            row["pooled_oof_macro_f1"] = comparison_score
        class_score_weights = None
        if oof_scores is not None:
            class_score_weights, comparison_score = tune_class_score_weights(oof_scores, y_train, classes)
            row["tuned_oof_macro_f1"] = comparison_score
            row["class_score_weights"] = json.dumps(class_score_weights.tolist())
            if patients is not None:
                tuned = classes[(oof_scores * class_score_weights).argmax(axis=1)]
                for class_id, label in ((1, "S"), (3, "F")):
                    row[f"tuned_oof_f1_{label}"] = f1_score(y_train == class_id, tuned == class_id, zero_division=0)
        tuning_rows.append(row)
        print(
            f"{spec.name} fold-mean macro F1={row['macro_f1']:.4f}, "
            f"tuning score={comparison_score:.4f} for {row['params']}",
            flush=True,
        )

        if comparison_score > best_macro_f1:
            best_macro_f1 = comparison_score
            best_params = params
            best_class_score_weights = class_score_weights

    if best_params is None:
        raise RuntimeError(f"No parameters were selected for {spec.name}.")
    best_model = _fit_candidate(spec, best_params, x_train, y_train, patients=patients)
    if best_class_score_weights is not None:
        best_model.class_score_weights_ = best_class_score_weights
        best_params = {**best_params, "class_score_weights": best_class_score_weights.tolist()}
    return best_model, best_params, tuning_rows


def evaluate_validation_candidate(
    model: BaseEstimator,
    model_name: str,
    best_params: dict,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[dict, pd.DataFrame]:
    labels = list(range(config.EXPECTED_NUM_CLASSES))
    predictions = model.predict(x_val)
    summary = metric_summary(y_val, predictions, model_name, "validation")
    summary["family"] = "classical"
    summary["params"] = json.dumps(best_params, sort_keys=True)
    per_class = per_class_metrics(y_val, predictions, model_name, "validation")
    matrix = confusion_matrix_df(y_val, predictions, labels=labels)
    matrix.to_csv(config.METRICS_DIR / f"{model_name}_validation_confusion_matrix.csv")
    save_confusion_matrix(
        matrix,
        config.FIGURES_DIR / f"{model_name}_validation_confusion_matrix.png",
        title=f"{model_name} validation confusion matrix",
    )
    return summary, per_class


def main() -> None:
    config.CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    x_train, y_train, x_val, y_val = load_features()
    feature_names = config.FEATURE_NAMES_TXT.read_text(encoding="utf-8").splitlines()
    if (
        x_train.shape != (len(y_train), len(feature_names))
        or x_val.shape != (len(y_val), len(feature_names))
        or not any(name.startswith("template_sample_") for name in feature_names)
    ):
        raise ValueError("Regenerate the current train and validation features before training.")

    validation_rows = []
    validation_per_class = []
    all_tuning_rows = []

    specs = model_specs(feature_names)
    patients = np.load(config.PATIENT_GROUPS["train"]) if config.RECORD_BENCHMARK else None
    folds = None
    if patients is not None:
        folds = grouped_cv_folds(y_train, patients, specs[0].cv_splits)
        fold_rows = [
            {"fold": fold_id, "patient": patient, "role": role, "beats": int(np.count_nonzero(patients[indices] == patient))}
            for fold_id, (fit, tuning) in enumerate(folds, start=1)
            for role, indices in (("fit", fit), ("tuning", tuning))
            for patient in np.unique(patients[indices])
        ]
        config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(fold_rows).to_csv(config.TABLES_DIR / "classical_patient_folds.csv", index=False)
    for spec in specs:
        model, best_params, tuning_rows = select_model(spec, x_train, y_train, patients=patients, folds=folds)
        model.ecg_feature_names_ = tuple(feature_names)
        all_tuning_rows.extend(tuning_rows)
        validation_row, per_class = evaluate_validation_candidate(
            model,
            spec.name,
            best_params,
            x_val,
            y_val,
        )
        validation_rows.append(validation_row)
        validation_per_class.append(per_class)
        joblib.dump(model, config.CHECKPOINTS_DIR / f"{spec.name}.joblib", compress=3)
        print(f"{spec.name} validation macro F1={validation_row['macro_f1']:.4f}", flush=True)

    summary = pd.DataFrame(validation_rows).sort_values("macro_f1", ascending=False)
    per_class = pd.concat(validation_per_class, ignore_index=True)
    tuning = pd.DataFrame(all_tuning_rows).sort_values(["model", "macro_f1"], ascending=[True, False])

    summary.to_csv(config.CLASSICAL_MODEL_SUMMARY_CSV, index=False)
    per_class.to_csv(config.CLASSICAL_PER_CLASS_CSV, index=False)
    tuning.to_csv(config.CLASSICAL_TUNING_CSV, index=False)
    save_metric_barplot(summary, config.FIGURES_DIR / "classical_model_metrics.png")

    print("Classical validation candidates")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
