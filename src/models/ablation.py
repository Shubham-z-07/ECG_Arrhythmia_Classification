"""Measure the contribution of feature blocks using the same Random Forest."""

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score

from src import config
from src.features.record_context import CONTEXT_NAMES
from src.models.classical import load_features
from src.models.evaluate import metric_summary


def run_feature_ablation() -> pd.DataFrame:
    x_train, y_train, x_val, y_val = load_features()
    full_model = joblib.load(config.CHECKPOINTS_DIR / "random_forest_features.joblib")
    names = np.asarray(config.FEATURE_NAMES_TXT.read_text(encoding="utf-8").splitlines())
    if tuple(names) != full_model.ecg_feature_names_:
        raise ValueError("The fitted Random Forest and stored feature schema differ.")

    is_fdm = np.char.startswith(names, "fdm_")
    is_spline = np.char.startswith(names, "spline_detail_")
    is_morphology = (
        np.char.startswith(names, "morph_")
        | np.char.startswith(names, "template_sample_")
        | (names == "observed_duration_s")
    )
    full = np.ones(len(names), dtype=bool)
    variants = {
        "legacy": ~(is_morphology | is_fdm | is_spline),
        "without_fourier_bands": ~is_fdm,
        "without_spline_details": ~is_spline,
        "all_engineered_features": full,
    }

    if config.RECORD_BENCHMARK:
        is_context = np.isin(names, CONTEXT_NAMES)
        is_rr = np.char.startswith(names, "rr_")
        variants = {
            "waveform_only": ~is_context,
            "without_rr_context": ~is_rr,
            "without_qrs_context": ~(is_context & ~is_rr),
            "without_fourier_bands": ~is_fdm,
            "without_spline_details": ~is_spline,
            "all_engineered_features": full,
        }

    rows = []
    for variant, columns in variants.items():
        model = full_model
        if not columns.all():
            model = clone(full_model).fit(x_train[:, columns], y_train)
        predictions = model.predict(x_val[:, columns])
        row = metric_summary(y_val, predictions, variant, "validation")
        row["feature_count"] = int(columns.sum())
        if config.RECORD_BENCHMARK:
            for class_id, label in ((1, "S"), (3, "F")):
                row[f"f1_{label}"] = f1_score(y_val == class_id, predictions == class_id, zero_division=0)
        rows.append(row)
        print(f"{variant}: validation macro F1={row['macro_f1']:.4f}", flush=True)

    summary = pd.DataFrame(rows).rename(columns={"model": "feature_set"})
    full_macro_f1 = float(summary.loc[summary["feature_set"] == "all_engineered_features", "macro_f1"].iloc[0])
    summary["macro_f1_change_vs_full"] = summary["macro_f1"] - full_macro_f1
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(config.TABLES_DIR / "random_forest_feature_ablation.csv", index=False)
    return summary


if __name__ == "__main__":
    run_feature_ablation()
