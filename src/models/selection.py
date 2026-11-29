"""Select one classical or deep-learning candidate using validation metrics."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import pandas as pd

from src import config


def rank_validation_candidates() -> pd.DataFrame:
    classical = pd.read_csv(config.CLASSICAL_MODEL_SUMMARY_CSV)
    deep_learning = pd.read_csv(config.DEEP_LEARNING_VALIDATION_METRICS_CSV)
    candidates = pd.concat([classical, deep_learning], ignore_index=True, sort=False)
    if candidates.empty:
        raise ValueError("No validation-scored model candidates were found.")
    if not candidates["split"].eq("validation").all():
        raise ValueError("Candidate selection accepts validation metrics only.")
    required_columns = {"model", "family", "macro_f1", "accuracy", "weighted_f1"}
    missing_columns = required_columns.difference(candidates.columns)
    if missing_columns:
        raise ValueError(f"Candidate metrics are missing columns: {sorted(missing_columns)}")

    ranked = candidates.sort_values(
        ["macro_f1", "accuracy", "model"],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    config.MODEL_CANDIDATE_VALIDATION_CSV.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(config.MODEL_CANDIDATE_VALIDATION_CSV, index=False)

    winner = ranked.iloc[0]
    checkpoint_suffix = ".joblib" if winner["family"] == "classical" else ".pt"
    checkpoint_path = config.CHECKPOINTS_DIR / f"{winner['model']}{checkpoint_suffix}"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Candidate checkpoint not found: {checkpoint_path}")
    checkpoint_relative_path = checkpoint_path.resolve().relative_to(config.PROJECT_ROOT.resolve())
    raw_params = winner.get("params")
    if isinstance(raw_params, str) and raw_params:
        model_parameters = json.loads(raw_params)
    elif pd.notna(raw_params):
        model_parameters = raw_params
    else:
        model_parameters = {}
    selection = {
        "model": str(winner["model"]),
        "family": str(winner["family"]),
        "selected_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_rank": 1,
        "candidate_count": int(len(ranked)),
        "selection_metric": "validation_macro_f1",
        "validation_macro_f1": float(winner["macro_f1"]),
        "validation_accuracy": float(winner["accuracy"]),
        "validation_balanced_accuracy": float(winner.get("balanced_accuracy", float("nan"))),
        "model_parameters": model_parameters,
        "checkpoint": checkpoint_relative_path.as_posix(),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "random_seed": config.RANDOM_SEED,
    }
    config.SELECTED_MODEL_JSON.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    return ranked


def load_selection() -> dict[str, object]:
    if not config.SELECTED_MODEL_JSON.exists():
        rank_validation_candidates()
    return json.loads(config.SELECTED_MODEL_JSON.read_text(encoding="utf-8"))