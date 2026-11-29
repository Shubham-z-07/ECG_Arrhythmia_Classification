"""Select one classical or deep-learning candidate using validation metrics."""

from datetime import datetime, timezone
import hashlib
import json

import numpy as np

import pandas as pd

from src import config


def rank_validation_candidates() -> pd.DataFrame:
    classical = pd.read_csv(config.CLASSICAL_MODEL_SUMMARY_CSV)
    deep_learning = pd.read_csv(config.DEEP_LEARNING_VALIDATION_METRICS_CSV)
    candidates = pd.concat([classical, deep_learning], ignore_index=True, sort=False)
    if candidates.empty:
        raise ValueError("No validation-scored model candidates were found.")
    metrics = ["macro_f1", "accuracy", "weighted_f1", "balanced_accuracy"]
    required_columns = {"model", "family", "split", *metrics}
    missing_columns = required_columns.difference(candidates.columns)
    if missing_columns:
        raise ValueError(f"Candidate metrics are missing columns: {sorted(missing_columns)}")

    if not candidates["split"].eq("validation").all():
        raise ValueError("Candidate selection accepts validation metrics only.")
    if candidates["model"].duplicated().any() or not candidates["family"].isin(["classical", "deep_learning"]).all():
        raise ValueError("Each candidate must have a unique name and a recognized model family.")
    scores = candidates[metrics].to_numpy()
    if not (np.isfinite(scores) & (scores >= 0) & (scores <= 1)).all():
        raise ValueError("Candidate ranking metrics must be finite scores between zero and one.")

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
    with checkpoint_path.open("rb") as checkpoint:
        checkpoint_sha256 = hashlib.file_digest(checkpoint, "sha256").hexdigest()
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
        "checkpoint_sha256": checkpoint_sha256,
        "random_seed": config.RANDOM_SEED,
    }
    if config.RECORD_BENCHMARK:
        manifest = json.loads(config.PATIENT_SPLIT_MANIFEST.read_text(encoding="utf-8"))
        for split, path in config.PATIENT_GROUPS.items():
            if set(np.load(path)) != set(manifest[split]):
                raise ValueError(f"The prepared {split} patients differ from the locked manifest.")
        frozen = {}
        for candidate in ranked.itertuples(index=False):
            extension = ".joblib" if candidate.family == "classical" else ".pt"
            path = config.CHECKPOINTS_DIR / f"{candidate.model}{extension}"
            with path.open("rb") as checkpoint:
                frozen[candidate.model] = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        selection["candidate_checkpoint_sha256"] = frozen
        with config.PATIENT_SPLIT_MANIFEST.open("rb") as manifest:
            selection["patient_split_sha256"] = hashlib.file_digest(manifest, "sha256").hexdigest()
    config.SELECTED_MODEL_JSON.write_text(json.dumps(selection, indent=2), encoding="utf-8")
    return ranked


def load_selection() -> dict[str, object]:
    if not config.SELECTED_MODEL_JSON.exists():
        rank_validation_candidates()
    return json.loads(config.SELECTED_MODEL_JSON.read_text(encoding="utf-8"))