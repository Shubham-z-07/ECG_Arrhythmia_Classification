"""Command-line entry point for ECG deep-learning training."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.deep_learning.models import MODEL_FACTORIES
from src.deep_learning.training import train_candidates
from src.models.evaluate import metric_summary
from src.models.final_evaluation import _predict_deep_learning


def score_test(candidates: list[str], output_dir: Path | None = None) -> pd.DataFrame:
    """Score the saved neural checkpoints on the supplied test beats."""
    checkpoints = output_dir / "checkpoints" if output_dir is not None else config.CHECKPOINTS_DIR
    metrics_dir = output_dir / "metrics" if output_dir is not None else config.METRICS_DIR
    signals, labels = np.load(config.X_TEST_RAW_NPY), np.load(config.Y_TEST_NPY)
    rows = []
    for name in candidates:
        checkpoint = checkpoints / f"{name}.pt"
        with checkpoint.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        predictions, _, _ = _predict_deep_learning(name, str(checkpoint), signals)
        rows.append({**metric_summary(labels, predictions, name, "test"), "checkpoint_sha256": digest})
    scores = pd.DataFrame(rows)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(metrics_dir / "deep_learning_test_metrics.csv", index=False)
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", dest="candidate_names", nargs="+", choices=tuple(MODEL_FACTORIES))
    parser.add_argument("--epochs", dest="max_epochs", type=int, default=25, help="Maximum training epochs per model.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=5, help="Early-stopping patience in epochs.")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--cnn-channels", type=int, default=32, help="CNN channels in the first stage.")
    parser.add_argument("--cnn-dropout", type=float, default=0.25, help="CNN classifier dropout probability.")
    parser.add_argument("--transformer-width", type=int, default=64, help="Token width, divisible by four.")
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-dropout", type=float, default=0.1, help="Dropout in the encoder blocks.")
    parser.add_argument(
        "--output-dir", type=Path, help="Write checkpoints, metrics, and figures to a separate run directory.",
    )
    parser.add_argument("--evaluate-test", action="store_true", help="Score the frozen checkpoints after training.")
    settings = vars(parser.parse_args())
    evaluate_test = settings.pop("evaluate_test")
    if settings["candidate_names"] is not None:
        settings["candidate_names"] = tuple(settings["candidate_names"])
    try:
        results = train_candidates(**settings)
    except ValueError as error:
        parser.error(str(error))
    if evaluate_test:
        scores = score_test(results["summary"]["model"].tolist(), settings["output_dir"])
        print("Deep-learning test results")
        print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
