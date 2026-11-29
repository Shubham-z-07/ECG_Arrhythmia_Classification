import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from src import config
from src.deep_learning import training


class TinyECGModel(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(1, num_classes)

    def forward(self, signals: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(signals).squeeze(-1))


class DeepLearningTrainingTests(unittest.TestCase):
    def test_external_validation_labels_do_not_change_checkpoint(self) -> None:
        rng = np.random.default_rng(42)
        y_train = np.repeat(np.arange(config.EXPECTED_NUM_CLASSES), 15)
        x_train = (
            y_train[:, None] * 0.1
            + rng.normal(0, 0.02, size=(len(y_train), 187))
        ).astype(np.float32)
        y_validation = np.repeat(np.arange(config.EXPECTED_NUM_CLASSES), 5)
        x_validation = (
            y_validation[:, None] * 0.1
            + rng.normal(0, 0.02, size=(len(y_validation), 187))
        ).astype(np.float32)

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            overrides = {
                "CHECKPOINTS_DIR": root / "checkpoints",
                "METRICS_DIR": root / "metrics",
                "FIGURES_DIR": root / "figures",
                "DEEP_LEARNING_VALIDATION_METRICS_CSV": root / "metrics" / "validation.csv",
                "DEEP_LEARNING_VALIDATION_PER_CLASS_CSV": root / "metrics" / "per_class.csv",
                "DEEP_LEARNING_HISTORY_CSV": root / "metrics" / "history.csv",
                "DEEP_LEARNING_EXPERIMENT_JSON": root / "metrics" / "experiment.json",
            }
            with (
                patch.object(training, "MODEL_FACTORIES", {"tiny_ecg": TinyECGModel}),
                patch.object(
                    training,
                    "_load_splits",
                    return_value=(x_train, y_train, x_validation, y_validation),
                ),
                patch.multiple(config, **overrides),
            ):
                training.train_candidates(max_epochs=1, batch_size=25, patience=1)
                checkpoint = torch.load(
                    root / "checkpoints" / "tiny_ecg.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                first_weights = {
                    name: tensor.clone()
                    for name, tensor in checkpoint["model_state_dict"].items()
                }

                patcher = patch.object(
                    training,
                    "_load_splits",
                    return_value=(
                        x_train,
                        y_train,
                        x_validation,
                        np.roll(y_validation, 1),
                    ),
                )
                with patcher:
                    training.train_candidates(max_epochs=1, batch_size=25, patience=1)

                second_checkpoint = torch.load(
                    root / "checkpoints" / "tiny_ecg.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                for name, tensor in first_weights.items():
                    self.assertTrue(
                        torch.equal(tensor, second_checkpoint["model_state_dict"][name])
                    )


if __name__ == "__main__":
    unittest.main()
