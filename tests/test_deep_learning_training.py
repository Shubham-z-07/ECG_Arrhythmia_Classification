import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from src import config
from src.deep_learning import training
from src.deep_learning.models import ECGTransformer
from src.deep_learning.train import score_test
from src.models.final_evaluation import _predict_deep_learning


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

    def test_transformer_inference_uses_the_checkpoint_patch_stride(self) -> None:
        seed = 42
        torch.manual_seed(seed)
        signals = np.random.default_rng(seed).normal(size=(5, 187)).astype(np.float32)
        model_init = {"num_classes": config.EXPECTED_NUM_CLASSES, "patch_stride": 4}
        model = ECGTransformer(**model_init).eval()
        with torch.inference_mode():
            expected = torch.softmax(model(torch.from_numpy(signals[:, None, :])), dim=1).numpy()

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "transformer.pt"
            torch.save({"model_state_dict": model.state_dict(), "model_init": model_init}, checkpoint)
            predictions, scores, kind = _predict_deep_learning("ecg_transformer", str(checkpoint), signals)

        self.assertEqual(kind, "probability")
        np.testing.assert_array_equal(predictions, expected.argmax(axis=1))
        np.testing.assert_allclose(scores, expected, atol=2e-6)

    def test_custom_training_settings_round_trip_in_a_run_directory(self) -> None:
        rng = np.random.default_rng(42)
        y_train = np.repeat(np.arange(config.EXPECTED_NUM_CLASSES), 15)
        y_validation = np.repeat(np.arange(config.EXPECTED_NUM_CLASSES), 5)
        x_train = rng.normal(size=(len(y_train), config.ECG_BEAT_LENGTH)).astype(np.float32)
        x_validation = rng.normal(size=(len(y_validation), config.ECG_BEAT_LENGTH)).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "experiment"
            signals, labels = root / "test_signals.npy", root / "test_labels.npy"
            np.save(signals, x_validation)
            np.save(labels, y_validation)
            with (
                patch.object(training, "_load_splits", return_value=(x_train, y_train, x_validation, y_validation)),
                patch.multiple(config, CHECKPOINTS_DIR=root / "default", X_TEST_RAW_NPY=signals, Y_TEST_NPY=labels),
            ):
                results = training.train_candidates(
                    max_epochs=1, batch_size=25, weight_decay=0, cnn_channels=8, cnn_dropout=0.3,
                    transformer_width=12, transformer_layers=1, transformer_dropout=0.2, output_dir=output,
                )
                metrics = score_test(results["summary"]["model"].tolist(), output)
            self.assertFalse((root / "default").exists())
            self.assertEqual(set(metrics["model"]), {"residual_cnn_1d", "ecg_transformer"})
            self.assertTrue(metrics["split"].eq("test").all())
            self.assertTrue(metrics["checkpoint_sha256"].str.fullmatch("[0-9a-f]{64}").all())
            self.assertTrue((output / "metrics" / "deep_learning_test_metrics.csv").is_file())
            experiment = json.loads((output / "metrics" / config.DEEP_LEARNING_EXPERIMENT_JSON.name).read_text())
            self.assertEqual(experiment["training"]["weight_decay"], 0)
            self.assertEqual(experiment["model_init"]["residual_cnn_1d"]["base_channels"], 8)
            self.assertEqual(experiment["model_init"]["ecg_transformer"]["num_layers"], 1)


if __name__ == "__main__":
    unittest.main()
