"""Training and evaluation workflow for ECG deep-learning models."""

from copy import deepcopy
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split

from src import config
from src.deep_learning.models import MODEL_FACTORIES
from src.deep_learning.reporting import (
    plot_confusion_matrix,
    plot_model_comparison,
    plot_training_history,
)
from src.models.evaluate import confusion_matrix_df, metric_summary, per_class_metrics


class BeatDataset(Dataset):
    def __init__(self, signals: np.ndarray, labels: np.ndarray, augment: bool = False) -> None:
        self.signals = torch.from_numpy(np.asarray(signals, dtype=np.float32).copy()).unsqueeze(1)
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.int64).copy())
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        signal = self.signals[index]
        if self.augment:
            signal = signal * torch.empty(1, 1).uniform_(0.9, 1.1)
            signal = signal + torch.randn_like(signal) * 0.01
        return signal, self.labels[index]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_splits() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.load(config.X_TRAIN_RAW_NPY),
        np.load(config.Y_TRAIN_NPY),
        np.load(config.X_VAL_RAW_NPY),
        np.load(config.Y_VAL_NPY),
    )


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_count = 0
    all_targets = []
    all_predictions = []

    for signals, labels in loader:
        signals = signals.to(device)
        labels = labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(signals)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_count += batch_size
        all_targets.append(labels.detach().cpu().numpy())
        all_predictions.append(logits.argmax(dim=1).detach().cpu().numpy())

    targets = np.concatenate(all_targets)
    predictions = np.concatenate(all_predictions)
    metrics = metric_summary(targets, predictions, "", "")
    metrics["loss"] = total_loss / total_count
    return metrics, targets, predictions


def train_candidates(
    max_epochs: int = 25,
    batch_size: int = 256,
    patience: int = 5,
    learning_rate: float = 1e-3,
    candidate_names: tuple[str, ...] | None = None,
    *,
    weight_decay: float = 1e-4,
    cnn_channels: int = 32,
    cnn_dropout: float = 0.25,
    transformer_width: int = 64,
    transformer_layers: int = 2,
    transformer_dropout: float = 0.1,
    output_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Train deep-learning candidates and score them on validation data only."""
    if max_epochs < 1 or batch_size < 1 or patience < 1 or not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Epochs, batch size, patience, and learning rate must all be positive.")
    if not isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("Weight decay must be finite and nonnegative.")

    names = tuple(MODEL_FACTORIES) if candidate_names is None else candidate_names
    if not names or len(names) != len(set(names)) or set(names).difference(MODEL_FACTORIES):
        raise ValueError("Choose one or more distinct registered deep-learning candidates.")
    _set_seed(config.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train, y_train, x_val, y_val = _load_splits()
    for split_name, signals, labels in (
        ("train", x_train, y_train),
        ("validation", x_val, y_val),
    ):
        if signals.ndim != 2 or signals.shape[1] != config.ECG_BEAT_LENGTH:
            raise ValueError(
                f"{split_name} signals must have shape (samples, {config.ECG_BEAT_LENGTH}); "
                f"got {signals.shape}."
            )
        if len(signals) != len(labels):
            raise ValueError(f"{split_name} signals and labels have different lengths.")
        if not np.isin(labels, np.arange(config.EXPECTED_NUM_CLASSES)).all():
            raise ValueError(f"{split_name} labels must be in the configured class range.")

    fit_indices, tuning_indices = train_test_split(
        np.arange(len(y_train)),
        test_size=0.1,
        random_state=config.RANDOM_SEED,
        stratify=y_train,
    )
    x_fit, y_fit = x_train[fit_indices], y_train[fit_indices]
    x_tuning, y_tuning = x_train[tuning_indices], y_train[tuning_indices]
    train_loader = DataLoader(
        BeatDataset(x_fit, y_fit, augment=True),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.RANDOM_SEED),
    )
    tuning_loader = DataLoader(
        BeatDataset(x_tuning, y_tuning),
        batch_size=batch_size,
        shuffle=False,
    )
    validation_loader = DataLoader(
        BeatDataset(x_val, y_val),
        batch_size=batch_size,
        shuffle=False,
    )

    class_counts = np.bincount(y_fit, minlength=config.EXPECTED_NUM_CLASSES)
    if np.any(class_counts == 0):
        raise ValueError("Every configured class must occur in the training split.")
    class_weights = np.sqrt(class_counts.sum() / (len(class_counts) * class_counts))
    class_weights /= class_weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))

    checkpoints = output_dir / "checkpoints" if output_dir is not None else config.CHECKPOINTS_DIR
    metrics_dir = output_dir / "metrics" if output_dir is not None else config.METRICS_DIR
    figures = output_dir / "figures" if output_dir is not None else config.FIGURES_DIR
    for directory in (checkpoints, metrics_dir, figures):
        directory.mkdir(parents=True, exist_ok=True)
    validation_path = config.DEEP_LEARNING_VALIDATION_METRICS_CSV
    per_class_path = config.DEEP_LEARNING_VALIDATION_PER_CLASS_CSV
    history_path = config.DEEP_LEARNING_HISTORY_CSV
    experiment_path = config.DEEP_LEARNING_EXPERIMENT_JSON
    if output_dir is not None:
        validation_path, per_class_path, history_path, experiment_path = (
            metrics_dir / path.name for path in (validation_path, per_class_path, history_path, experiment_path)
        )

    training_settings = {
        "max_epochs": max_epochs,
        "batch_size": batch_size,
        "early_stopping_patience": patience,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "optimizer": "AdamW",
        "class_weighting": "square-root inverse frequency",
        "augmentation": "random amplitude scaling and additive Gaussian noise",
        "early_stopping_metric": "internal training-partition tuning macro F1",
        "candidate_comparison_split": "held-out validation",
    }
    model_settings = {}

    history_rows = []
    validation_rows = []
    validation_per_class_rows = []
    for model_name in names:
        _set_seed(config.RANDOM_SEED)
        train_loader.generator.manual_seed(config.RANDOM_SEED)
        model_init = {"num_classes": config.EXPECTED_NUM_CLASSES}
        if model_name == "residual_cnn_1d":
            model_init.update(base_channels=cnn_channels, dropout=cnn_dropout)
        elif model_name == "ecg_transformer":
            model_init.update(
                patch_stride=4, d_model=transformer_width, num_layers=transformer_layers, dropout=transformer_dropout,
            )
        model_settings[model_name] = model_init
        model = MODEL_FACTORIES[model_name](**model_init).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2
        )
        best_macro_f1 = -1.0
        best_state = None
        best_epoch = 0
        stale_epochs = 0

        for epoch in range(1, max_epochs + 1):
            train_metrics, _, _ = _run_epoch(model, train_loader, criterion, device, optimizer)
            tuning_metrics, _, _ = _run_epoch(
                model, tuning_loader, criterion, device
            )
            scheduler.step(tuning_metrics["macro_f1"])
            row = {
                "model": model_name,
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "tuning_loss": tuning_metrics["loss"],
                "tuning_accuracy": tuning_metrics["accuracy"],
                "tuning_macro_f1": tuning_metrics["macro_f1"],
                "tuning_weighted_f1": tuning_metrics["weighted_f1"],
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            history_rows.append(row)
            print(
                f"{model_name} epoch {epoch:02d}: "
                f"tuning_macro_f1={tuning_metrics['macro_f1']:.4f}, "
                f"tuning_loss={tuning_metrics['loss']:.4f}"
            )

            if tuning_metrics["macro_f1"] > best_macro_f1:
                best_macro_f1 = tuning_metrics["macro_f1"]
                best_state = deepcopy(model.state_dict())
                best_epoch = epoch
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break

        if best_state is None:
            raise RuntimeError(f"Training did not produce a checkpoint for {model_name}.")
        model.load_state_dict(best_state)
        validation_metrics, validation_targets, validation_predictions = _run_epoch(
            model,
            validation_loader,
            criterion,
            device,
        )
        best_row = metric_summary(
            validation_targets,
            validation_predictions,
            model_name,
            "validation",
        )
        best_row["loss"] = validation_metrics["loss"]
        torch.save(
            {
                "model": model_name,
                "family": "deep_learning",
                "model_state_dict": best_state,
                "num_classes": config.EXPECTED_NUM_CLASSES,
                "input_length": config.ECG_BEAT_LENGTH,
                "model_init": model_init,
                "training_settings": training_settings,
                "validation_batch_size": batch_size,
                "best_tuning_macro_f1": best_macro_f1,
                "best_epoch": best_epoch,
                "random_seed": config.RANDOM_SEED,
            },
            checkpoints / f"{model_name}.pt",
        )
        best_row["family"] = "deep_learning"
        best_row["best_epoch"] = best_epoch
        validation_rows.append(best_row)
        per_class = per_class_metrics(
            validation_targets,
            validation_predictions,
            model_name,
            "validation",
        )
        per_class["family"] = "deep_learning"
        validation_per_class_rows.append(per_class)
        matrix = confusion_matrix_df(
            validation_targets,
            validation_predictions,
            labels=list(range(config.EXPECTED_NUM_CLASSES)),
        )
        matrix.to_csv(metrics_dir / f"{model_name}_validation_confusion_matrix.csv")
        figure = plot_confusion_matrix(
            matrix,
            title=f"{model_name}: validation confusion matrix",
            output_path=figures / f"{model_name}_validation_confusion_matrix.png",
        )
        plt.close(figure)

    validation_summary = pd.DataFrame(validation_rows).sort_values(
        ["macro_f1", "accuracy"], ascending=False
    ).reset_index(drop=True)

    history = pd.DataFrame(history_rows)
    validation_per_class = pd.concat(validation_per_class_rows, ignore_index=True)
    validation_summary.to_csv(validation_path, index=False)
    validation_per_class.to_csv(per_class_path, index=False)
    history.to_csv(history_path, index=False)
    experiment = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": config.RANDOM_SEED,
        "device": str(device),
        "input_length": config.ECG_BEAT_LENGTH,
        "num_classes": config.EXPECTED_NUM_CLASSES,
        "class_labels": config.MITBIH_CLASS_LABELS,
        "dataset_sizes": {"train": len(y_train), "validation": len(y_val)},
        "early_stopping_split": {
            "source": "training partition only",
            "fraction_of_training_partition": 0.1,
            "fit_samples": len(y_fit),
            "tuning_samples": len(y_tuning),
        },
        "training": training_settings,
        "model_init": model_settings,
        "candidate_models": list(names),
        "transformer_patch_stride": 4 if "ecg_transformer" in names else None,
    }
    experiment_path.write_text(json.dumps(experiment, indent=2), encoding="utf-8")

    history_figure = plot_training_history(
        history, figures / "deep_learning_training_history.png"
    )
    plt.close(history_figure)
    comparison_figure = plot_model_comparison(
        validation_summary.assign(split="validation"),
        split="validation",
        output_path=figures / "deep_learning_validation_comparison.png",
    )
    plt.close(comparison_figure)
    print("Deep-learning validation candidates")
    print(validation_summary.to_string(index=False))
    return {"summary": validation_summary, "history": history}
