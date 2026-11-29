from pathlib import Path

import numpy as np
import pandas as pd

from src import config


def read_heartbeat_csv(path: Path) -> pd.DataFrame:
    """Read a Kaggle heartbeat CSV with no header row."""
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    frame = pd.read_csv(path, header=None, dtype=np.float32)
    expected_columns = config.ECG_BEAT_LENGTH + 1
    if frame.empty or frame.shape[1] != expected_columns:
        raise ValueError(f"{path.name} must contain beats with {expected_columns} columns.")
    if not np.isfinite(frame.to_numpy(copy=False)).all():
        raise ValueError(f"{path.name} contains missing or non-finite values.")
    labels = frame.iloc[:, config.LABEL_COLUMN_INDEX].to_numpy(copy=False)
    if not np.isin(labels, np.arange(config.EXPECTED_NUM_CLASSES)).all():
        raise ValueError(f"{path.name} contains labels outside the five MIT-BIH classes.")
    return frame


def split_features_labels(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Split waveform columns from the final label column."""
    x = df.iloc[:, : config.LABEL_COLUMN_INDEX].to_numpy(dtype=np.float32)
    y = df.iloc[:, config.LABEL_COLUMN_INDEX].to_numpy(dtype=np.int64)
    return x, y


def load_mitbih() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_train, y_train = split_features_labels(read_heartbeat_csv(config.MITBIH_TRAIN_CSV))
    x_test, y_test = split_features_labels(read_heartbeat_csv(config.MITBIH_TEST_CSV))
    return x_train, y_train, x_test, y_test
