"""Choose class-covered development splits using whole patients as the units."""

from math import ceil

import numpy as np

from src import config


def _patient_counts(labels: np.ndarray, patients: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if labels.shape != patients.shape:
        raise ValueError("Each waveform label must have a patient identifier.")
    _, group_index = np.unique(patients, return_inverse=True)
    classes, label_index = np.unique(labels, return_inverse=True)
    counts = np.zeros((group_index.max() + 1, len(classes)), dtype=int)
    np.add.at(counts, (group_index, label_index), 1)
    return group_index, counts


def grouped_cv_folds(
    labels: np.ndarray, patients: np.ndarray, n_splits: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Select at least three folds with every class represented in each fold."""
    groups, counts = _patient_counts(labels, patients)
    if n_splits < 3 or (counts > 0).sum(axis=0).min() < n_splits:
        raise ValueError("Every class needs patients in at least three development folds.")
    rng = np.random.default_rng(config.RANDOM_SEED)
    total = counts.sum(axis=0)
    best = None
    best_loss = np.inf
    for _ in range(2048):
        partitions = np.array_split(rng.permutation(len(counts)), n_splits)
        valid_counts = np.stack([counts[fold].sum(axis=0) for fold in partitions])
        if (valid_counts == 0).any():
            continue
        loss = np.square(valid_counts / total - 1 / n_splits).sum()
        if loss < best_loss:
            best, best_loss = partitions, loss
    if best is None:
        raise ValueError("Could not create patient folds with enough support for every class.")
    splits = []
    for fold in best:
        held_out = np.isin(groups, fold)
        splits.append((np.flatnonzero(~held_out), np.flatnonzero(held_out)))
    return splits


def grouped_tuning_split(
    labels: np.ndarray, patients: np.ndarray, fraction: float = 0.2
) -> tuple[np.ndarray, np.ndarray]:
    """Choose an internal patient split without scoring any model."""
    groups, counts = _patient_counts(labels, patients)
    rng = np.random.default_rng(config.RANDOM_SEED)
    total = counts.sum(axis=0)
    n_tuning = ceil(fraction * len(counts))
    choices = rng.random((2048, len(counts))).argsort(axis=1)[:, :n_tuning]
    tuning_counts = counts[choices].sum(axis=1)
    eligible = ((tuning_counts >= 5) & (total - tuning_counts >= 5)).all(axis=1)
    if not eligible.any():
        raise ValueError("Could not create a patient-disjoint neural tuning split with class coverage.")
    loss = np.square(tuning_counts / total - fraction).sum(axis=1)
    tuning = np.isin(groups, choices[np.argmin(np.where(eligible, loss, np.inf))])
    return np.flatnonzero(~tuning), np.flatnonzero(tuning)
