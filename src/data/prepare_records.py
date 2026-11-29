"""Extract fixed windows and RR context from the original MIT-BIH WFDB records."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly
import wfdb

from src import config
from src.data.split_data import class_distribution, describe_waveforms
from src.features.decomposition import ECG_FS
from src.features.record_context import BEAT_CENTER, HISTORY, record_context


BEAT_CLASSES = {
    symbol: label for label, symbols in enumerate(("NLRej", "AaJS", "VE", "F", "/fQ"))
    for symbol in symbols
}


def patient_id(record: str) -> str:
    return "201-202" if record in {"201", "202"} else record


def load_allocation(path: Path, records: list[str]) -> dict[str, str]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    patients = [patient for group in manifest.values() for patient in group]
    if (
        set(manifest) != {"train", "validation", "test"} or any(not group for group in manifest.values())
        or len(set(patients)) != len(patients) or set(patients) != {patient_id(record) for record in records}
    ):
        raise ValueError("The split manifest must assign every patient to exactly one partition.")
    return {patient: split for split, group in manifest.items() for patient in group}


def extract_record(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, int]:
    header = wfdb.rdheader(str(path))
    leads = [name.upper() for name in header.sig_name]
    channel = next((leads.index(name) for name in ("MLII", "II") if name in leads), 0)
    data = wfdb.rdrecord(str(path), channels=[channel], return_res=32)
    annotations = wfdb.rdann(str(path), "atr")
    labels = np.array([BEAT_CLASSES.get(symbol, -1) for symbol in annotations.symbol])
    beats = labels >= 0
    samples, labels = annotations.sample[beats], labels[beats]
    if len(samples) <= HISTORY + 2 or not np.isfinite(data.p_signal).all():
        raise ValueError(f"{path.name} has too few usable beats or non-finite ECG samples.")
    distinct = np.r_[True, np.diff(samples) > 0]
    samples, labels = samples[distinct], labels[distinct]
    times = samples / header.fs
    ratio = Fraction(str(ECG_FS)) / Fraction(str(header.fs))
    signal = resample_poly(data.p_signal[:, 0], ratio.numerator, ratio.denominator)
    centers = np.rint(times * ECG_FS).astype(np.int64)
    offsets = np.arange(config.ECG_BEAT_LENGTH) - BEAT_CENTER
    indices = centers[:, None] + offsets
    # Edge windows are clipped for the preceding reference history and excluded from scoring.
    eligible = (indices[:, 0] >= 0) & (indices[:, -1] < len(signal))
    eligible[:HISTORY + 1] = False
    eligible[-1] = False
    rows = np.flatnonzero(eligible)
    windows = signal[np.clip(indices, 0, len(signal) - 1)]
    context = record_context(windows, times, rows)
    observed = windows[rows]
    scaled = (observed - observed.min(axis=1, keepdims=True)) / np.maximum(
        np.ptp(observed, axis=1, keepdims=True), 1e-6
    )
    return scaled.astype(np.float32), labels[rows], context, header.sig_name[channel], len(labels) - len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "records_dir", type=Path, nargs="?",
        default=config.EXTERNAL_DATA_DIR / "mitdb" / "mit-bih-arrhythmia-database-1.0.0",
    )
    args = parser.parse_args()
    if not config.RECORD_BENCHMARK:
        parser.error("Set ECG_BENCHMARK=records to keep these files separate from the CSV benchmark.")
    records = (args.records_dir / "RECORDS").read_text(encoding="utf-8").split()
    allocation = load_allocation(config.PATIENT_SPLIT_MANIFEST, records)
    partitions = {split: [] for split in ("train", "validation", "test")}
    record_rows = []
    for record in records:
        patient = patient_id(record)
        split = allocation[patient]
        waveforms, labels, context, lead, discarded = extract_record(args.records_dir / record)
        partitions[split].append((waveforms, labels, context, np.repeat(patient, len(labels))))
        support = class_distribution(labels)
        record_rows.append({
            "record": record, "patient": patient, "split": split, "lead": lead,
            "included_beats": len(labels), "excluded_context_or_edges": discarded,
            **{key: support.get(i, 0) for i, key in enumerate(config.MITBIH_CLASS_LABELS)},
        })

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    paths = (
        (config.X_TRAIN_RAW_NPY, config.Y_TRAIN_NPY),
        (config.X_VAL_RAW_NPY, config.Y_VAL_NPY),
        (config.X_TEST_RAW_NPY, config.Y_TEST_NPY),
    )
    offset = 0
    summaries = []
    counts = []
    for (split, parts), (signal_path, label_path) in zip(partitions.items(), paths):
        x, y, context, patients = [np.concatenate(items) for items in zip(*parts)]
        if len(np.unique(y)) != config.EXPECTED_NUM_CLASSES or not np.isfinite(context).all():
            raise ValueError(f"The {split} split must cover all classes with finite context features.")
        for path, values in zip(
            (signal_path, label_path, config.RECORD_CONTEXT[split], config.PATIENT_GROUPS[split]),
            (x, y, context, patients),
        ):
            np.save(path, values)
        stop = offset + len(y)
        if split == "train":
            np.save(config.TRAIN_INDICES_NPY, np.arange(offset, stop))
        elif split == "validation":
            np.save(config.VAL_INDICES_NPY, np.arange(offset, stop))
        offset = stop
        summaries.append({**describe_waveforms(split, x), "patients": len(np.unique(patients))})
        counts.append({"split": split, **class_distribution(y)})

    pd.DataFrame(record_rows).to_csv(config.TABLES_DIR / "record_split_manifest.csv", index=False)
    pd.DataFrame(summaries).to_csv(config.TABLES_DIR / "processed_split_summary.csv", index=False)
    pd.DataFrame(counts).to_csv(config.TABLES_DIR / "processed_split_class_counts.csv", index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
