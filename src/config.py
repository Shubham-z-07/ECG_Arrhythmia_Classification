import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RECORD_BENCHMARK = os.environ.get("ECG_BENCHMARK") == "records"

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
if RECORD_BENCHMARK:
    PROCESSED_DATA_DIR /= "records"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
METRICS_DIR = MODELS_DIR / "metrics"
if RECORD_BENCHMARK:
    CHECKPOINTS_DIR /= "records"
    METRICS_DIR /= "records"

REPORTS_DIR = PROJECT_ROOT / "reports"
if RECORD_BENCHMARK:
    REPORTS_DIR /= "records"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

MITBIH_TRAIN_CSV = RAW_DATA_DIR / "mitbih_train.csv"
MITBIH_TEST_CSV = RAW_DATA_DIR / "mitbih_test.csv"

RANDOM_SEED = 42
VALIDATION_SIZE = 0.20
LABEL_COLUMN_INDEX = -1
EXPECTED_NUM_CLASSES = 5
ECG_BEAT_LENGTH = 187
MITBIH_CLASS_LABELS = ["N", "S", "V", "F", "Q"]
MITBIH_CLASS_NAMES = [
	"Normal beat",
	"Supraventricular ectopic beat",
	"Ventricular ectopic beat",
	"Fusion beat",
	"Unknown beat",
]

X_TRAIN_RAW_NPY = PROCESSED_DATA_DIR / "x_train_raw.npy"
Y_TRAIN_NPY = PROCESSED_DATA_DIR / "y_train.npy"
X_VAL_RAW_NPY = PROCESSED_DATA_DIR / "x_val_raw.npy"
Y_VAL_NPY = PROCESSED_DATA_DIR / "y_val.npy"
X_TEST_RAW_NPY = PROCESSED_DATA_DIR / "x_test_raw.npy"
Y_TEST_NPY = PROCESSED_DATA_DIR / "y_test.npy"

X_TRAIN_ZSCORE_NPY = PROCESSED_DATA_DIR / "x_train_zscore.npy"
X_VAL_ZSCORE_NPY = PROCESSED_DATA_DIR / "x_val_zscore.npy"
X_TEST_ZSCORE_NPY = PROCESSED_DATA_DIR / "x_test_zscore.npy"

TRAIN_INDICES_NPY = PROCESSED_DATA_DIR / "train_indices.npy"
VAL_INDICES_NPY = PROCESSED_DATA_DIR / "val_indices.npy"

FEATURES_TRAIN_NPY = PROCESSED_DATA_DIR / "features_train.npy"
FEATURES_VAL_NPY = PROCESSED_DATA_DIR / "features_val.npy"
FEATURE_NAMES_TXT = PROCESSED_DATA_DIR / "feature_names.txt"

PATIENT_GROUPS = {
    split: PROCESSED_DATA_DIR / f"patients_{split}.npy" for split in ("train", "validation", "test")
}
RECORD_CONTEXT = {
    split: PROCESSED_DATA_DIR / f"context_{split}.npy" for split in ("train", "validation", "test")
}
PATIENT_SPLIT_MANIFEST = PROJECT_ROOT / "protocols" / "mitdb_patient_splits.json"

CLASSICAL_MODEL_SUMMARY_CSV = METRICS_DIR / "classical_model_summary.csv"
CLASSICAL_PER_CLASS_CSV = METRICS_DIR / "classical_per_class_metrics.csv"
CLASSICAL_TUNING_CSV = METRICS_DIR / "classical_cross_validation_tuning.csv"

DEEP_LEARNING_VALIDATION_METRICS_CSV = METRICS_DIR / "deep_learning_validation_metrics.csv"
DEEP_LEARNING_VALIDATION_PER_CLASS_CSV = METRICS_DIR / "deep_learning_validation_per_class_metrics.csv"
DEEP_LEARNING_HISTORY_CSV = METRICS_DIR / "deep_learning_training_history.csv"
DEEP_LEARNING_EXPERIMENT_JSON = METRICS_DIR / "deep_learning_experiment.json"
MODEL_CANDIDATE_VALIDATION_CSV = METRICS_DIR / "model_candidate_validation_metrics.csv"
SELECTED_MODEL_JSON = METRICS_DIR / "selected_model.json"
VALIDATION_PATIENT_INTERVALS_CSV = METRICS_DIR / "validation_patient_intervals.csv"
FINAL_TEST_METRICS_CSV = METRICS_DIR / "final_test_metrics.csv"
FINAL_TEST_PER_CLASS_CSV = METRICS_DIR / "final_test_per_class_metrics.csv"
FINAL_TEST_CONFUSION_CSV = METRICS_DIR / "final_test_confusion_matrix.csv"
FINAL_TEST_CONFIDENCE_INTERVALS_CSV = METRICS_DIR / "final_test_confidence_intervals.csv"
FINAL_TEST_SCORE_MATRIX_CSV = METRICS_DIR / "final_test_scores.csv"
FINAL_TEST_CURVE_POINTS_CSV = METRICS_DIR / "final_test_curve_points.csv"

SANITY_SPLIT_CHECKS_CSV = METRICS_DIR / "sanity_split_checks.csv"
SANITY_SHUFFLED_LABELS_CSV = METRICS_DIR / "sanity_shuffled_labels.csv"
