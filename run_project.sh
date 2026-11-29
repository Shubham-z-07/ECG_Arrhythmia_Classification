#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

PYTHON="$PROJECT_ROOT/.venv/bin/python"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export OPENBLAS_NUM_THREADS="${ECG_BLAS_THREADS:-1}"

if [[ ! -x "$PYTHON" ]]; then
    echo "Error: Python interpreter not found at $PYTHON" >&2
    echo "Create it with: python3 -m venv .venv" >&2
    exit 1
fi

case "${1:-csv}" in
    csv)
        export ECG_BENCHMARK=csv
        "$PYTHON" -m src.data.validate_data
        "$PYTHON" -m src.data.split_data
        ;;
    records)
        export ECG_BENCHMARK=records
        "$PYTHON" -m src.data.prepare_records "${@:2}"
        ;;
    *)
        echo "Usage: ./run_project.sh [csv | records [WFDB_RECORDS_DIRECTORY]]" >&2
        exit 2
        ;;
esac

"$PYTHON" -m src.signal_processing.feature_pipeline

"$PYTHON" -m src.ml_models.train_models

"$PYTHON" -m src.models.ablation

"$PYTHON" -m src.deep_learning.train

"$PYTHON" -m src.models.final_evaluation

"$PYTHON" -m src.models.sanity_checks

"$PYTHON" -m src.ml_models.final_report

"$PYTHON" -m src.models.test_comparison

"$PYTHON" -m src.visualization.signal_report
