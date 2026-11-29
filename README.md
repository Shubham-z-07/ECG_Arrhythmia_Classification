# MIT-BIH ECG Beat Classification
Reproducible comparison of engineered-feature machine learning and raw-waveform deep learning for five-class heartbeat classification.

This project classifies fixed-length ECG beats into five MIT-BIH categories: normal (N), supraventricular ectopic (S), ventricular ectopic (V), fusion (F), and unknown (Q). Classical machine-learning and deep-learning candidates compete under a shared validation-based selection protocol. Exactly one selected model is evaluated on the held-out test split.

The classical track uses engineered waveform and spectral features; the neural track learns directly from 187 waveform samples. Candidate fitting and selection use the training and validation partitions. Dataset validation checks source-file integrity; test performance is calculated only after one candidate is selected. The Kaggle files do not provide patient identifiers, so results are beat-level and cannot establish patient-independent generalization. This experimental code is not a medical device or clinical decision system.

## Project goal

The task is five-class ECG classification:

- identify one of the five dataset beat labels
- account for strong class imbalance in training and evaluation
- compare feature-based and waveform-based candidates on identical partitions
- select one model using validation data, then report its held-out test performance

## Dataset

Dataset: https://www.kaggle.com/datasets/shayanfazeli/heartbeat

This project uses the MIT-BIH heartbeat files:

- data/raw/mitbih_train.csv
- data/raw/mitbih_test.csv

The PTBDB files are excluded because they represent a different classification task and would dilute the MIT-BIH 5-class ECG problem.

The MIT-BIH files contain 188 columns per row: 187 ECG signal samples and one label column.

| Class | Label | Beat category | Source training beats |
|---:|---|---|---:|
| 0 | N | Normal | 72,471 |
| 1 | S | Supraventricular ectopic | 2,223 |
| 2 | V | Ventricular ectopic | 5,788 |
| 3 | F | Fusion | 641 |
| 4 | Q | Unknown | 6,431 |


### Data preview

Each CSV row represents one fixed-length heartbeat: 187 waveform samples followed by a class label. The waveform values are scaled to the range `[0, 1]`; the label is one of the five MIT-BIH classes. The table shows the first five samples from the first training example found for each label. It is only a short excerpt; each beat has 187 sample values.

| Label | Class | Sample 0 | Sample 1 | Sample 2 | Sample 3 | Sample 4 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | N — Normal | 0.97794 | 0.92647 | 0.68137 | 0.24510 | 0.15441 |
| 1 | S — Supraventricular | 1.00000 | 0.66667 | 0.10046 | 0.03653 | 0.07306 |
| 2 | V — Ventricular | 0.00000 | 0.00976 | 0.07439 | 0.16220 | 0.24024 |
| 3 | F — Fusion | 1.00000 | 0.89975 | 0.64160 | 0.31454 | 0.10150 |
| 4 | Q — Unknown | 0.71261 | 0.62903 | 0.52786 | 0.41496 | 0.28446 |

![Representative MIT-BIH waveforms for the five classes](reports/figures/mitbih_examples_per_class.png)

![Training waveforms and class imbalance](reports/figures/training_data_eda.png)

## Method

### Pipeline overview

1. Validate raw-file schemas and label ranges
2. Split the MIT-BIH training set into train and validation stratified folds
3. Apply signal preprocessing and filtering
4. Extract waveform and spectral features
5. Train classical models using engineered features
6. Train a residual 1D CNN and compact Transformer directly on raw waveforms
7. Rank all classical and deep-learning candidates together using validation macro F1
8. Evaluate only the overall selected checkpoint on the hold-out test set
9. Generate validation candidate charts and selected-model test diagnostics

### Signal-processing feature pipeline

The feature extraction stage combines signal morphology, temporal behavior, and frequency-domain information:
The task is five-class ECG classification:
- time-domain statistics: mean, std, min, max, range, quantiles, skew, kurtosis, energy, zero-crossing rate
- frequency-domain descriptors: FFT band power, spectral centroid, spectral rolloff, dominant frequency, spectral entropy
- waveform-shape descriptors: main peak position, peak height, prominence, width, autocorrelation patterns

These features are saved as:

- data/processed/features_train.npy
- data/processed/features_val.npy

### Classical ML models

The project evaluates and selects among:

- Logistic Regression
- Linear SVM
- Random Forest
- XGBoost

Each classical algorithm is tuned using training and validation data. Its best validation-scoring checkpoint becomes one candidate in the overall selection.

### Deep-learning models

The raw 187-sample beats are modeled with:

- a residual 1D CNN for local waveform morphology
- a compact Transformer encoder for longer-range relationships across the beat

Training uses train-only amplitude/noise augmentation, square-root class weighting, AdamW, learning-rate reduction, and early stopping on validation macro F1. Each architecture contributes one validation-scored checkpoint to the overall candidate pool.

### Model selection and final test

The final selection ranks every classical algorithm and deep architecture together by validation macro F1; validation accuracy breaks ties. The winner is loaded from its checkpoint, and only that model generates test predictions. The candidate ranking and the single selected-model test report are saved separately so validation comparisons cannot be confused with test results.

The primary label-based metrics are macro F1, balanced accuracy, per-class sensitivity, and per-class specificity. Accuracy and weighted F1 are included as secondary summaries. The selected model also receives one-vs-rest macro ROC-AUC and average precision. Log loss and multiclass Brier score are reported only when the model returns probabilities; SVM decision scores are not presented as calibrated probabilities.

Key audit artifacts include `models/metrics/model_candidate_validation_metrics.csv`, `models/metrics/selected_model.json`, `models/metrics/deep_learning_experiment.json`, `models/metrics/final_test_metrics.csv`, `models/metrics/final_test_per_class_metrics.csv`, `models/metrics/final_test_confidence_intervals.csv`, `models/metrics/final_test_confusion_matrix.csv`, `models/metrics/final_test_scores.csv`, and `models/metrics/final_test_curve_points.csv`. The selected-model record includes its validation rank, model parameters, random seed, relative checkpoint path, selection timestamp, and SHA-256 checksum. The validation ranking is copied to `reports/tables/final_model_comparison.csv`; this table contains validation scores, not test scores.

Figures include training/validation loss and macro-F1 histories, validation candidate comparisons, the selected model's normalized confusion matrix, per-class sensitivity/specificity, and one-vs-rest ROC and precision-recall curves. Deep-learning epoch history and per-class validation diagnostics are saved separately for each candidate family.

### Completed run

The full pipeline was run on the supplied MIT-BIH files with seed 42. Six candidates were compared on the fixed validation split:

| Validation rank | Candidate | Family | Macro F1 | Balanced accuracy |
|---:|---|---|---:|---:|
| 1 | Residual 1D CNN | Deep learning | 0.9301 | 0.9383 |
| 2 | ECG Transformer | Deep learning | 0.8760 | 0.9074 |
| 3 | Random Forest | Classical ML | 0.8751 | 0.8205 |
| 4 | XGBoost | Classical ML | 0.7975 | 0.9083 |
| 5 | Linear SVM | Classical ML | 0.6489 | 0.7304 |
| 6 | Logistic Regression | Classical ML | 0.5328 | 0.8111 |

The residual CNN was selected by validation macro F1. Its single held-out test evaluation produced accuracy 0.9872, balanced accuracy 0.9261, macro F1 0.9273 (95% stratified bootstrap CI 0.9171–0.9376), weighted F1 0.9871, macro one-vs-rest ROC-AUC 0.9931, and macro average precision 0.9579. Probability outputs had log loss 0.0563 and multiclass Brier score 0.0214.

| Class | Test support | Precision | Sensitivity | Specificity | F1 |
|---|---:|---:|---:|---:|---:|
| N — Normal | 18,118 | 0.9925 | 0.9946 | 0.9637 | 0.9935 |
| S — Supraventricular ectopic | 556 | 0.8788 | 0.8345 | 0.9970 | 0.8561 |
| V — Ventricular ectopic | 1,448 | 0.9742 | 0.9655 | 0.9982 | 0.9698 |
| F — Fusion | 162 | 0.8059 | 0.8457 | 0.9985 | 0.8253 |
| Q — Unknown | 1,608 | 0.9938 | 0.9900 | 0.9995 | 0.9919 |

The lower minority-class F1 for S and F should remain prominent in interpretation. These results describe beat-level performance on this holdout; the available files do not support patient-level generalization claims.


### Notebook guide

| Notebook | Contents |
|---|---|
| [01 Training Data EDA](notebooks/01_eda.ipynb) | Explores training waveforms and class imbalance without inspecting test labels. |
| [02 Signal and Features](notebooks/02_signal_and_features.ipynb) | Previews preprocessing and creates engineered features for the classical candidate track. |
| [03 Classical Models](notebooks/03_ml_model_training.ipynb) | Trains classical models and scores candidates on validation data only. |
| [04 Deep Learning Models](notebooks/04_deep_learning_models.ipynb) | Trains a residual 1D CNN and Transformer and scores them on validation data only. |
| [05 Model Selection and Test](notebooks/05_final_evaluation.ipynb) | Selects one model across both families by validation macro F1, then evaluates only that model on test data. |


## Project workflow

Create the virtual environment from the project root:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

Place the Kaggle CSV files in the raw directory:

- data/raw/mitbih_train.csv
- data/raw/mitbih_test.csv

 Run the complete project

`run_project.sh` is the one-command runner. It invokes this repository's `.venv/bin/python` explicitly and stops at the first failed stage. It does not install packages or download the dataset.

Before running, create the environment, install `requirements.txt`, and place `mitbih_train.csv` and `mitbih_test.csv` in `data/raw/`. Then run:

```bash
./run_project.sh
```

The runner performs these steps in order:

1. Validate raw-file schemas and label ranges. This checks file integrity; it does not produce model performance metrics.
2. Create the stratified training and validation split.
3. Filter the beats and build the feature matrices.
4. Train and compare Logistic Regression, Linear SVM, Random Forest, and XGBoost.
5. Train the deep-learning candidates using training and validation data only.
6. Rank all candidates together and evaluate one selected model on test data.
7. Run split and shuffled-label sanity checks after final evaluation; the duplicate-waveform check reads the holdout but does not affect model selection.
8. Write validation comparison tables and the single final test report.

## Project structure

```text
ecg-classification-signal-processing-ml/
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
├── models/
│   ├── checkpoints/
│   └── metrics/
├── notebooks/
├── reports/
│   ├── figures/
│   └── tables/
├── src/
│   ├── config.py
│   ├── data/
│   │   ├── load_data.py
│   │   ├── split_data.py
│   │   └── validate_data.py
│   ├── features/
│   │   ├── extract_features.py
│   │   └── signal_processing.py
│   ├── models/
│   │   ├── classical.py
│   │   ├── evaluate.py
│   │   ├── final_evaluation.py
│   │   ├── final_report.py
│   │   ├── sanity_checks.py
│   │   └── selection.py
│   ├── deep_learning/
│   │   ├── models.py
│   │   ├── reporting.py
│   │   ├── train.py
│   │   └── training.py
│   ├── evaluation/
│   │   └── sanity_checks.py
│   ├── reporting/
│   │   └── final_report.py
`run_project.sh` is the one-command runner. It invokes this repository's `.venv/bin/python` explicitly and stops at the first failed stage. It does not install packages or download the dataset.
│   │   └── run_training.py
│   └── visualization/
│       ├── eda_plots.py
│       └── result_plots.py
├── requirements.txt
├── README.md
└── LICENSE
```

