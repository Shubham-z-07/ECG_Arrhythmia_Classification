# MIT-BIH ECG Arrhythmia Classification

Benchmark five-class ECG beat classification using two input representations. The classical models receive 166 engineered ECG features. A residual 1D CNN and a compact Transformer learn directly from the same 187 waveform samples. Random Forest has two entries, one based on engineered features and one that also learns from matches to training-beat templates.

## Dataset

Place `mitbih_train.csv` and `mitbih_test.csv` in `data/raw/`. The files contain 187 scaled ECG samples at 125 Hz and a label in the last column. The source training file has 87,554 beats. The pipeline assigns 70,043 to training and 17,511 to stratified validation using seed 42. The supplied test file has 21,892 beats. [ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat), [Kachuee et al., ECG Heartbeat Classification](https://arxiv.org/abs/1805.00794).

| ID | Label | Category | Source training beats |
|---:|---|---|---:|
| 0 | N | Normal | 72,471 |
| 1 | S | Supraventricular ectopic | 2,223 |
| 2 | V | Ventricular ectopic | 5,788 |
| 3 | F | Fusion | 641 |
| 4 | Q | Unknown | 6,431 |

![Example training beats and class imbalance](reports/figures/training_data_eda.png)

## Signal processing

Each feature operation is deterministic and works on one beat at a time. Signal extraction fits no statistics across beats. The signal windows are measured from the dataset's beat start, so the window features describe morphology proxies. The dataset labels complete beats. Measuring R–R intervals would require the adjacent beats.

| Feature block | Method | Information captured |
|---|---|---|
| Baseline (29) | Order-3 forward–backward Butterworth band-pass at 0.5–45 Hz, followed by waveform moments, FFT summaries, and peak descriptors | Overall beat shape, dominant frequencies, peak width and prominence |
| Morphology (82) | Infer observed length from the last nonzero sample, mirror the observed segment, and smooth it with a Gaussian of 0.8 samples. Measure amplitudes and slopes in nine overlapping windows and retain 32 sampled shape coordinates | Early depolarization morphology and slower changes later in the beat |
| Fourier decomposition (39) | Split the reflected waveform into six zero-phase Fourier bands and summarize energy, envelope, and frequency over observed samples | Timing of frequency-localized energy and differences in the early and mid-beat waveform |
| Undecimated spline detail (16) | Apply a four-scale à trous B-spline smoothing cascade with dilation 1, 2, 4, and 8 | Local detail at progressively coarser scales without downsampling |

### Fourier decomposition

The implementation uses a **fixed-band, zero-phase variant** of the Fourier filter-bank approach described by Singh et al. Let $X[k]$ be the DFT of the reflected ECG segment. For each band $b$, keep only its frequency bins and invert the transform.

$$
c_b[n] = \operatorname{IDFT}\!\left(X[k] \, \mathbf{1}_{\{k\in B_b\}}\right)[n],
\qquad x[n] = \sum_b c_b[n].
$$

The cutoffs are 0.5, 5, 12, 22, and 40 Hz, with DC and Nyquist (62.5 Hz) assigned to the first and last bands. The masks partition the DFT bins, which gives reconstruction to numerical precision and orthogonal components on the full extension. Reflection reduces the step at the beat's padding boundary. Descriptors use the original observed interval, where the cropped components need not be orthogonal. The method uses fixed edges for consistent feature columns across beats. [Singh et al., The Fourier Decomposition Method](https://pmc.ncbi.nlm.nih.gov/articles/PMC5378250/).

Each band supplies an energy share, energy in the first 144 ms and the following interval through 480 ms, and an energy centroid. Bands above 0.5 Hz also supply the Hilbert envelope's peak magnitude and timing and an amplitude-weighted mean instantaneous frequency from adjacent analytic phase differences. The spline cascade uses $[1,4,6,4,1]/16$ as its low-pass kernel. Differences between adjacent smooths produce the details, and their sum plus the final residual reconstructs the input.

![Fourier and undecimated spline decomposition of a training beat](reports/figures/ecg_signal_decomposition.png)

### Morphology-augmented Random Forest

The feature-only Random Forest takes the same 166 columns as the other classical models. The morphology-augmented forest adds 25 template descriptors. It indexes early samples, window means, and observed duration, with duration multiplied by 2.5 to preserve its contribution to Euclidean distance. Approximate search retrieves nearby beats separately for each class. The forest sees each class’s nearest distance, mean distance to five nearby templates, and relative distance to the best match. It also sees the nearest and mean-of-three distances after comparing the retrieved templates over all 32 waveform coordinates. The extra comparison restores later-beat morphology at low search cost.

Each training row is excluded from its own results in both comparisons. Cross-validation builds indices within each fold. The validation and test classifiers query indices built from the training partition. For the augmented forest, a coordinate search tunes one score multiplier per minority class on out-of-fold training probabilities to improve macro F1. The largest class anchors the scale at 1. The selected model multiplies and renormalizes its tree probabilities before choosing a label. The adjusted scores and the original fold-mean scores are recorded in the training audit.

The [feature ablation](reports/tables/random_forest_feature_ablation.csv) holds the feature-only forest settings fixed and measures the legacy baseline, the full representation, and the effect of removing Fourier bands or spline details. It keeps the template-augmented learner out of the ablation so the signal blocks can be evaluated under one estimator.

## Benchmark protocol

1. Validate the input schema and label range. Create one stratified training/validation split. Keep the supplied test file separate.
2. Tune Logistic Regression, Linear SVM, XGBoost, and both Random Forest variants with three stratified cross-validation folds inside training. Scaling, class weights, and template indices are fitted within each fold. Refit each candidate's best configuration on the full training partition. The feature-only forest searches with 32 trees per fold and refits with 96. The morphology-augmented forest compares Gini splits with a 70% bootstrap sample against entropy splits with an 85% sample using 64 trees per fold, then refits the selected configuration with 256 trees.
3. Train the residual CNN and Transformer using AdamW, class-weighted loss, and waveform augmentation. The Transformer embeds overlapping seven-sample waveform patches at stride four, retaining 47 tokens per beat. It uses dropout in the residual and feed-forward paths and can use fused attention. Train on 90% of the training partition and use the remaining 10% for early stopping and learning-rate scheduling. Score the checkpoint from each architecture on the common validation split.
4. Rank all seven candidates by validation macro F1, with accuracy and then model name as tie-breakers. Evaluate the selected checkpoint on the supplied held-out test split.
5. Publish the leaderboard with per-class F1 and stratified beat-level bootstrap intervals. For each Random Forest comparison, resample both candidates' predictions on the same validation beats to estimate a paired macro-F1 difference. Publish held-out accuracy, macro F1, balanced accuracy, per-class sensitivity and specificity, ROC-AUC, average precision, and probability loss metrics for a probabilistic winner.

Macro F1 gives each of the five labels equal weight. Classwise scores help expose models that classify the majority label well while missing supraventricular or fusion beats. The shuffled-label check and exact waveform overlap audit run after evaluation. This is a beat-level benchmark because the supplied data lacks patient identifiers. The same person may contribute beats to multiple splits, a limitation particularly relevant to template matching. The reported intervals quantify performance variation across beats in these splits.

## Results and artifacts

The benchmark uses the shared validation set of 17,511 beats. Macro F1 determines the rank.

| Rank | Candidate | Validation macro F1 | Balanced accuracy | Accuracy |
|---:|---|---:|---:|---:|
| 1 | Residual 1D CNN | 0.9321 | 0.9263 | 0.9881 |
| 2 | XGBoost | 0.9284 | 0.9078 | 0.9866 |
| 3 | Morphology-augmented Random Forest | 0.9237 | 0.9002 | 0.9848 |
| 4 | Feature-only Random Forest | 0.8954 | 0.8425 | 0.9805 |
| 5 | ECG Transformer | 0.8703 | 0.8957 | 0.9707 |
| 6 | Logistic Regression | 0.8694 | 0.8299 | 0.9714 |
| 7 | Linear SVM | 0.8548 | 0.8106 | 0.9717 |

**Held-out test.** Residual 1D CNN reached macro F1 **0.9266** (95% interval 0.9153–0.9369), balanced accuracy **0.9174**, and accuracy **0.9867** on 21,892 beats.

**Random Forest.** The paired validation difference versus the residual CNN was **−0.0084** macro F1 (95% interval −0.0194 to +0.0016). The feature-only forest scored 0.8693 with the legacy features and 0.8954 with all engineered features. Removing the Fourier block raised the score to 0.8972. Removing the spline block lowered it to 0.8940.

The CNN validation metrics were reproduced from its saved checkpoint. The published CNN epoch history contains tuning macro F1 and tuning loss from the retained console log, rounded to four decimals. The Transformer has a structured epoch history.

![Validation scores and confidence intervals](reports/figures/model_candidate_validation_comparison.png)

| Artifact | Contents |
|---|---|
| [Candidate leaderboard](reports/tables/final_model_comparison.csv) | Shared-validation ranking across model families |
| [Paired Random Forest comparisons](reports/tables/random_forest_paired_validation.csv) | Macro-F1 differences on the same validation beats |
| [Validation per-class metrics](reports/tables/candidate_validation_per_class_metrics.csv) | Per-class results for all seven candidates |
| [Feature ablation](reports/tables/random_forest_feature_ablation.csv) | Changes in feature-only forest macro F1 when feature blocks are removed |
| [Selected checkpoint](reports/tables/final_model_selection.json) | Selection rule, checkpoint location, and SHA-256 checksum |
| [Held-out metrics](reports/tables/final_selected_model_test_metrics.csv) | Test metrics for the checkpoint chosen on validation |
| [Held-out per-class metrics](reports/tables/final_selected_model_per_class_metrics.csv) | Test precision, sensitivity, specificity, F1, and support |
| [Held-out confidence intervals](reports/tables/final_selected_model_confidence_intervals.csv) | Stratified beat-level bootstrap intervals |

## Run the project

Use Python 3.12 or newer. Create the virtual environment from the repository root, install dependencies, and place the MIT-BIH CSVs in `data/raw/`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run_project.sh
```

The runner validates the source data, creates splits and signal features, fits and compares the models, runs the ablation and held-out evaluation, and writes reports. Training time depends on the CPU and on GPU availability for PyTorch. Set `ECG_CLASSICAL_JOBS` to control classical-model worker counts. The default is three. Generated arrays and checkpoints stay local. The tracked tables and figures can be read without downloading the dataset.

```bash
.venv/bin/python -m unittest discover -s tests -v
```

| Notebook | Contents |
|---|---|
| [01 Training EDA](notebooks/01_eda.ipynb) | Training waveforms and class imbalance |
| [02 Signal and Features](notebooks/02_signal_and_features.ipynb) | Butterworth filtering, Fourier decomposition, spline detail, and feature extraction |
| [03 Classical Models](notebooks/03_ml_model_training.ipynb) | Cross-validation, model fitting, and Random Forest ablation |
| [04 Deep Learning](notebooks/04_deep_learning_models.ipynb) | Raw-waveform CNN and Transformer training |
| [05 Final Evaluation](notebooks/05_final_evaluation.ipynb) | Model leaderboard and selected checkpoint diagnostics |
