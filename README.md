# ECG Arrhythmia Classification Using Signal Processing

I wanted to see how far engineered signal features could go against neural networks on the same ECG beats. This project follows that comparison from the beat CSVs through filtering, feature extraction, model training, and error analysis.

Every beat is classified as **N** (normal group), **S** (supraventricular ectopic), **V** (ventricular ectopic), **F** (fusion), or **Q** (paced, mixed paced, or unclassifiable group). The classical models share 166 features. Random Forest adds training-template distances. A residual CNN and a Transformer learn from the 187 waveform samples.

[Results](#results) · [Dataset](#dataset) · [Signal processing](#signal-processing) · [Random Forest](#random-forest) · [Evaluation](#evaluation) · [Run locally](#run-locally)

## Results

The residual 1D CNN led validation with **0.9321 macro F1**. On 21,892 test beats, it achieved **0.9266 macro F1**, **91.74% balanced accuracy**, and **98.67% accuracy**. The 95% test interval for macro F1 is **0.9153–0.9369**.

| Validation rank | Model | Validation macro F1 | Test macro F1 | Test balanced accuracy | Test macro AP |
|---:|---|---:|---:|---:|---:|
| 1 | **Residual 1D CNN** | **0.9321** | **0.9266** | **0.9174** | 0.9510 |
| 2 | XGBoost | 0.9284 | 0.9242 | 0.9024 | **0.9515** |
| 3 | Random Forest | 0.9264 | 0.9143 | 0.8930 | 0.9456 |
| 4 | ECG Transformer | 0.8703 | 0.8603 | 0.8807 | 0.9091 |
| 5 | Logistic Regression | 0.8694 | 0.8555 | 0.8106 | 0.8767 |
| 6 | Linear SVM | 0.8548 | 0.8459 | 0.7986 | 0.8781 |

The order comes from shared validation. The test columns compare the six frozen checkpoints after selection. In the paired test comparison, CNN minus XGBoost was **+0.0023 macro F1** with a 95% interval of **−0.0059 to +0.0108**. [Validation leaderboard](reports/tables/final_model_comparison.csv) · [Test metrics](reports/tables/candidate_test_metrics.csv) · [Paired test differences](reports/tables/candidate_test_paired_differences.csv)

![Test macro F1 and balanced accuracy for six models, with confidence intervals](reports/figures/candidate_test_comparison.png)

## Dataset

The beat CSVs come from Shayan Fazeli’s ECG Heartbeat Categorization dataset, derived from the MIT-BIH Arrhythmia Database. Its preprocessing extracts beat segments from recordings resampled to **125 Hz**, scales amplitudes, and pads each row to **187 samples**. The repository implements the split, signal features, model training, and evaluation from those CSVs. Evaluation uses beat-level partitions because the CSV export contains beat labels without patient identifiers. [Dataset download](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) · [Dataset methodology](https://arxiv.org/abs/1805.00794) · [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)

The supplied training CSV has 87,554 beats. An 80/20 stratified split with seed `42` creates the training and validation partitions. The supplied test CSV serves as the test set.

| Beat class | Training | Validation | Test |
|---|---:|---:|---:|
| N · Normal group | 57,977 | 14,494 | 18,118 |
| S · Supraventricular ectopic | 1,778 | 445 | 556 |
| V · Ventricular ectopic | 4,630 | 1,158 | 1,448 |
| F · Fusion | 513 | 128 | 162 |
| Q · Unknown group | 5,145 | 1,286 | 1,608 |
| **Total** | **70,043** | **17,511** | **21,892** |

Normal-group beats account for roughly **82.8%** of each split. Fusion beats account for roughly **0.7%**. That difference makes macro F1 and class-level recall central to the analysis. [Class counts and proportions](reports/tables/ecg_split_class_summary.csv)

![Class counts by split and training segment length by beat class](reports/figures/ecg_data_profile.png)

![Representative waveform for each MIT-BIH class](reports/figures/mitbih_examples_per_class.png)

## Signal processing

At 125 Hz, adjacent samples are 8 ms apart and the Nyquist frequency is 62.5 Hz. Each feature is computed within a beat. The baseline branch uses a filtered copy of the full CSV row. The other branches infer the observed segment from its last nonzero sample, extend it by reflection, and measure descriptors over the observed positions. Reflection gives the transforms a continuation at the segment edge and reduces the abrupt step into the CSV padding.

| Feature block | Columns | What it captures |
|---|---:|---|
| Butterworth baseline | 29 | Distribution and derivative statistics, spectral power, peaks, and short-lag autocorrelation |
| Waveform morphology | 82 | Duration, local extrema, slope, variation, and sampled shape |
| Fourier bands and Hilbert descriptors | 39 | Where energy sits in frequency and when it occurs within the beat |
| Undecimated spline details | 16 | Sharp and broad structure at four smoothing scales |
| **Total** | **166** | One feature row per beat |

### 1. Zero-phase Butterworth filtering

The baseline uses a third-order Butterworth design with a **0.5–45 Hz** passband, implemented as second-order sections. The low cutoff attenuates baseline drift and the high cutoff attenuates high-frequency content. Applying the sections forward and backward cancels the phase shift and squares the magnitude response, $|H_{\mathrm{fb}}(f)|=|H(f)|^2$. This avoids a filter-induced time delay in offline beat analysis. [SciPy Butterworth design](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html) · [Forward–backward filtering](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html)

The filtered signal supplies moments, quantiles, difference magnitudes, and a prominent-peak measurement. A one-sided FFT tracks power in four broad bands along with spectral centroid, dominant frequency, 85% rolloff, and entropy. The centroid describes where power is concentrated on average. Rolloff describes how far up the spectrum the cumulative power reaches.

![An ECG beat before and after filtering and the corresponding Butterworth response](reports/figures/ecg_filter_design.png)

### 2. Fixed-band Fourier decomposition

The Fourier branch implements the zero-phase filter-bank idea from Fourier decomposition with fixed band edges so every beat produces the same columns. Let $X[k]$ be the DFT of the mirrored waveform $x_{\mathrm{ext}}$. For band $B_b$, a frequency mask keeps the corresponding bins and an inverse transform reconstructs the band in the time domain. [Singh et al., The Fourier Decomposition Method](https://pmc.ncbi.nlm.nih.gov/articles/PMC5378250/)

$$
c_b[n] = \operatorname{IDFT}\!\left(X[k]\,\mathbf{1}_{\{k\in B_b\}}\right)[n],
\qquad
x_{\mathrm{ext}}[n] = \sum_b c_b[n].
$$

The six bands are **0–0.5**, **0.5–5**, **5–12**, **12–22**, **22–40**, and **40–62.5 Hz**. Their masks partition the DFT bins, so the components sum back to the extended signal up to numerical precision. The components are orthogonal on the full extension. Energy descriptors use the observed crop and normalize each component against the sum of the cropped component energies.

For each band, the features measure the energy share, the fraction of energy in the first **144 ms**, the fraction from **144 to 480 ms**, and the energy centroid. Two beats can have similar global spectra with energy concentrated at different times. The band waveforms make that distinction measurable.

### 3. Hilbert envelope and local frequency

For each band above 0.5 Hz, the analytic signal pairs the band waveform with its Hilbert transform. Its magnitude supplies the envelope, including its peak and the time of that peak. Its adjacent phase change gives a local frequency estimate. Weighting these estimates by the product of adjacent envelope amplitudes reduces the influence of nearly silent samples. [SciPy analytic signal](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.hilbert.html)

$$
z_b[n] = c_b[n] + i\,\mathcal{H}\{c_b\}[n],
\qquad
f_b[n] = \frac{f_s}{2\pi}\arg\!\left(z_b[n+1]\overline{z_b[n]}\right).
$$

### 4. Undecimated spline detail

The spline branch smooths with the B-spline kernel $[1,4,6,4,1]/16$. Inserting gaps between the taps gives dilations of **1, 2, 4, and 8**. Each scale stores the difference between successive smooths, $d_j=s_{j-1}-s_j$. The four details plus the last smooth reconstruct the extended beat. Each scale keeps the original time grid, so its early energy and energy centroid share the Fourier branch’s time coordinates. The other two descriptors are RMS and maximum absolute detail.

![Fourier-band and spline reconstruction for a ventricular ectopic beat](reports/figures/ecg_signal_decomposition.png)

### 5. Local waveform morphology

A Gaussian smoother with $\sigma=0.8$ samples gives a stable waveform for local slopes and extrema. Nine overlapping windows capture the early steep deflections and progressively broader changes later in the beat. Each window contributes a mean, minimum, maximum, RMS slope, and total absolute slope. The remaining features are observed duration, four early-shape measurements, and 32 smoothed waveform coordinates sampled densely near the start.

The curves below show the median of selected descriptors across **training beats**, grouped by class. The energy-share and spline-RMS panels use logarithmic scales to show smaller bands and scales alongside larger ones.

![Training class signatures for Fourier energy, early energy, and spline detail](reports/figures/ecg_feature_signatures.png)

## Random Forest

Random Forest adds **25 features** to the 166 shared signal features using class-specific searches of training beats. Each class index uses early waveform coordinates, window means, and duration scaled by 2.5. Comparing the retrieved templates over all 32 waveform coordinates lets the later part of the beat influence the distances.

Each of the five classes contributes the following measurements.

1. Nearest distance in the search coordinates
2. Mean distance to five nearby templates
3. Distance relative to the closest class match
4. Nearest distance after comparing full waveform coordinates
5. Mean of the three closest full-waveform distances

Each training beat is excluded from its own template search. Each cross-validation fold builds its indices from its fit rows. Out-of-fold predictions tune the minority-class score multipliers for macro F1, with the normal group fixed at 1. The final **256-tree** forest uses entropy splits and bootstrap draws of 85% of the training-set size. The training folds select the split criterion and the strength of the reweighting. [Cross-validation tuning](models/metrics/classical_cross_validation_tuning.csv)

The first half of the trees estimates the difficulty of each training beat using predictions from trees whose bootstrap draws excluded it. The second half gives more weight to beats for which those predictions assign low confidence to the true class. The weighting is stronger for supraventricular ectopic and fusion beats. Both halves contribute to the final class probabilities. Training-fold macro F1 selected a weighting strength of **9** over **5**.

Reweighting raised Random Forest macro F1 from **0.9237 to 0.9264** on validation and from **0.9123 to 0.9143** on the same test beats. Against the CNN, the forest’s paired validation difference is **−0.0057 macro F1** with a 95% interval of **−0.0165 to +0.0048**. [Paired validation comparisons](reports/tables/random_forest_paired_validation.csv)

![Paired validation macro-F1 differences for Random Forest](reports/figures/random_forest_validation_differences.png)

## Evaluation

Classical hyperparameters are tuned with three stratified folds inside the training partition. The residual CNN and Transformer use weighted cross-entropy, AdamW, and waveform augmentation. Their checkpoint epoch is selected on an internal training split. The CNN uses convolution, residual blocks, and global average pooling. The Transformer embeds overlapping seven-sample patches at stride four, producing 47 learned tokens with position information. Both models take the CSV waveform as input. [Model training and architectures](src/deep_learning)

All six candidates are evaluated on the same validation beats. The highest validation macro F1 selects the checkpoint, with accuracy as the first tie-breaker. The selected checkpoint is recorded with its SHA-256 hash. The frozen test comparison preserves that validation order and measures the resulting predictions on the supplied test beats. The 95% intervals use 1,000 bootstrap draws within true classes. Paired comparisons resample the same beats for both models.

### Validation

Macro F1 gives each class equal weight. Balanced accuracy averages recall across classes. The validation interval plot shows both measures, and the heatmap exposes differences hidden by an overall average. The experiment log records the CNN tuning loss and macro F1 from its training console and the full structured Transformer history. [Validation confidence intervals](reports/tables/candidate_validation_confidence_intervals.csv) · [Training history](models/metrics/deep_learning_training_history.csv)

![Validation macro F1 and balanced accuracy with 95% intervals](reports/figures/model_candidate_validation_comparison.png)

![Validation F1 by class for each model](reports/figures/candidate_validation_class_f1.png)

<details>
<summary>Neural training curves</summary>

![CNN and Transformer internal tuning loss and macro F1](reports/figures/deep_learning_training_history.png)

</details>

### Test errors by class

A confusion-matrix row answers where a beat of a given true class was assigned. In the test set the CNN achieved **0.8555** F1 on S beats, compared with **0.8307** for XGBoost. On F beats, XGBoost achieved **0.8418** and the CNN achieved **0.8272**. Their overall scores are close, with different error patterns on the rare classes. [Test per-class metrics](reports/tables/candidate_test_per_class_metrics.csv) · [Raw confusion counts](reports/tables/candidate_test_confusions.csv)

![Test F1 by beat class across all models](reports/figures/candidate_test_class_f1.png)

![Row-normalized test confusion matrices for all six models](reports/figures/candidate_test_confusions.png)

### Ranking and confidence

One-vs-rest precision–recall curves separate each class from the remaining beats and show how precision changes as recall increases. The dotted line marks the class prevalence. Macro AP averages the five class-level average-precision values. The selected-CNN report also includes per-class ROC curves and ROC AUC. [Selected CNN test metrics](reports/tables/final_selected_model_test_metrics.csv) · [Selected CNN intervals](reports/tables/final_selected_model_confidence_intervals.csv)

![Test precision–recall curves by class for all six models](reports/figures/candidate_test_precision_recall.png)

<details>
<summary>ROC curves and paired test comparisons for all models</summary>

![Test ROC curves by beat class for all six models](reports/figures/candidate_test_roc.png)

![Paired test macro-F1 differences against the validation-selected CNN](reports/figures/candidate_test_paired_differences.png)

</details>

The reliability figure compares the predicted label’s confidence with its observed accuracy in ten equal-width bins. Expected calibration error (ECE) weights each absolute gap by the number of beats in that bin. The confidence distribution shows which bins carry the most examples. Log loss, multiclass Brier score, and reliability use probability outputs. Linear SVM margins are used for ranking metrics. [Reliability bin table](reports/tables/candidate_test_calibration.csv)

![Probability reliability and confidence distribution across models](reports/figures/candidate_test_reliability.png)

<details>
<summary>Selected model ROC, precision–recall, sensitivity, and specificity</summary>

![One-vs-rest ROC and precision–recall curves for the selected CNN](reports/figures/final_selected_model_roc_pr.png)

![Precision, sensitivity, specificity, and F1 for the selected CNN](reports/figures/final_selected_model_per_class.png)

</details>

## Run locally

Use Python 3.12 or newer. Download `mitbih_train.csv` and `mitbih_test.csv` and put them in `data/raw/`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run_project.sh
```

The runner validates the CSVs, creates the split and feature matrices, trains both model families, selects a checkpoint, and builds the figures and tables. Set `ECG_CLASSICAL_JOBS` to control classical training workers. The default is three.

### Neural training experiments

Use `python -m src.deep_learning.train --help` to see the training options. Both models expose epoch limits, batch size, early stopping, learning rate, and weight decay. For the CNN, use `--cnn-channels` and `--cnn-dropout`. For the Transformer, use `--transformer-width`, `--transformer-layers`, and `--transformer-dropout`.

The commands below reproduce the shorter neural runs. `--output-dir` puts the checkpoints, figures, and metrics in each run's directory. `--evaluate-test` scores the saved checkpoint after epoch selection. The metrics directory includes the training settings and architecture in `deep_learning_experiment.json`.

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m src.deep_learning.train \
  --models residual_cnn_1d --epochs 12 --output-dir runs/neural-cnn-short --evaluate-test
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 .venv/bin/python -m src.deep_learning.train \
  --models ecg_transformer --epochs 10 --output-dir runs/neural-transformer-short --evaluate-test
```

The CPU experiment uses the standard model widths, depths, dropout, and optimizer settings. The shorter runs limit the number of training epochs and select a checkpoint within each limit. All three scores below use the same 21,892 test beats. [Experiment scores and checkpoint hashes](reports/tables/neural_epoch_limit_experiment.csv)

| Model | Epoch limit | Selected epoch | Test macro F1 | Standard test macro F1 |
|:---|---:|---:|---:|---:|
| Random Forest reference | — | — | **0.9143** | 0.9143 |
| Residual 1D CNN | 12 | 10 | 0.9063 | 0.9266 |
| ECG Transformer | 10 | 10 | 0.8594 | 0.8603 |

With saved checkpoints and processed data, refresh the comparison and signal figures without refitting.

```bash
.venv/bin/python -m src.models.final_report
.venv/bin/python -m src.models.test_comparison
.venv/bin/python -m src.visualization.signal_report
.venv/bin/python -m unittest discover -s tests -v
```

| Notebook | What it covers |
|---|---|
| [01 · Training data](notebooks/01_eda.ipynb) | Waveforms and class imbalance |
| [02 · Signal processing](notebooks/02_signal_and_features.ipynb) | Filtering, Fourier and spline decomposition, and feature extraction |
| [03 · Classical models](notebooks/03_ml_model_training.ipynb) | Feature-based models and training folds |
| [04 · Deep learning](notebooks/04_deep_learning_models.ipynb) | Raw-waveform CNN and Transformer training |
| [05 · Final evaluation](notebooks/05_final_evaluation.ipynb) | Validation selection and test diagnostics for all candidates |
