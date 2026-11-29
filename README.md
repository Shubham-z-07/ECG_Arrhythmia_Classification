# ECG Arrhythmia Classification Using Signal Processing

This project compares engineered ECG features with neural waveform models on patients held out from training. The central question is whether the rhythm around a beat and changes in its shape help a Random Forest classify supraventricular ectopic (**S**) and fusion (**F**) beats.

[Results](#results) · [Dataset](#dataset-and-splitting) · [Signal processing](#signal-processing) · [Random Forest](#random-forest) · [Run locally](#run-locally)

## Results

**Linear SVM** led validation and had the highest test macro F1 at **0.4272** on 23,313 beats from nine held-out patients. Its 95% patient-bootstrap interval was **0.2481–0.5304**.

| Validation rank | Model | Validation macro F1 | Test macro F1 | Test balanced accuracy |
|---:|---|---:|---:|---:|
| 1 | **Linear SVM** | 0.5676 | **0.4272** | 0.5349 |
| 2 | Feature-only Random Forest | 0.5030 | 0.3472 | 0.4001 |
| 3 | XGBoost | 0.4991 | 0.4188 | 0.4622 |
| 4 | Logistic Regression | 0.4904 | 0.3916 | 0.4575 |
| 5 | Residual 1D CNN | 0.4594 | 0.4042 | 0.4905 |
| 6 | Morphology Random Forest | 0.4467 | 0.3764 | 0.4578 |
| 7 | ECG Transformer | 0.3013 | 0.3731 | 0.4733 |

The tuned forest uses **50 focused rhythm and waveform features** and within-class patient weighting. It placed **fifth of seven** on test macro F1 with **0.3764**, compared with **0.3472** for the feature-only forest. The paired difference between Linear SVM and the tuned forest was 0.0508 macro F1, with a 95% patient-bootstrap interval from −0.0702 to 0.1139. [All test metrics](reports/records/tables/candidate_test_metrics.csv) · [Checkpoint selection and hashes](reports/records/tables/final_model_selection.json)

![Test macro F1 and balanced accuracy with patient-bootstrap intervals](reports/records/figures/candidate_test_comparison.png)

## Dataset and splitting

The main experiment starts from the original MIT-BIH Arrhythmia Database on PhysioNet. The pipeline reads the WFDB signal, header, and reference annotation files. It maps supported beat annotations into N, S, V, F, and Q. These are the normal and related, supraventricular ectopic, ventricular ectopic, fusion, and paced or unclassifiable groups. Reference annotations supply beat locations, so the task is to classify a beat once its location is given. [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) · [Heartbeat-interval and morphology approach](https://pubmed.ncbi.nlm.nih.gov/15248536/) · [Annotation mapping](src/data/prepare_records.py)

The partition is fixed in [the patient manifest](protocols/mitdb_patient_splits.json). It was set from annotation support before fitting models. Records 201 and 202 belong to one patient and stay together. The lead is MLII or II when present, with the first recorded lead as the fallback. [Record inventory and leads](reports/records/tables/record_split_manifest.csv)

| Split | Patients | N | S | V | F | Q | Total beats |
|---|---:|---:|---:|---:|---:|---:|---:|
| Training | 29 | 52,818 | 1,797 | 4,915 | 411 | 4,129 | 64,070 |
| Validation | 9 | 17,849 | 623 | 1,140 | 24 | 1,790 | 21,426 |
| Test | 9 | 19,383 | 351 | 1,145 | 366 | 2,068 | 23,313 |

The same original database underlies the historical CSV experiment. This experiment uses a new patient partition, freshly extracted waveforms, and newly trained checkpoints. Fusion beats cluster in a few patients. Patient 213 accounts for 362 of 366 test fusion beats.

![Beat class supports and preceding RR intervals](reports/records/figures/ecg_data_profile.png)

## Signal processing

The pipeline resamples the chosen lead at 125 Hz with a polyphase anti-aliasing filter. Each example is a 187-sample window with its annotated beat at index 60, giving 480 ms of preceding waveform and just over one second after the annotation. Waveforms are scaled within each window for the shared waveform input. The recording-aware descriptors also use the voltage and original annotation timestamps. Edge beats and beats without the required history or next timestamp are excluded consistently across model families.

### Waveform features

The 166-column waveform representation combines four branches.

| Branch | Columns | Signal information |
|---|---:|---|
| Butterworth baseline | 29 | Fixed-band FFT power, moments, slopes, peaks, and short-lag autocorrelation |
| Local morphology | 82 | Time-window extrema, mean amplitude, slope, and sampled shape |
| Fourier decomposition and Hilbert features | 39 | Local energy, analytic envelope, and phase change across six fixed bands |
| Undecimated spline details | 16 | Detail energy, amplitude, and timing at four smoothing scales |

A 0.5–45 Hz Butterworth band-pass built from a third-order prototype gives the baseline branch its filtered waveform. Applying its second-order sections forward and backward cancels phase delay and squares the one-pass magnitude response. The Fourier and spline branches use reflection at the fixed-window edges before describing the observed crop.

![Beat waveform and Butterworth response](reports/records/figures/ecg_filter_design.png)

The Fourier branch uses a fixed-band implementation inspired by the Fourier decomposition method (FDM). It partitions the DFT of the reflected waveform at 0.5, 5, 12, 22, and 40 Hz up to the 62.5 Hz Nyquist frequency. Inverse-transforming each masked spectrum reconstructs its band in the time domain. Their sum reconstructs the reflected input. The features describe where energy lies within a band and when it occurs in the beat. Above 0.5 Hz, the analytic signal supplies an envelope and an amplitude-weighted estimate of adjacent phase change. [Fourier decomposition method](https://pmc.ncbi.nlm.nih.gov/articles/PMC5378250/)

$$
c_b[n] = \operatorname{IDFT}\!\left(X[k]\,\mathbf{1}_{k\in B_b}\right)[n],
\qquad
x_{\mathrm{ext}}[n] = \sum_b c_b[n].
$$

The spline branch smooths with the taps $[1,4,6,4,1]/16$ at dilations 1, 2, 4, and 8. Each subtraction $d_j=s_{j-1}-s_j$ captures detail at one scale while retaining the original sample positions. The four details plus the final smooth reconstruct the signal.

![Fourier-band and spline decomposition of a training beat](reports/records/figures/ecg_signal_decomposition.png)

![Median band energy and spline detail by training class](reports/records/figures/ecg_feature_signatures.png)

### RR timing and recent morphology

The 22-column recording context adds ten RR descriptors and twelve waveform-context descriptors. The RR intervals immediately before and after an annotated beat preserve prematurity and pause information that is hard to infer from a fixed waveform window. The pipeline normalizes both intervals by the median of the previous twelve intervals, excluding the interval ending at the current beat from that baseline. It also uses the median absolute deviation to describe recent rhythm variability and scale the current interval's deviation.

$$
r_i^- = t_i-t_{i-1}, \qquad r_i^+ = t_{i+1}-t_i,\qquad
m_i = \operatorname{median}\left(r_{i-12}^-,\ldots,r_{i-1}^-\right).
$$

The morphology branch normalizes each nearby waveform around its annotated QRS window, then forms a reference from the preceding twelve unlabeled beats in the recording. It measures QRS width proxies, amplitude, slope, correlation, and error against that reference. Correlation is also evaluated over a ±16 ms shift to reduce sensitivity to small alignment differences. The after-beat RR interval makes this an offline classifier.

![Preceding RR, following RR, and change from recent QRS shape](reports/records/figures/record_rhythm_context.png)

## Random Forest

All five classical candidates have access to the shared **188** features, covering the waveform and recording context. The morphology Random Forest searches settings with and without 25 class-template distances. The index prioritizes waveform samples near the annotated beat, three local shape averages, and a QRS duration proxy. Retrieved waveform shapes are compared across a wider set of sampling coordinates.

When class-template distances are enabled, every training query excludes templates from its entire patient. Validation and test queries use the fit-patient index. The grouped search tests a compact rhythm-and-shape input, removal of the twelve local morphology columns, and patient weighting within each class. The patient-weighted setting reduces the influence of patients who contribute the most beats of a class.

Three patient-disjoint training folds generate out-of-fold probabilities for each forest setting. The search chooses a model and class multipliers $w_k$ by pooled macro F1 on those predictions. At inference the classifier assigns the beat to $\arg\max_k w_k p_k(x)$, where $p_k(x)$ is the forest's class probability. The final fit uses 256 trees and keeps those multipliers fixed for validation and test.

The CNN and Transformer use the resampled, centered, and scaled waveform. The classical models also use surrounding beat timing and unlabeled waveform history. The neural models fit on 23 training patients and use the other six to choose an epoch. The classical models refit on all 29 training patients after tuning. All seven use the same validation and test beats. The feature-only forest’s ablations measure the contribution of individual feature blocks within one estimator.

## Evaluation

Classical tuning and neural early stopping use separate patient groups inside training. Validation macro F1 chooses the checkpoint. The evaluation records SHA-256 hashes for all candidates before the test comparison. The score tables retain validation order.

Macro F1 gives each beat class equal weight. Balanced accuracy averages class recall. Patient-bootstrap intervals resample whole patients, keeping all beats from a sampled patient together. The intervals use draws containing all five classes. Paired differences use the same patients for both candidates. [Overlap checks](models/metrics/records/sanity_split_checks.csv) · [Shuffled-label control](models/metrics/records/sanity_shuffled_labels.csv)

### S and F beats

| Forest | Test S F1 | Test F F1 |
|---|---:|---:|
| Feature-only Random Forest | 0.1093 | 0.0528 |
| Morphology Random Forest | 0.1368 | 0.0880 |

XGBoost had the highest test S F1 at **0.1826**, and Linear SVM had the highest test F F1 at **0.5223**. The plot shows how those scores vary by patient. [Per-class test metrics](reports/records/tables/candidate_test_per_class_metrics.csv)

The feature-only forest’s validation ablation uses the same model settings for each input. Its macro F1 was **0.4410** with waveform features and **0.5030** with recording context included. Removing the full Fourier block scored **0.5318**. All feature-only variants scored zero F1 on the 24 validation F beats. The dashed lines mark the full feature set. [Feature ablation](reports/records/tables/random_forest_feature_ablation.csv)

![Validation macro F1, S F1, and F F1 after removing feature blocks](reports/records/figures/random_forest_ablation.png)

![Test F1 for S and F beats by patient, with class support](reports/records/figures/candidate_test_patient_minority.png)

### Model comparisons

![Validation macro F1 and balanced accuracy with patient-bootstrap intervals](reports/records/figures/model_candidate_validation_comparison.png)

![Test F1 by beat class](reports/records/figures/candidate_test_class_f1.png)

[Paired test differences](reports/records/tables/candidate_test_paired_differences.csv) · [Patient-level class metrics](reports/records/tables/candidate_test_by_patient.csv) · [Training-fold tuning](models/metrics/records/classical_cross_validation_tuning.csv)

<details>
<summary>Confusion matrices, score curves, confidence, and training history</summary>

![Test confusion matrices](reports/records/figures/candidate_test_confusions.png)

![Per-class precision–recall curves](reports/records/figures/candidate_test_precision_recall.png)

![Per-class ROC curves](reports/records/figures/candidate_test_roc.png)

![Confidence reliability on the test set](reports/records/figures/candidate_test_reliability.png)

![Neural model tuning loss and macro F1 by epoch](reports/records/figures/deep_learning_training_history.png)

</details>

Training was resumed after interrupted runs. Validation scores were replayed from the saved checkpoints. Some cross-validation scores and the CNN epoch history retain the precision recorded in the training console. The tuning table identifies the recovered rows.

## Run locally

Use Python 3.12 or newer. Download and unpack the public WFDB archive, then select the recording workflow.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

mkdir -p data/external/mitdb
curl -fL https://physionet.org/static/published-projects/mitdb/mit-bih-arrhythmia-database-1.0.0.zip -o /tmp/ecg-mitdb.zip
unzip /tmp/ecg-mitdb.zip -d data/external/mitdb

./run_project.sh records
```

The optional second argument is the directory containing `RECORDS`, `.hea`, `.dat`, and `.atr` files. The runner uses `data/processed/records/` and `models/checkpoints/records/` for local artifacts and `reports/records/` for figures and tables.

The patient-holdout notebook displays the split, features, and comparison plots. [Patient-holdout notebook](notebooks/06_patient_holdout.ipynb)

The [historical beat CSV benchmark](docs/beat_csv_benchmark.md) can be reproduced with `./run_project.sh csv`. It retains its original figures and evaluation tables.

```bash
.venv/bin/python -m unittest discover -s tests -v
```
