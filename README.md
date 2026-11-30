# ECG Arrhythmia Classification with Signal Processing and Machine Learning

The objective is to accurately classify heartbeats from electrocardiogram (ECG) signals using signal processing and machine learning, including deep learning. The project builds one workflow from labeled beat waveforms to predictions for five beat groups.

[Project aim](#project-aim) · [Dataset](#dataset) · [Signal processing](#signal-processing) · [Models](#models) · [Results](#results) · [Run locally](#run-locally)

## Project aim

An ECG records changes in electrical activity over time. The shape and timing of a heartbeat can help distinguish one type of beat from another. In this project, the dataset supplies one waveform segment per beat, and the classifier assigns that segment to one of five groups.

The goal is to classify beats accurately across all five groups, including the rarer supraventricular ectopic and fusion beats. The classical models learn from features extracted by filters and waveform analysis, and the neural models learn patterns directly from the waveform samples. Comparing all six models on the same beats helps assess how well each approach meets the goal. Macro F1 gives every group equal weight, and per-class scores and confusion matrices show where the predictions go wrong.

## Dataset

The ECG Heartbeat Categorization dataset by Shayan Fazeli provides the CSV files used in the project. Its MIT-BIH subset comes from the MIT-BIH Arrhythmia Database. The supplied data has already been segmented into beats, resampled to 125 Hz, scaled, and padded to 187 samples per row. This repository starts from those files and implements the data split, feature extraction, model training, and evaluation. [Dataset download](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) · [Dataset methodology](https://arxiv.org/abs/1805.00794) · [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)

The supplied training file contains 87,554 beats. A stratified 80/20 split with seed `42` preserves the class proportions in the training and validation partitions. The supplied test file forms a third partition.

| Label | Beat group | Training | Validation | Test |
|:---|:---|---:|---:|---:|
| N | Normal and related beats | 57,977 | 14,494 | 18,118 |
| S | Supraventricular ectopic beats | 1,778 | 445 | 556 |
| V | Ventricular ectopic beats | 4,630 | 1,158 | 1,448 |
| F | Fusion beats | 513 | 128 | 162 |
| Q | Paced, paced-fusion, or unclassifiable beats | 5,145 | 1,286 | 1,608 |
| **Total** | | **70,043** | **17,511** | **21,892** |

About 82.8% of the test beats belong to N, and about 0.7% belong to F. A classifier that predicts N for every beat would therefore get about 82.8% accuracy and miss every beat in the other four groups. [Class counts and proportions](reports/tables/ecg_split_class_summary.csv)

![Beat counts by class and training waveform lengths](reports/figures/ecg_data_profile.png)

![Example waveform for each beat group](reports/figures/mitbih_examples_per_class.png)

## Signal processing

At 125 Hz, a sample represents 8 ms and the highest frequency representable on the sampling grid is 62.5 Hz. The feature pipeline describes each beat in both the time and frequency domains. The first feature block filters the full row. The other blocks use the last nonzero sample to estimate where the observed segment ends. They reflect the segment at its edges to reduce abrupt transitions during filtering, then measure features over the observed samples.

| Feature block | Features | What it measures |
|:---|---:|:---|
| Butterworth baseline | 29 | Amplitude statistics, slopes, peaks, autocorrelation, and FFT power |
| Waveform shape | 82 | Observed duration, local extrema, slope, variation, and sampled shape |
| Fourier bands and Hilbert descriptors | 39 | How signal energy is distributed across frequency and time |
| Spline detail | 16 | Strength and timing of changes at four smoothing scales |
| **Total** | **166** | One common feature vector per beat |

### Filtering and baseline measurements

The Butterworth band-pass uses a third-order design with cutoffs of **0.5 Hz and 45 Hz**. It reduces slow baseline drift and high-frequency content. The filter runs forward and backward using second-order sections. This cancels phase delay and squares the single-pass magnitude response. Measurements from the filtered waveform include peak prominence, changes between adjacent samples, the frequency with the most power, and the frequency below which 85% of spectral power lies. [Butterworth filter](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.butter.html) · [Forward–backward filtering](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html)

![An ECG beat before and after filtering and the filter's frequency response](reports/figures/ecg_filter_design.png)

### Fourier bands and the Hilbert transform

The project uses a fixed-band implementation inspired by the Fourier Decomposition Method. It takes the discrete Fourier transform of the reflected beat, assigns bins to six bands, and applies an inverse transform to each band. The band waveforms sum back to the reflected input up to numerical precision. The bands are **0–0.5**, **0.5–5**, **5–12**, **12–22**, **22–40**, and **40–62.5 Hz**. [Fourier Decomposition Method](https://pmc.ncbi.nlm.nih.gov/articles/PMC5378250/)

Each band contributes its share of the measured energy, the amount in the first 144 ms and from 144 to 480 ms, and the center of that energy in time. For bands above 0.5 Hz, the Hilbert transform also provides an amplitude envelope and a frequency estimate from the phase change between samples. This gives the model information about when an oscillation occurs within a beat. [Hilbert transform](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.hilbert.html)

### Spline detail and local waveform shape

Spline smoothing uses the taps `[1, 4, 6, 4, 1] / 16` with dilations of 1, 2, 4, and 8 samples. The difference between consecutive smooths gives a detail signal at each scale. A separate shape block uses Gaussian smoothing and nine overlapping time windows to measure local amplitude and slope. It also keeps 32 sampled waveform coordinates for comparing beat shapes. [Feature extraction code](src/features)

![Fourier bands and spline details for an example beat](reports/figures/ecg_signal_decomposition.png)

![Training feature profiles by beat group](reports/figures/ecg_feature_signatures.png)

## Models

The four classical models use the signal features above. The two neural models receive the same 187 waveform samples and learn intermediate representations during training.

| Model | Input | How it makes a prediction |
|:---|:---|:---|
| Logistic Regression | 166 signal features | Estimates class probabilities from a linear combination of standardized features. |
| Linear SVM | 166 signal features | Uses linear margins to separate the classes in standardized feature space. |
| Random Forest | 166 signal features and 25 template-distance features | Combines 256 decision trees. Template distances compare a beat with training examples from each class. The second group of trees gives more weight to difficult training examples. |
| XGBoost | 166 signal features | Adds decision trees sequentially to improve the model's predictions. |
| Residual 1D CNN | 187 waveform samples | Uses convolution to detect short waveform patterns. Residual connections and pooling combine these patterns into a class prediction. |
| ECG Transformer | 187 waveform samples | Divides the waveform into 47 overlapping learned patches and uses attention to combine information across the beat. |

Random Forest builds template indices inside each training fold and excludes the query beat from its own template search. Trees whose bootstrap samples excluded a given beat estimate how difficult that beat is to classify. The model also tunes its class decision weights using out-of-fold predictions. Logistic Regression and Linear SVM tune regularization and class weighting. XGBoost tunes depth, learning rate, and sample weighting. Both neural models use AdamW, weighted cross-entropy, and waveform augmentation during training. [Classical tuning results](models/metrics/classical_cross_validation_tuning.csv) · [Neural architectures](src/deep_learning) · [Neural training history](models/metrics/deep_learning_training_history.csv)

## Evaluation

1. **Fit and tune.** Classical models use three stratified folds within the training partition. The neural models use an internal training split for early stopping.
2. **Select.** Compare all six checkpoints on the shared validation partition. Validation macro F1 determines the rank, with accuracy as the first tie-breaker.
3. **Test.** Evaluate the frozen checkpoints on the 21,892 supplied test beats. The recorded checkpoint hash identifies the selected model. The reported 95% intervals use 1,000 bootstrap resamples within true classes.

Accuracy is the fraction of all beats classified correctly. Precision measures how often a prediction for a class is correct, and recall measures how many true beats of that class the model finds. F1 combines precision and recall. **Macro F1** averages the five class F1 scores equally, while **balanced accuracy** averages class recall. Macro average precision, or macro AP, summarizes the precision–recall curves across the five classes. [Validation metrics](reports/tables/final_model_comparison.csv) · [Selected checkpoint and settings](reports/tables/final_model_selection.json)

## Results

The table follows validation rank. Each row reports the same measurements for its frozen checkpoint. [Full test metrics](reports/tables/candidate_test_metrics.csv)

| Validation rank | Model | Validation macro F1 | Test macro F1 | Test accuracy | Test balanced accuracy | Test macro AP |
|---:|:---|---:|---:|---:|---:|---:|
| 1 | Residual 1D CNN | 0.9321 | 0.9266 | 98.67% | 0.9174 | 0.9510 |
| 2 | XGBoost | 0.9284 | 0.9242 | 98.58% | 0.9024 | 0.9515 |
| 3 | Random Forest | 0.9264 | 0.9143 | 98.39% | 0.8930 | 0.9456 |
| 4 | ECG Transformer | 0.8703 | 0.8603 | 96.93% | 0.8807 | 0.9091 |
| 5 | Logistic Regression | 0.8694 | 0.8555 | 97.18% | 0.8106 | 0.8767 |
| 6 | Linear SVM | 0.8548 | 0.8459 | 97.15% | 0.7986 | 0.8781 |

![Test macro F1 and balanced accuracy for all models with 95% bootstrap intervals](reports/figures/candidate_test_comparison.png)

### Results by beat group

| Model | N F1 | S F1 | V F1 | F F1 | Q F1 |
|:---|---:|---:|---:|---:|---:|
| Residual 1D CNN | 0.9932 | 0.8555 | 0.9666 | 0.8272 | 0.9904 |
| XGBoost | 0.9926 | 0.8307 | 0.9662 | 0.8418 | 0.9900 |
| Random Forest | 0.9916 | 0.8193 | 0.9611 | 0.8129 | 0.9866 |
| ECG Transformer | 0.9836 | 0.6934 | 0.9238 | 0.7225 | 0.9782 |
| Logistic Regression | 0.9849 | 0.6970 | 0.9213 | 0.7042 | 0.9699 |
| Linear SVM | 0.9845 | 0.6950 | 0.9202 | 0.6548 | 0.9751 |

All six models scored above 0.98 F1 on the normal group. The scores vary more on S and F. The CNN had the highest test macro F1 and S F1, and XGBoost had the highest F F1 and macro AP. Their paired test macro-F1 difference was 0.0023, with a 95% interval from −0.0059 to +0.0108. The interval spans zero, so the observed gap is uncertain on this split. [Per-class test metrics](reports/tables/candidate_test_per_class_metrics.csv) · [Paired test differences](reports/tables/candidate_test_paired_differences.csv)

![Test confusion matrices for all models, with rows normalized by true class](reports/figures/candidate_test_confusions.png)

<details>
<summary>Additional evaluation plots and tables</summary>

| Report | What it shows |
|:---|:---|
| [Validation comparison](reports/figures/model_candidate_validation_comparison.png) | Macro F1 and balanced accuracy with confidence intervals |
| [Validation class scores](reports/figures/candidate_validation_class_f1.png) and [test class scores](reports/figures/candidate_test_class_f1.png) | F1 across the five beat groups |
| [Neural learning curves](reports/figures/deep_learning_training_history.png) | Loss and macro F1 during internal tuning |
| [Precision–recall curves](reports/figures/candidate_test_precision_recall.png) and [ROC curves](reports/figures/candidate_test_roc.png) | How class ranking changes across score thresholds |
| [Probability reliability](reports/figures/candidate_test_reliability.png) | Agreement between prediction confidence and observed accuracy |
| [Paired test comparisons](reports/figures/candidate_test_paired_differences.png) | Differences between models using the same resampled test beats |
| [Raw confusion counts](reports/tables/candidate_test_confusions.csv) | Counts behind the normalized confusion matrices |
| [Data checks](models/metrics/sanity_split_checks.csv) and [shuffled-label control](models/metrics/sanity_shuffled_labels.csv) | Duplicate-waveform checks and a test of what models learn with scrambled training labels |

</details>

## Conclusion

The workflow classified held-out ECG beats using both engineered signal features and learned waveform representations. Overall accuracy ranged from 96.93% to 98.67% across the six models. Scores varied more in macro F1 and on the two rarest beat groups. Those results show why accurate arrhythmia classification calls for checking how well the models recognize each group as well as how many beats they classify correctly overall.

The CSVs contain beat labels without patient identifiers, so the evaluation measures performance on held-out beats and leaves performance on unseen patients open. The test set includes 162 fusion beats, which makes its fusion scores particularly sensitive to a small number of predictions.

## Run locally

Use Python 3.12 or newer. Download `mitbih_train.csv` and `mitbih_test.csv` to `data/raw/`. [Dataset download](https://www.kaggle.com/datasets/shayanfazeli/heartbeat)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
./run_project.sh
```

The runner validates the CSVs, makes the split, extracts features, trains the models, and produces the evaluation tables and figures. `ECG_CLASSICAL_JOBS` controls the number of workers for classical model training and defaults to three. [Pipeline script](run_project.sh)

With saved checkpoints and processed data, regenerate reports and run the project tests with these commands.

```bash
.venv/bin/python -m src.models.final_report
.venv/bin/python -m src.models.test_comparison
.venv/bin/python -m src.visualization.signal_report
.venv/bin/python -m unittest discover -s tests -v
```

| Location | Contents |
|:---|:---|
| [`src/data/`](src/data) | CSV validation and data splitting |
| [`src/features/`](src/features) | Signal processing and feature extraction |
| [`src/models/`](src/models) and [`src/deep_learning/`](src/deep_learning) | Training, model selection, and evaluation |
| [`reports/`](reports) and [`models/metrics/`](models/metrics) | Figures, score tables, training logs, and checkpoint metadata |

The notebooks follow the same classification workflow, from understanding the beat data to evaluating the final predictions.

| Notebook | What it covers |
|:---|:---|
| [01 · Training data](notebooks/01_eda.ipynb) | Class distribution and example ECG beats |
| [02 · Signal processing](notebooks/02_signal_and_features.ipynb) | Filtering, Fourier and spline decomposition, and feature extraction |
| [03 · Classical models](notebooks/03_ml_model_training.ipynb) | Training folds, model tuning, and validation scores |
| [04 · Deep learning](notebooks/04_deep_learning_models.ipynb) | CNN and Transformer training and validation |
| [05 · Final evaluation](notebooks/05_final_evaluation.ipynb) | Model selection, test scores, and error analysis |
