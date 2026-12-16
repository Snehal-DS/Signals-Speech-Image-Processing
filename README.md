# Interpretable Machine Learning for Speech Quality Prediction

This project builds and evaluates machine-learning models that estimate perceived speech quality from acoustic measurements. It uses Mean Opinion Score (MOS) ratings from the NISQA corpus and compares conventional regression models with statistically screened and explainability-ranked feature subsets.

The goal is to study how well a compact set of signal descriptors can predict human quality ratings, while making the modeling process inspectable. In the experiments completed here, however, the full 74-feature model performed better on the development validation set than the tested reduced subsets. Official test results also varied across datasets, so the evidence does not support broad claims of robust or speaker-independent generalization.

> **Project status:** Completed analyses and outputs are included. The full NISQA audio corpus is not included in this repository. Reproducing audio extraction requires a separately obtained corpus and local path configuration.

## Contents

- [Problem and objectives](#problem-and-objectives)
- [Workflow](#workflow)
- [Data and features](#data-and-features)
- [Methodology](#methodology)
- [Results](#results)
- [Repository map](#repository-map)
- [Setup and execution](#setup-and-execution)
- [Reproducibility and limitations](#reproducibility-and-limitations)
- [Future improvements](#future-improvements)
- [References and data citations](#references-and-data-citations)

## Problem and objectives

Speech quality is often rated by listeners, which is informative but costly and time-consuming to collect. An objective predictor can provide a repeatable estimate from the audio signal. Here, MOS is the continuous prediction target, so the task is **regression**: the model predicts a numeric score rather than a quality class.

The project objectives were to:

1. Extract a consistent set of acoustic descriptors from speech recordings.
2. Inspect feature distributions, missingness, variance, correlations, and feature–MOS associations.
3. Compare regression baselines and evaluate whether statistical or explainability-guided feature selection reduces the feature count without sacrificing accuracy.
4. Evaluate a frozen all-feature model separately on three official NISQA test datasets.

## Workflow

```mermaid
flowchart TD
    A[ NISQA audio and MOS metadata ] --> B[ Audio preprocessing ]
    B --> C[ Extract 74 acoustic features ]
    C --> D[ Training-only statistical screening ]
    C --> E[ Training-only XAI ranking ]
    D --> F[ Compare full and ranked feature subsets ]
    E --> F
    C --> G[ Fit regression baselines on development data ]
    F --> G
    G --> H[ Freeze all-feature RBF-SVR protocol ]
    H --> I[ Score FOR, LIVETALK, and P501 separately ]
    I --> J[ Report errors, agreement, and limitations ]
```

The completed work contains two evaluation stages: early 500/150-row pilot validation experiments and a later full simulated-development fit with dataset-specific official test scoring. They are reported separately below.

## Data and features

The source data are the **NISQA Speech Quality Corpus**, which provides audio and subjective quality labels. MOS is used as the target. The project’s full-data protocol used the complete simulated training and validation partitions (10,000 and 2,500 clips, respectively) and then evaluated three test partitions independently: `NISQA_TEST_FOR` (240 clips), `NISQA_TEST_LIVETALK` (232), and `NISQA_TEST_P501` (240). `NISQA_TEST_NSC` was not available in the inspected corpus distribution and was not evaluated. Live training/validation partitions were outside the frozen simulated-domain training protocol.

Audio was converted to mono and resampled to 16 kHz. The extractor used an FFT size of 2,048 samples and a hop length of 512, and computed waveform, short-time RMS and zero-crossing rate, spectral centroid/bandwidth/rolloff/flatness/entropy/flux, 13 MFCCs and first-order MFCC deltas. Frame-level measurements were summarized by their mean and standard deviation, resulting in 74 predictors per clip. MOS and file identifiers are metadata, not acoustic predictors.

The audio corpus and derived full feature tables are not distributed here. Obtain NISQA from the authors’ corpus release, check its included dataset-specific terms, and configure the local metadata/audio root before running full extraction.

## Methodology

### Preprocessing and feature screening

Model pipelines imputed missing values with the training-set median; scaling was used for models that require it, including SVR and Ridge. Imputers and scalers were fitted on training data only. The pilot tables contained 500 training and 150 validation clips, 74 numeric features, and no feature missingness.

Statistical screening combined feature–target association measures (including linear and rank-based correlation, F-regression, and mutual information) and examined variance, multicollinearity, and missingness. These statistics help prioritize candidates; they do not establish that a feature causes perceived quality or will improve prediction.

### Explainability-guided selection

An internal split of the 500 pilot training rows was used to rank all features with permutation importance and tree-based importance; SHAP was also computed. The external pilot validation labels were not used to form that ranking. Permutation importance asks how much model performance changes when a feature’s values are shuffled. SHAP attributes a prediction across features under its modeling assumptions. Both can distribute or distort importance among correlated features, so they are interpretive aids rather than proof of acoustic mechanisms.

The subset sweep compared all 74 features with top 25%, 50%, and 75% subsets from statistical, XAI, and combined rankings. The tested subsets therefore contained 19, 37, or 56 features. Three regressors (RBF-SVR, Ridge, Random Forest) were compared in this sweep.

### Models and metrics

Baseline models were Linear Regression, Ridge, Random Forest, Gradient Boosting, and RBF-SVR. Evaluation reports:

- **MAE / RMSE:** average absolute and squared-error scale (lower is better).
- **R²:** variance explained relative to predicting the target mean; it can be negative.
- **PLCC / SRCC:** Pearson linear correlation and Spearman rank correlation between predictions and ratings; higher indicates stronger association, not necessarily low error.

## Results

### Pilot development validation

All figures below use the same 500-row training and 150-row pilot validation split. This validation set was reused in model and subset comparisons, so these scores are development results, not an untouched test estimate.

| Baseline model | Features | MAE ↓ | RMSE ↓ | R² | PLCC | SRCC |
|---|---:|---:|---:|---:|---:|---:|
| RBF-SVR | 74 | **0.7052** | **0.8622** | **0.4411** | 0.6688 | 0.6746 |
| Ridge | 74 | 0.7287 | 0.8778 | 0.4207 | 0.6601 | 0.6640 |
| Random Forest | 74 | 0.7327 | 0.8829 | 0.4140 | 0.6502 | 0.6578 |
| Linear Regression | 74 | 0.7337 | 0.8975 | 0.3944 | 0.6530 | 0.6604 |
| Gradient Boosting | 74 | 0.7359 | 0.9014 | 0.3891 | 0.6319 | 0.6302 |

The best reduced-feature result in the 30-run subset sweep was a 56-feature XAI-ranked RBF-SVR (MAE 0.7162, RMSE 0.8832, R² 0.4136). It did not beat the 74-feature RBF-SVR (MAE 0.7052). The experiments therefore do not show an accuracy benefit from reducing features.

### Frozen model on official test partitions

The final protocol fit the 74-feature RBF-SVR on all 12,500 simulated development clips. The pipeline used median imputation and standard scaling fitted to those development rows; the SVR used an RBF kernel, `C=10`, `epsilon=0.1`, and `gamma=scale`. Each test dataset was scored separately without pooling or test-based model selection.

| Test dataset | Clips | MAE ↓ | RMSE ↓ | R² | PLCC | SRCC |
|---|---:|---:|---:|---:|---:|---:|
| NISQA_TEST_FOR | 240 | 0.6841 | 0.8725 | -0.0150 | 0.4334 | 0.3917 |
| NISQA_TEST_LIVETALK | 232 | 0.8097 | 1.0122 | -0.1625 | 0.3275 | 0.2973 |
| NISQA_TEST_P501 | 240 | 0.7800 | 0.9896 | 0.0551 | 0.5215 | 0.5158 |

Errors and correlations differ by dataset. R² is near zero or negative, indicating weak explained variance against a mean-prediction reference on these partitions despite positive correlations. Treat these as dataset-specific results, not one common-domain score. Test MOS ranges and descriptive values were inspected during preflight before the protocol was frozen; no test prediction scores or model choices were used at that stage. Thus this was not a fully blind evaluation. Reduced-feature models were not evaluated on these official test partitions.

## Repository map

```text
.
├── README.md
├── code/
│   ├── 00_audit_nisqa.py             # Initial corpus/feature audit utility
│   ├── 01_pilot_pipeline.py          # Original pilot feature and model pipeline
│   └── find_nisqa_csv.py              # Locate NISQA metadata CSV files
├── nisqa_outputs/                     # Earlier pilot outputs (duplicate snapshot)
├── nisqa_research_starter/
│   ├── README.md                      # Earlier starter-pack notes; see status caveat
│   ├── requirements.txt
│   ├── scripts/                       # Audit, EDA, baselines, XAI, subset, preflight
│   ├── pilot_results/                 # 500/150 feature tables and pilot outputs
│   ├── final_execution/
│   │   ├── task_c/ ... task_f/        # Completed development analyses and records
│   │   ├── task_g/full_features/      # Extracted feature CSVs for completed protocol
│   │   └── task_g/final_test_evaluation/ # Frozen model, metrics, predictions
│   └── submission/                    # Article drafts, audits, and verification notes
└── Final - NISQA_Remaining_Execution_Pack/
    └── NISQA_Remaining_Execution_Pack/ # Supplemental guidance and concepts
```

The `nisqa_research_starter/README.md` describes an earlier state when full-data Task G had not yet been run. The later run and its scope are documented in `nisqa_research_starter/final_execution/EXECUTION_REPORT.md` and the `task_g/` records. The two pilot-output locations are snapshots, not separate independent experiments.

## Setup and execution

### Prerequisites

- Python 3.10 or newer (the recorded full extraction environment used Python 3.13.7).
- NISQA corpus files for audio extraction; they are not bundled here.
- A terminal opened at the repository root.

Create an environment and install the analysis requirements:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r nisqa_research_starter/requirements.txt
```

The recorded full-audio extractor additionally uses `librosa` (recorded version 1.0.0). Install it if needed:

```powershell
python -m pip install librosa
```

The checked-in pilot feature CSVs allow the development analyses to run without the audio corpus. From the repository root, enter the starter directory:

```powershell
Set-Location nisqa_research_starter
```

Run the analysis sequence (these commands target the included `pilot_results` tables):

```powershell
python scripts\01_dataset_audit.py --data-dir pilot_results --out-dir final_execution\task_b
python scripts\02_eda_statistics.py --data-dir pilot_results --train-file train_features.csv --validation-file validation_features.csv --out-dir final_execution\task_c --target mos --seed 42
python scripts\03_baseline_models.py --data-dir pilot_results --train-file train_features.csv --validation-file validation_features.csv --out-dir final_execution\task_d --target mos --seed 42
python scripts\04_xai_all_features.py --data-dir pilot_results --train-file train_features.csv --out-dir final_execution\task_e --target mos --seed 42 --max-explain 200
python scripts\05_feature_subset_experiments.py --data-dir pilot_results --train-file train_features.csv --validation-file validation_features.csv --stat-file final_execution\task_c\stage_c_statistical_ranking.csv --xai-file final_execution\task_e\stage_e_xai_ranking_all_features.csv --out-dir final_execution\task_f --target mos --seed 42
```

These commands reproduce the included pilot analysis workflow from its CSV inputs. They write to the existing recorded output locations, so copy or change `--out-dir` values if you want to preserve the committed run artifacts. The exact historical commands and configurations are recorded in each task folder.

The full extraction/evaluation scripts under `final_execution/task_g/` contain paths tied to the original local corpus location and are execution records, not drop-in commands for another computer. To reproduce Task G, obtain the corpus, update the metadata/audio root and output paths in `extract_full_partitions.py` and the evaluation configuration for your local environment, verify the corpus metadata paths, then run from `nisqa_research_starter`:

```powershell
python final_execution\task_g\extract_full_partitions.py
python final_execution\task_g\evaluate_frozen_svr.py
```

The evaluation script uses the already extracted task-G feature tables. Check `extraction_config.json`, `final_test_protocol.json`, and the per-run command/log files before attempting a reproduction. Do not interpret these evaluation runs as speaker-independent: the corpus metadata available here had no verified speaker/source group identifier.

## Reproducibility and limitations

- The pilot comparisons use a small, repeatedly used 500/150 split and do not represent an untouched test evaluation.
- No documented row-level speaker/source identifier was available for proving group independence. Do not claim unseen-speaker or unseen-source performance.
- Test-set descriptive MOS information was examined during setup before protocol freeze, so the official evaluation was not fully blind.
- Official test scores are specific to FOR, LIVETALK, and P501. Their domains and conditions differ; they should not be pooled or generalized indiscriminately.
- Only the all-feature SVR was evaluated on the official tests. The pilot subset ranking does not establish how reduced models perform there.
- Feature rankings and attribution scores can be unstable when predictors are correlated; statistical association and XAI attribution do not imply causation.
- Exact reproduction depends on matching the NISQA release, audio files, Python/library versions, and the configured local paths. The run records and JSON configurations are retained under `final_execution/`.
- Consult each corpus component’s documentation for access and use terms. In particular, the execution audit records noncommercial-use restrictions for TEST_FOR and P501.

## Future improvements

The following are proposals, not completed experiments:

- Obtain valid speaker/source identifiers and use grouped development splits.
- Evaluate feature subsets with a newly reserved, untouched test set and a frozen comparison protocol.
- Add repeated or cross-validated development estimates and uncertainty intervals.
- Study domain adaptation or domain-specific calibration for real conversational speech.
- Test feature stability and model performance across additional datasets and recording conditions.

## References and data citations

1. Mittag, G., Naderijalal, M., Cheuka, A., Chakraborty, R., and Möller, S. “NISQA: A Deep CNN-Self-Attention Model for Multidimensional Speech Quality Prediction with Crowdsourced Datasets.” *Interspeech 2021*. [ISCA Archive](https://www.isca-archive.org/interspeech_2021/mittag21_interspeech.html).
2. Mittag, G. et al. *NISQA Corpus*. TU Berlin DepositOnce, DOI: [10.14279/depositonce-11807.5](https://doi.org/10.14279/depositonce-11807.5). Cite the corpus release and its included source-dataset documentation when using the data.
3. Reddy, C. K. A. et al. “A Deep Learning Based Noise Suppression Approach to Improve the Intelligibility of the Speech Communication.” *ICASSP 2021*. [IEEE Xplore](https://doi.org/10.1109/ICASSP39728.2021.9413524).
4. Reddy, C. K. A. et al. “DNSMOS P.835: A Non-Intrusive Perceptual Objective Speech Quality Metric to Evaluate Noise Suppressors.” *ICASSP 2022*. [IEEE Xplore](https://doi.org/10.1109/ICASSP43922.2022.9746482).

For academic reuse, cite the NISQA method and corpus, and follow the attribution and terms specified in each downloaded corpus component.
