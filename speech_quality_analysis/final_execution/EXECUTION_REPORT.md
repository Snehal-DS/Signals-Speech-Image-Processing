# Tasks C–F Execution Report

Date: 2026-12-08 (Asia/Seoul)

## Scope and input confirmation

This report was first written after completing pilot Tasks C–F, when Task G had not been attempted. A later inspection found the official NISQA corpus on the configured D: drive; the Task G addendum below records the subsequent full extraction, preflight checks and frozen-model test evaluation. Original scripts, pilot tables, audit files and earlier outputs were preserved; all new artifacts are under `final_execution/`.

All four scripts read the same files:

- `development_results/train_features.csv`: 500 rows, 77 columns.
- `development_results/validation_features.csv`: 150 rows, 77 columns.
- Target: continuous `mos`; range 1–5 in both tables.
- Acoustic predictors: 74 numeric features, in matching schemas. Feature missingness is zero in both tables.
- Validation sample IDs are unique and the produced Task D/F validation rows correspond to these same 150 records.

Scripts 02–05 accepted the inspected CLI arguments, including `--out-dir`; no temporary script copies or methodology edits were required. Task C ranks features from training only and uses validation MOS only for descriptive plots; Task E uses training rows only for its internal split/ranking. Task D/F fit models on the 500 training rows and score on the 150 pilot validation rows. All model imputers and applicable scalers are fitted inside pipelines on training data only. Task F receives only the Task C training ranking and Task E training-only XAI ranking; validation target is used only to compute evaluation metrics.

## Task results

### Task C — EDA and statistical screening

**Status: completed.** Command (from the starter directory):

```powershell
python scripts\02_eda_statistics.py --data-dir development_results --train-file train_features.csv --validation-file validation_features.csv --out-dir final_execution/task_c --target mos --seed 42
```

Outputs in `final_execution/task_c/`:

- `stage_c_statistical_ranking.csv` — 74 unique features, 15 columns; complete finite statistics/ranks and no missing values.
- `feature_variance.csv`, `missingness_summary.csv`, `high_correlation_pairs.csv` (17 pairs at |r| ≥ 0.90), `feature_vif.csv` (74 rows; 29 VIF values > 10; no infinite VIFs).
- Six valid PNGs under `figures/`: MOS distribution, feature distributions, correlation heatmap, missingness, variance and feature-vs-MOS scatterplots.
- `command.txt`, `config.json`, `run.log`, `status.txt`.

Top composite statistical features were `mfcc_09_std`, `spectral_rolloff85_std`, `delta_mfcc_02_std`, `delta_mfcc_10_std` and `spectral_bandwidth_std`. Correlations/VIF are diagnostics; no automatic feature deletion was performed. The script completed without warnings or errors in its captured log.

### Task D — regression baselines

**Status: completed.** Command:

```powershell
python scripts\03_baseline_models.py --data-dir development_results --train-file train_features.csv --validation-file validation_features.csv --out-dir final_execution/task_d --target mos --seed 42
```

Outputs in `final_execution/task_d/`: `baseline_validation_metrics.csv`, `baseline_validation_predictions.csv`, five fitted pipelines in `models/`, and command/config/log/status records. Predictions have 150 rows; observed MOS matches the pilot validation table exactly. CSV metric values are finite and complete.

| Model | MAE | RMSE | R² | PLCC | SRCC |
|---|---:|---:|---:|---:|---:|
| SVR RBF | 0.705229 | 0.862176 | 0.441146 | 0.668798 | 0.674618 |
| Ridge | 0.728707 | 0.877840 | 0.420655 | 0.660061 | 0.664044 |
| Random Forest | 0.732735 | 0.882857 | 0.414014 | 0.650166 | 0.657814 |
| Linear Regression | 0.733714 | 0.897542 | 0.394357 | 0.652953 | 0.660442 |
| Gradient Boosting | 0.735947 | 0.901417 | 0.389117 | 0.631912 | 0.630223 |

SVR had the lowest MAE among these five pilot baselines. These scores are on the repeatedly inspected pilot validation partition.

### Task E — all-feature XAI

**Status: completed, including SHAP.** Command:

```powershell
python scripts\04_xai_all_features.py --data-dir development_results --train-file train_features.csv --out-dir final_execution/task_e --target mos --seed 42 --max-explain 200
```

Outputs in `final_execution/task_e/`: `stage_e_xai_ranking_all_features.csv`, `xai_run_notes.txt`, valid `shap_summary.png`, and command/config/log/status records. Ranking has all 74 unique features and finite permutation means/SDs, tree impurity values, SHAP values and ranks; no missing values.

Settings/results: Random Forest with 400 trees and `min_samples_leaf=2`; seed 42; row-wise 75/25 internal split of the 500 training rows (375 fit, 125 holdout); permutation importance on the internal holdout with 15 repeats; SHAP ran on all 125 holdout rows (the requested cap was 200). Top permutation features were `mfcc_09_std` (0.032835), `spectral_bandwidth_std` (0.024475), `spectral_rolloff85_std` (0.015390), `spectral_centroid_std` (0.011062), and `mfcc_11_std` (0.009294). External validation labels were not used. No documented grouping field exists, so this is not group-aware.

### Task F — feature-subset experiments

**Status: completed.** Command (run after C and E):

```powershell
python scripts\05_feature_subset_experiments.py --data-dir development_results --train-file train_features.csv --validation-file validation_features.csv --stat-file final_execution/task_c/stage_c_statistical_ranking.csv --xai-file final_execution/task_e/stage_e_xai_ranking_all_features.csv --out-dir final_execution/task_f --target mos --seed 42
```

Outputs in `final_execution/task_f/`: `feature_rankings_for_subset_experiments.csv` (74 exact feature rows and ranks), `feature_subset_validation_metrics.csv` (30 runs), `feature_subset_validation_predictions.csv` (4,500 rows; 150 per run), and command/config/log/status records. All numeric cells are finite and complete. Every prediction sample ID belongs to the pilot validation table and observed MOS matches exactly.

The 30 runs cover all 74 features plus 25%, 50%, 75% statistical, XAI and combined subsets, each with Random Forest, Ridge and RBF-SVR. The implementation uses `ceil(fraction × 74)`, giving 19, 37 and 56 features. Combined rank is the mean of statistical rank and descending permutation-importance rank. Full 74-feature SVR was best overall (MAE 0.705229, RMSE 0.862176, R² 0.441146). Best reduced result was XAI top 75% with SVR (56 features; MAE 0.716169, RMSE 0.883164, R² 0.413607). Reduced subsets did not beat the all-feature SVR on MAE, so these results do not show an accuracy improvement from feature reduction.

## Validation performed

- All four commands exited with code 0; exact commands, console logs and timestamps are recorded in each task folder.
- Every expected output exists and is non-empty. Task C's six figures and Task E's SHAP image decode as PNGs; Task D model files were saved.
- CSV schemas, row counts, feature coverage, missing values and numeric finiteness were checked. Task C and E each rank 74 unique features. Task D predictions match all 150 validation MOS values/IDs. Task F has 30 metric rows and 150 predictions per combination; its observed MOS aligns with the input validation table.
- C/E ranking sources contain training data only. D/F model fit and preprocessing use training rows; validation labels are used only for metric evaluation. No fitting or feature-ranking operation was performed on validation targets.
- No runtime warnings or failures appeared in the captured run logs. There are no separate error-log files because all processes exited successfully.

## Configurations and output map

Each task folder also contains `config.json`, `command.txt`, `run.log` and `status.txt`.

- `final_execution/task_c/` — statistical tables and `figures/`.
- `final_execution/task_d/` — baseline tables and `models/`.
- `final_execution/task_e/` — XAI ranking, run notes and SHAP figure.
- `final_execution/task_f/` — feature ranks, metrics and predictions.
- `final_execution/README.md` — brief output guide.

## Unresolved limitations

These remain 500/150 pilot-subset results, not full-corpus evaluation, speaker-independent validation, generalization evidence, or final test performance. Source/speaker grouping was not verified; Task E's internal split is row-wise, and clips from related speakers/sources may cross partitions. The same small external validation set supports D/F development comparisons and must not be described as an untouched test. Correlated predictors can redistribute permutation/SHAP importance; statistical association and model attribution do not establish causality. At the time this first report was written, Task G had not been attempted; see the consolidated Task G update below.

## Consolidated status update — Task G

### Final status

| Task | Final status | Scope |
|---|---|---|
| B | COMPLETED | Pilot-table row, path, schema and numeric audit. Speaker/source independence remains UNVERIFIED. |
| C | COMPLETED | Pilot EDA and statistical screening; command/config/log/status in `task_c/`. |
| D | COMPLETED | Five pilot regression baselines; command/config/log/status and fitted pipelines in `task_d/`. |
| E | COMPLETED | All-74 pilot-training XAI ranking with SHAP; row-wise internal split. |
| F | COMPLETED | Thirty pilot subset/model comparisons; full-feature SVR remains best by MAE. |
| G | COMPLETED WITH LIMITATIONS | Full official simulated train/validation and three available test partitions extracted; preflight passed; a frozen full-feature SVR was scored separately on each test partition. Speaker independence remains UNVERIFIED. |

### Official inputs and extraction

The data were found at `<LOCAL_NISQA_CORPUS_PATH>`. Its corpus README identifies the official simulated train/validation sets, three available test sets, and states that `NISQA_TEST_NSC` was removed. The metadata and exact degraded-audio paths were inspected. Every selected metadata row had a present `filepath_deg` file and nonmissing `mos`; extraction used direct metadata paths only, with no basename fallback.

Full partitions extracted to `final_execution/task_g/full_features/`:

| Partition | Rows | Acoustic features |
|---|---:|---:|
| NISQA_TRAIN_SIM | 10,000 | 74 |
| NISQA_VAL_SIM | 2,500 | 74 |
| NISQA_TEST_FOR | 240 | 74 |
| NISQA_TEST_LIVETALK | 232 | 74 |
| NISQA_TEST_P501 | 240 | 74 |

All feature tables have unique sample IDs, no missing or infinite values, complete MOS, and consistent 74-feature schemas. The extraction process exited 0 with no failed rows. Official distortion metadata have expected missing entries in optional condition-specific fields; those metadata were not used as predictors.

The Task G execution copy was generated from the original `src/feature_extraction_and_baseline.py` and changes only the corpus paths, extraction limits/output path, and main routine to extract the verified partitions without running a pilot model search. Feature extraction itself retains the original settings: mono, 16 kHz, NFFT 2048, hop 512, 13 MFCCs, and the same 74 features. Exact configuration and original source hash are in `task_g/extraction_config.json`. Writable workspace paths for Python temp and Numba caches were set after the default cache location stalled; this did not change features or modeling.

Exact extraction command from the starter directory:

```powershell
$env:TEMP="<LOCAL_PROJECT_PATH>\speech_quality_analysis\final_execution\task_g\tmp"
$env:TMP=$env:TEMP
$env:NUMBA_CACHE_DIR="<LOCAL_PROJECT_PATH>\speech_quality_analysis\final_execution\task_g\numbacache"
python -u final_execution\task_g\extract_full_partitions.py
```

Exit code: **0**. Log/status: `task_g/extraction_run.log`, `task_g/extraction_status.txt`. The execution-copy generator and script are retained as `task_g/create_execution_copy.py` and `task_g/extract_full_partitions.py`.

### Metadata, leakage and preflight checks

The official per-file metadata contain `filepath_deg`, MOS and, for some datasets, a broad `source` dataset label. They do not contain explicit speaker, talker, source-recording, or recording-ID columns. Dataset readmes document approximate speaker counts, but there is no row-level speaker mapping in these metadata. `source` denotes a corpus/source-dataset category and is not a speaker ID.

Pairwise comparison found zero exact overlap of `filepath_deg`, `filename_deg`, `filepath_ref`, or `filename_ref` between each inspected partition pair. SIM train/validation share three broad `source` labels (AusTalk, DNS, UKIRE), which is evidence that source categories overlap, not proof of same-speaker overlap or separation. Sample-ID overlap was zero in each supplied preflight. Thus clip/path independence is supported, but speaker/source-level independence is UNVERIFIED. No speaker-independent claim is supported.

The supplied preflight script exited 0 separately for all three test sets:

```powershell
python scripts\06_full_data_preflight.py --data-dir final_execution/task_g/full_features --train-file train_features.csv --validation-file validation_features.csv --test-file test_for_features.csv --out-dir final_execution/task_g/preflight_test_for --target mos
python scripts\06_full_data_preflight.py --data-dir final_execution/task_g/full_features --train-file train_features.csv --validation-file validation_features.csv --test-file test_livetalk_features.csv --out-dir final_execution/task_g/preflight_test_livetalk --target mos
python scripts\06_full_data_preflight.py --data-dir final_execution/task_g/full_features --train-file train_features.csv --validation-file validation_features.csv --test-file test_p501_features.csv --out-dir final_execution/task_g/preflight_test_p501 --target mos
```

Each report confirms aligned 74-feature schemas and zero sample-ID overlap across train, validation and that test partition; each also records group overlap as **NOT VERIFIED**. Reports and per-command logs/statuses are in the corresponding `preflight_test_*` folders.

### Frozen final test protocol and results

Before accessing test metrics, the protocol was recorded in `task_g/final_test_protocol.json`: refit the model selected in the pilot comparison as best by MAE—RBF SVR with all 74 features, C=10, epsilon=0.1, gamma=`scale`—on all 12,500 official simulated train+validation examples, with median imputation and standard scaling fitted only on those development data. Then score each official test set once and separately. No test-set model/subset selection or tuning was performed. The official live train/validation datasets were not mixed into the simulated-domain development fit; they are separate domains. The removed NSC set was unavailable.

**Test-label access limitation:** before the protocol file was written, metadata/schema inspection and the supplied preflight displayed test MOS fields, example rows, ranges and missingness. No model predictions or test performance metrics were computed or used for model/subset selection before protocol freeze. Therefore, the performance comparison was post-freeze, but the test labels were not strictly hidden/blind throughout setup. Disclose this if calling these official held-out test results; do not call the evaluation a fully untouched one-shot blind test.

The test evaluator had one initial attempt that exited **1** before fitting or reading test scores because its nested script could not import `scripts.common`; this is preserved in `task_g/final_test_evaluation/attempt1/`. After correcting the local import path, the exact successful command exited **0**:

```powershell
python final_execution\task_g\evaluate_frozen_svr.py
```

Predictions, fitted model, metrics, command, log and status are in `task_g/final_test_evaluation/`. Metrics were recomputed from saved predictions and match:

| Official test dataset | Clips | MAE | RMSE | R² | PLCC | SRCC |
|---|---:|---:|---:|---:|---:|---:|
| NISQA_TEST_FOR | 240 | 0.684121 | 0.872539 | -0.015003 | 0.433357 | 0.391718 |
| NISQA_TEST_LIVETALK | 232 | 0.809654 | 1.012246 | -0.162485 | 0.327546 | 0.297312 |
| NISQA_TEST_P501 | 240 | 0.779994 | 0.989636 | 0.055086 | 0.521488 | 0.515831 |

These are held-out official **dataset-level** test results from the frozen all-feature model, reported separately because the sources, conditions and languages differ. TEST_FOR is Australian English, TEST_LIVETALK German, and TEST_P501 British English according to their corpus readmes. The results do not establish speaker-independent generalization; the metadata lacks explicit speaker IDs and the test sets are small. The poor/near-zero R² values in these external sets indicate weak explained variance despite the observed error/correlation values. Do not pool them or call them a common-domain test score.

### Research submission implications

- The earlier 500/150 pilot results remain reportable as **preliminary pilot/development findings**. Report the all-feature pilot SVR MAE 0.705229 and best reduced-subset pilot MAE 0.716169 with the explicit split sizes and validation caveat.
- The official metrics above may be reported as dataset-specific official test results for the frozen all-feature SVR, with disclosure that test MOS was inspected descriptively during preflight before protocol freeze. Add a separate table and state the full development fit size (12,500), test clip counts, feature count and preprocessing. The results are not a blind one-shot evaluation or speaker-independent evidence.
- The proposed feature-reduction accuracy hypothesis is **not supported by the pilot comparison**: all features beat the best reduced subset on pilot MAE. The Task G evaluation scored only the frozen all-feature SVR, so it does not independently test reduced-feature performance on the official test sets. Do not claim final test confirmation of feature reduction.
- Avoid claims of unseen-speaker or unseen-source generalization, speaker independence, causal feature effects, or broad real-world generalization. Avoid treating the old pilot validation as test data. Do not use these already-inspected test results to choose a new subset/model; a new untouched test set is required for another confirmatory comparison.
- Update the Methods dataset/partition and feature-extraction descriptions; the Results baseline/subset table and figures (label pilot outputs as pilot) and add the three-row official test table; update Discussion/Limitations and Conclusion claims to reflect mixed/weak external R² and unresolved speaker grouping. If retaining the feature-reduction hypothesis, describe it as not established by current results and specify a new independent evaluation requirement.
- Respect the corpus readmes' noncommercial-use terms for TEST_FOR and TEST_P501 and cite the NISQA corpus and source datasets as required by their documentation.

Task G extraction/preflight/test scoring are now completed within this defined simulated-development/three-test scope. Speaker/source independence remains **UNVERIFIED**, and no additional Task G test metric is authorized from these already-inspected tests without a new untouched test set.
