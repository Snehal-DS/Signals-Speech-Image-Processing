# Execution Status Audit

Audit date: 2026-12-08 (Asia/Seoul)
Scope: `speech_quality_analysis` and its parent `speech_quality_project`. No analysis was rerun and no existing result was changed. This report is the only new artifact.

## Executive status

| Work item | Status | Finding |
|---|---|---|
| Task B — dataset audit (pilot tables) | COMPLETED | Pilot audit is consistent with the 500/150 tables. Sample/path overlap is zero; speaker/source independence remains UNVERIFIED. |
| Task C — EDA/statistical screening | COMPLETED | Pilot diagnostic CSVs and six figures are in `final_execution/task_c/`; numeric and schema checks passed. |
| Task D — baseline regression | COMPLETED | Five pilot model metrics/predictions and saved model pipelines are in `final_execution/task_d/`; exit code 0. |
| Task E — XAI/permutation/SHAP | COMPLETED | All-74 training-only ranking and SHAP figure are in `final_execution/task_e/`; row-wise internal split limitation is recorded. |
| Task F — feature-subset experiments | COMPLETED | 30 pilot subset/model runs and exact ranks are in `final_execution/task_f/`; full-feature SVR remained best by pilot MAE. |
| Task G — full extraction/preflight/final test | COMPLETED WITH LIMITATIONS | Full simulated train/validation and three available official test tables were extracted, preflighted, then scored using the frozen all-feature SVR. Group independence remains UNVERIFIED; test MOS descriptives were inspected before protocol freeze, so this was not fully blind. |
| Speaker/source independence | UNVERIFIED | Official metadata lacks row-level speaker/recording IDs. Exact sample/path/reference overlaps were checked; they cannot prove speaker separation. |
| Python dependencies | COMPLETED | Python 3.13.7, core libraries, librosa 1.0.0 and SHAP 0.50.0 were available. Workspace temp/Numba cache paths were needed for extraction. |

## Scope inspected

This status note records the project audit sequence. The release includes the analysis scripts, development feature tables, completed execution records, and supplemental guidance described in the repository documentation.

## Task-by-task verification

### Task B — dataset audit

**Status: completed for the pilot tables; source grouping remains unverified.**

Existing files:

- `analysis_results/audit/audit_report.txt`
- `analysis_results/audit/audit_summary.json`
- `analysis_results/audit/feature_integrity.csv`

Verified contents:

- Train: 500 rows × 77 columns; validation: 150 × 77; 74 numeric acoustic features and `sample_id`, `audio_path`, `mos`.
- No missing cells, nonnumeric feature conversions, infinite feature values, exact duplicate rows, or zero-variance features.
- Sample ID overlap = 0; normalized audio path overlap = 0; basename overlap = 0.
- MOS range is 1–5 in both partitions. Train mean 3.0325, SD 1.0725; validation mean 3.0629, SD 1.1572.
- The report explicitly says source/speaker independence is not established. `sample_id` tokens are not a verified group field.

The audit checks the pilot feature tables; it does not verify the full official source dataset or identify group membership.

### Task C — EDA/statistical screening

**Status: incomplete as defined by the starter.**

`development_results/stage_a_statistical_screen.csv` is an older pilot artifact with 74 rows and columns `feature`, F statistic, p, BH q, and mutual information. There is no `statistical_rank`, Pearson/Spearman table, correlation-pair table, VIF table, missingness summary, Task C figure directory, or Task C run note. The specified `analysis_results/eda_statistics/` directory is absent.

The Stage A CSV has 45/74 features with BH q < 0.05. This does not contradict the recorded 40 Stage A candidates: the parent extractor separately applies its top-40 selection rule after statistical ranking. These are different counts and must remain described separately.

### Task D — baseline regression

**Status: incomplete as defined by the starter.**

Existing `development_results/validation_metrics.csv` contains five earlier experiments: Random Forest on all features and three 20-feature sets, plus SVR on the combined 20-feature set. It does not provide Linear Regression, Ridge, Gradient Boosting, the Task D model artifacts, or `analysis_results/baselines/` outputs. Thus it is useful prior pilot evidence but not completion of the requested Task D script.

The saved 150-row prediction table was independently used to recompute all five metrics. Values match the saved metrics to rounding:

| Existing pilot experiment | Features | MAE | RMSE | R² | PLCC | SRCC |
|---|---:|---:|---:|---:|---:|---:|
| RF, all features | 74 | 0.733542 | 0.885837 | 0.410052 | 0.646871 | 0.652888 |
| RF, combined Stage A+B | 20 | 0.759115 | 0.922339 | 0.360430 | 0.607214 | 0.609632 |
| RF, Stage A statistical | 20 | 0.762548 | 0.932273 | 0.346580 | 0.595738 | 0.587027 |
| RF, Stage B XAI | 20 | 0.765276 | 0.928920 | 0.351270 | 0.599136 | 0.598574 |
| SVR, combined Stage A+B | 20 | 0.789565 | 0.977561 | 0.281553 | 0.573575 | 0.583955 |

The all-feature RF is best among these existing pilot comparisons. All are validation results on 150 pilot rows, not final generalization or test results.

### Task E — XAI/permutation/SHAP ranking

**Status: incomplete as defined by the starter.**

`development_results/stage_b_xai_ranking.csv` has 40 unique features (the Stage A-selected candidates), with permutation mean/SD and mean absolute SHAP. It is the older two-stage pilot analysis, not a ranking of all 74 acoustic features. `analysis_results/xai/` is absent, including the expected run notes and Task E output. The newer Task E script is capable of permutation, tree impurity and SHAP ranking on all numeric features, but no run result exists. Since no verified grouping column is present, its default internal split would be row-wise and must be labelled as such if used.

### Task F — feature-subset experiments

**Status: incomplete as defined by the starter.**

Existing metrics compare all features and three 20-feature RF subsets, plus one combined subset with SVR. The existing predictions contain 150 rows and match the saved metrics. The feature-selection definitions are reflected in experiment labels, but no exact per-run selected-feature membership table exists. The 25%, 50%, 75% sweeps for statistical, XAI and combined ranks across RF, Ridge and SVR are absent. `analysis_results/feature_subsets/` does not exist.

### Output integrity and cross-copy checks

Both PNG files in `development_results/` decode as valid PNGs: 2200×1100 (`feature_strategy_mae.png`) and 1320×1320 (`best_model_mos_scatter.png`). The pilot predictions contain 150 nonmissing observed MOS values and recomputed metrics agree with the saved metrics. Counts and feature schema agree between the feature CSVs, run summary, audit and metrics.

SHA-256 comparison shows all nine shared files (train/validation features, metrics, predictions, run summary, Stage A/B CSVs, and two PNGs) are byte-identical between `speech_quality_analysis/development_results/` and parent . They are duplicate copies of one pilot run and should not be counted as independent corroboration.

The run summary describes limits of 500 train and 150 validation clips and seed 42, consistent with the CSV row counts. It records absolute source paths from another machine; these paths cannot be resolved in the current workspace.

## Full-data inputs and environment

At the initial audit, no official audio or metadata had been located inside the workspace, so the configured D: path was treated as unavailable. A later directed check found the corpus at `<LOCAL_NISQA_CORPUS_PATH>`; the initial conclusion was superseded. The pilot feature CSVs reference audio under that corpus path.

The original extraction script documents `filepath_deg` as the degraded audio field and `mos` as target, but `SPEAKER_COL` is `None`. It configures only simulated train and validation metadata (`NISQA_TRAIN_SIM_file.csv`, `NISQA_VAL_SIM_file.csv`), caps them at 500/150, and defines no test metadata path/partition. Thus it does not establish the official full partition plan or a documented speaker/source grouping field. Sample ID patterns must not be used to manufacture grouping labels.

Environment checked without installing anything:

- Python 3.13.7 at `C:\Program Files\Python313\python.exe`
- pandas 2.3.2, NumPy 2.3.2, SciPy 1.16.1, scikit-learn 1.8.0, Matplotlib 3.10.5, seaborn 0.13.2, statsmodels 0.15.0
- SHAP 0.50.0 imports successfully
- The declared core packages and optional SHAP are therefore currently available. No package installation or upgrade is indicated.

## Is Task G feasible now?

**The initial audit marked Task G blocked, but this was superseded after the official corpus was found on D:.** The simulated development partitions and three available test partitions were extracted in full, preflighted, and scored with a model frozen from the prior pilot development comparison. Task G is completed for this explicit scope. Speaker/source independence remains unverified because no row-level group identifier is present.

## Exact next execution steps

Historical next-step plan from the earlier audit; Tasks C–F and the defined Task G scope have since been completed under `final_execution/`. The notes below document that plan but are superseded by the current report and status addendum at the end of this file.

1. **Task C — training-only EDA/statistics** (no existing Task C outputs to protect):

   ```powershell
   Set-Location "<LOCAL_PROJECT_PATH>\speech_quality_analysis"
   python scripts/02_eda_statistics.py --data-dir development_results --out-dir final_execution/analysis_results/eda_statistics
   ```

2. **Task D — baseline model family** (the existing five pilot comparisons are not this full baseline set):

   ```powershell
   python scripts/03_baseline_models.py --data-dir development_results --out-dir final_execution/analysis_results/baselines
   ```

3. **Task E — all-feature XAI** (no verified group field exists; script will use row-wise random internal split):

   ```powershell
   python scripts/04_xai_all_features.py --data-dir development_results --out-dir final_execution/analysis_results/xai
   ```

   Inspect `xai_run_notes.txt`; specifically preserve its group limitation and SHAP status.

4. **Task F — subset sweep**, only after C and E succeed:

   ```powershell
   python scripts/05_feature_subset_experiments.py --data-dir development_results --stat-file final_execution/analysis_results/eda_statistics/stage_c_statistical_ranking.csv --xai-file final_execution/analysis_results/xai/stage_e_xai_ranking_all_features.csv --out-dir final_execution/analysis_results/feature_subsets
   ```

   Confirm the ranking file records exact feature membership and review all matched model/strategy rows before using metrics.

5. **Unblock Task G inputs:** make the official NISQA corpus available in a known location, including original audio and official metadata for each intended partition. Identify and cite the meaning of any speaker/source/session/recording group field from official documentation/metadata. Confirm whether an official test partition is supplied and which domains (simulated/live) it represents. Do not infer test or group fields from filenames.

6. **Only after input inspection:** create a separate, documented full-extraction entry point/configuration that references verified metadata and paths, covers only confirmed official partitions, uses the exact validated feature definitions, and writes to `final_execution/full_features/` (not existing output paths). Log missing/ambiguous audio rows rather than silently substituting basename matches. Record partition counts and extraction failures.

7. **After extraction:** run preflight to a fresh path, for example:

   ```powershell
   python scripts/06_full_data_preflight.py --data-dir final_execution/full_features --out-dir final_execution/analysis_results/full_data_preflight
   ```

   Review sample and verified group overlap plus exact schema alignment. Then freeze model, feature strategy, preprocessing and evaluation protocol using development data. Write/run the final test evaluator only after that protocol is fixed, and evaluate the untouched official test set once. Keep live-domain performance separate if that is a distinct official partition.

## Methodological risks

- **Speaker/source leakage:** zero sample-ID and path overlap does not show that clips from the same speaker, book, recording or original source are separated. No documented group ID is currently available in the workspace. Avoid unseen-speaker/source generalization claims until verified group-level overlap is checked.
- **Pilot scope:** 500/150 clips are sampled pilot subsets. Existing validation scores are preliminary and do not characterize full-corpus performance.
- **Validation reuse:** the same small validation partition appears in repeated pilot comparisons. It is development evidence, not an untouched final test.
- **Feature selection and correlated features:** statistical association and model importance are not causal. Correlated acoustic predictors can redistribute or mask importance.
- **Run provenance:** existing run summaries retain machine-specific absolute data paths; these are provenance clues, not evidence that original files remain accessible.
- **Task F comparison scope:** the older pilot tests only five experiments and has no selected-feature membership artifact; conclusions about the full subset grid are unsupported until the starter Task F script runs.

## Latest verified state — 2026-12-08

This section supersedes the historical status and next-step notes above where they conflict. The consolidated execution record is `final_execution/EXECUTION_REPORT.md`.

### Status register

| Requirement | Status | Verified state |
|---|---|---|
| Task B | COMPLETED | Pilot dataset audit for 500 train / 150 validation rows; group independence is unverified. |
| Task C | COMPLETED | EDA/statistical ranking, correlation, VIF and six figures; exit code 0. |
| Task D | COMPLETED | Five baselines, metrics, predictions and saved pipelines; exit code 0. |
| Task E | COMPLETED | All 74 features ranked with permutation/tree importance and SHAP; external validation excluded; exit code 0. |
| Task F | COMPLETED | Thirty subset/model runs with exact feature ranks; exit code 0. |
| Task G | COMPLETED WITH LIMITATIONS | 10,000 SIM train, 2,500 SIM validation, and 240 FOR / 232 LIVETALK / 240 P501 test clips extracted; each test preflighted; frozen all-feature SVR scored separately per official test set. |
| Task G test-set source/speaker independence | UNVERIFIED | No row-level speaker/source-recording ID column exists in the inspected metadata. Exact degraded/reference filename overlaps are zero, but this cannot prove speaker independence. |
| NISQA_TEST_NSC | NOT ATTEMPTED | Corpus README says it was removed from the distribution. |
| NISQA_TRAIN_LIVE / NISQA_VAL_LIVE | NOT ATTEMPTED | These alternative live development partitions were not part of the frozen simulated-domain development protocol. |
| Task G remaining input blocker | NONE for the performed scope | Official audio/metadata were present on D: and every selected degraded path resolved. Speaker-level claims remain unresolved rather than blocking clip-level scoring. |

No research task is currently marked BLOCKED within this performed scope. The unresolved speaker/source independence requirement is explicitly UNVERIFIED.

### Task G files and commands

Official extracted tables are under `final_execution/task_g/full_features/`. Extraction used a new execution copy of the existing extractor, retained its 74-feature definitions, used exact metadata paths, and set full limits. It completed with exit code 0 and 0 failed rows. The extraction script, generator, configuration, command and logs are kept under `final_execution/task_g/`.

The supplied `06_full_data_preflight.py` completed with exit code 0 separately for each test table. Every report shows 74 aligned features and zero sample-ID overlap between train, validation and that test table; each reports group overlap as NOT VERIFIED.

The selected model/protocol was recorded before test scoring: median imputation, standard scaling, RBF SVR (`C=10`, `epsilon=0.1`, `gamma=scale`), all 74 features, fit on the 12,500 full SIM train+validation examples. Test datasets were scored separately once. Test metadata examples, MOS presence/ranges and descriptives were inspected during extraction/preflight before the protocol file was frozen, but no test predictions/performance scores informed selection. Therefore, this is not a fully blind one-shot evaluation. The successful final evaluator command exited 0:

```powershell
python final_execution\task_g\evaluate_frozen_svr.py
```

One earlier evaluator attempt exited 1 before loading/scoring test labels due to an import-path error. Its error log and status were preserved in `final_execution/task_g/final_test_evaluation/attempt1/`; the corrected run is recorded beside it. The successful scores are MAE/RMSE/R²/PLCC/SRCC:

- `NISQA_TEST_FOR` (240): 0.684121 / 0.872539 / -0.015003 / 0.433357 / 0.391718.
- `NISQA_TEST_LIVETALK` (232): 0.809654 / 1.012246 / -0.162485 / 0.327546 / 0.297312.
- `NISQA_TEST_P501` (240): 0.779994 / 0.989636 / 0.055086 / 0.521488 / 0.515831.

Saved predictions reproduce the metrics. These are dataset-specific official test results for the frozen all-feature model. They do not establish speaker-independent generalization. The pilot all-feature SVR MAE was 0.705229; the best reduced pilot subset MAE was 0.716169. Feature reduction did not improve pilot MAE, and the reduced subset was not evaluated on these already-scored official test datasets.

### Article implications

Report the old 500/150 results as pilot/development findings, not final evaluation. The three official test results may be reported separately with clip counts, corpus/language/domain descriptions, 74 features, full SIM development-fit size and frozen SVR configuration. Do not claim speaker independence, unseen-speaker generalization, or that feature reduction improves accuracy. The current evidence does not support the proposed accuracy benefit from feature selection; a new untouched test set would be required to test reduced features after seeing the current official test results. Update Methods partition/extraction details, Results pilot tables/figures and a separate official test table, and Discussion/Limitations/Conclusion to address the weak external R² values and unresolved group linkage. Follow the corpus readmes' noncommercial restrictions for TEST_FOR and P501.
