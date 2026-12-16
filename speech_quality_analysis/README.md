# NISQA Research Starter Pack — Tasks B to G

This package is a **pilot-analysis starter kit** based on the file structure described in your results report:

- `train_features.csv`: `sample_id`, `audio_path`, `mos`, plus numeric acoustic features
- `validation_features.csv`: same schema as train
- 74 numeric acoustic feature columns in the reported pilot
- MOS is treated as a continuous target, so the scripts use **regression** methods and metrics

The scripts do not assume that a `sample_id` prefix identifies a speaker or source recording. Source-level separation must be checked against the official NISQA metadata and a documented grouping field.

## 1. Folder layout

Put your existing pilot files here:

```text
NISQA_Research/
├── development_results/
│   ├── train_features.csv
│   ├── validation_features.csv
│   └── (your existing CSV, JSON and PNG pilot outputs)
├── scripts/                 # copy the scripts from this package here
├── analysis_results/        # generated outputs
└── requirements.txt
```

Keep your original audio data and original feature-extraction code in their existing locations. Do not overwrite the pilot outputs.

## 2. Setup in Windows / Anaconda

Open Anaconda Prompt or the VS Code terminal. Activate the same environment used for your previous successful run:

```bash
conda activate superclass
```

Move to your research project folder, then install the listed libraries:

```bash
pip install -r requirements.txt
```

If `shap` causes an installation problem, install the other packages first and run Tasks B–D. SHAP is optional in the code: Task E will still calculate permutation and tree impurity importance, and will clearly record if SHAP could not run.

Check that Python sees the environment you expect:

```bash
python --version
python -c "import pandas, sklearn, scipy, matplotlib; print('Core packages OK')"
```

## 3. Run order and commands

Run commands from the project root (the directory containing `development_results` and `scripts`). If your folder names differ, change the paths in the command. In Windows PowerShell, these commands work as written.

### Task B — dataset and leakage audit

```bash
python scripts/01_dataset_audit.py --data-dir development_results --out-dir analysis_results/audit
```

Main outputs:

- `analysis_results/audit/audit_report.txt`
- `analysis_results/audit/audit_summary.json`
- `analysis_results/audit/feature_integrity.csv`

This checks row-level sample overlap, exact/basename audio-path overlap, feature consistency, missing/infinite values, duplicate rows, MOS ranges and feature variance.

**Source/speaker overlap:** by default, the script explicitly reports that this is not verified. If you identify a documented grouping field that exists in both feature tables, rerun with its exact name, for example:

```bash
python scripts/01_dataset_audit.py --data-dir development_results --out-dir analysis_results/audit_grouped --group-col verified_source_id
```

Do not use `verified_source_id` literally unless that is the real column name. Do not treat a book ID, filename prefix, speaker ID or clip ID as interchangeable. Confirm what each field means in the official metadata first.

### Task C — EDA and statistical screening

```bash
python scripts/02_eda_statistics.py --data-dir development_results --out-dir analysis_results/eda_statistics
```

Main outputs:

- `stage_c_statistical_ranking.csv`
- `feature_variance.csv`
- `high_correlation_pairs.csv`
- `feature_vif.csv` (Variance Inflation Factor diagnostics)
- `missingness_summary.csv`
- Six figures in `figures/`

The ranking is calculated from the training data only. Validation MOS and missingness are shown for descriptive comparison, but validation labels are not used to rank features.

### Task D — baseline regression models

```bash
python scripts/03_baseline_models.py --data-dir development_results --out-dir analysis_results/baselines
```

Models: Linear Regression, Ridge, Random Forest, Gradient Boosting and RBF-SVR. The imputer and scaler (where needed) are fitted inside a pipeline using training data only.

Main outputs:

- `baseline_validation_metrics.csv`
- `baseline_validation_predictions.csv`
- saved model files in `models/`

The supplied hyperparameters are reasonable starting points, not a tuned final configuration. Do not choose the final model only because it has the best score on this repeatedly used pilot validation partition.

### Task E — XAI ranking across all features

```bash
python scripts/04_xai_all_features.py --data-dir development_results --out-dir analysis_results/xai
```

This uses an internal holdout split drawn from the training partition. It calculates permutation importance and tree impurity importance for **all numeric features**, and attempts SHAP TreeExplainer values. It does not use the external validation partition to create the XAI ranking.

If source/speaker grouping has been verified, pass the exact group column:

```bash
python scripts/04_xai_all_features.py --data-dir development_results --out-dir analysis_results/xai_grouped --group-col verified_source_id
```

The default script uses a row-wise random internal split. Use that default only if group IDs are unavailable and clearly document the limitation. A group-aware split is preferable when multiple clips can come from the same source or speaker.

Main outputs:

- `stage_e_xai_ranking_all_features.csv`
- `xai_run_notes.txt`
- `shap_summary.png` (if SHAP runs successfully)

### Task F — feature-subset experiments

Run this only after Tasks C and E have completed successfully:

```bash
python scripts/05_feature_subset_experiments.py --data-dir development_results --stat-file analysis_results/eda_statistics/stage_c_statistical_ranking.csv --xai-file analysis_results/xai/stage_e_xai_ranking_all_features.csv --out-dir analysis_results/feature_subsets
```

It compares:

- All features (100%)
- Statistical ranking: top 25%, 50%, 75%
- XAI ranking: top 25%, 50%, 75%
- Combined ranking: top 25%, 50%, 75%

Each subset is tested with Random Forest, Ridge and SVR using the same train/validation rows and preprocessing rules. The combined ranking is the average of the statistical rank and permutation-importance rank. This is a transparent pilot rule; it can be changed later, but define it before interpreting the final results.

Main outputs:

- `feature_rankings_for_subset_experiments.csv`
- `feature_subset_validation_metrics.csv`
- `feature_subset_validation_predictions.csv`

### Task G — full-data preflight and final evaluation

First, adapt your **original feature-extraction script** to extract the full official partitions and save aligned feature tables, for example:

```text
full_features/
├── train_features.csv
├── validation_features.csv
└── test_features.csv
```

Do not assume the test partition name or availability. Confirm the exact subsets and metadata supplied with your NISQA download. Keep simulated and live sets identified separately; do not silently mix them.

Once those three extracted tables exist, run:

```bash
python scripts/06_full_data_preflight.py --data-dir full_features --out-dir analysis_results/full_data_preflight
```

If a verified source/speaker grouping column exists in all three tables, pass `--group-col` with its exact name.

This preflight checks schema alignment and sample/group overlap. It **does not** extract audio, choose a model, or calculate final test metrics. The final test-evaluation script should be written only after the actual full-data metadata schema and split/grouping rules are confirmed. The test set must remain untouched until the model, feature strategy and evaluation protocol have been fixed using development data.

## 4. Concepts you need to understand

Read `docs/CONCEPTS_AND_DECISIONS.md` before interpreting the outputs. The essential ideas are:

1. **Regression:** MOS is numeric and continuous. Predicting MOS is regression, not class classification.
2. **Leakage:** Information from validation/test data must not influence feature selection, preprocessing fit, model tuning or XAI ranking.
3. **Grouped splitting:** If clips share a speaker/source, split by group to prevent related clips appearing in both partitions.
4. **EDA:** Understand target distributions, feature distributions, missing values, variance and feature relationships before modelling.
5. **Statistical screening:** F-regression, Pearson, Spearman and mutual information measure different forms of feature-target association. None proves causation or guarantees predictive value.
6. **Multicollinearity:** Highly correlated features contain overlapping information. This complicates coefficient interpretation and can divide importance across correlated predictors.
7. **XAI:** Permutation importance measures performance drop after shuffling a feature; impurity importance is a model-internal split measure; SHAP distributes model predictions across features. These are not interchangeable.
8. **Feature-subset testing:** Compare feature selection strategies under identical rows, model settings, preprocessing and metrics.
9. **Final test set:** Use it once after decisions are frozen. Repeated test-set inspection turns it into another validation set.

## 5. Important limitations of this starter pack

- It is written for the reported CSV schema, not for unseen versions of your original extraction code.
- It cannot determine what an undocumented sample-ID token means.
- It cannot prove speaker/source independence without a valid grouping identifier.
- The default internal split in Task E is row-wise unless you pass a verified group column.
- Task F uses the pilot train/validation split. Its scores are preliminary and should not be reported as final generalisation performance.
- Task G needs the original extraction script, official metadata and a confirmed full-data partition plan. This package intentionally does not invent those details.

## 6. Recommended reporting discipline

Record, for every run: date, code version, dataset partition, number of clips, features, target, random seed, group-splitting rule, model settings, and output folder. Keep the original pilot outputs unchanged. Report MAE and RMSE as error measures, R² as explained variance, and PLCC/SRCC as agreement/correlation measures. Do not describe correlation as causation.
