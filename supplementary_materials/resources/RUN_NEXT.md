# NISQA remaining execution guide

## What this pack is for

The uploaded project already contains a completed **pilot** and an audit of the pilot feature tables:
- 500 training clips and 150 validation clips
- 74 numeric acoustic features
- continuous `mos` target (therefore regression, not emotion classification)
- pilot outputs already saved separately

The audit reports no missing values, duplicate rows, invalid numeric values, sample-ID overlap, or audio-path/basename overlap. It does **not** establish speaker/source independence because no verified grouping column was supplied.

This pack contains the remaining analysis scripts. It does not invent a speaker ID, test partition, or final result.

## 1. Folder setup

Create this structure in your working project directory:

```text
NISQA_Research/
├── development_results/
│   ├── train_features.csv
│   └── validation_features.csv
├── scripts/
│   ├── 02_eda_statistics.py
│   ├── 03_baseline_models.py
│   ├── 04_xai_all_features.py
│   ├── 05_feature_subset_experiments.py
│   ├── 06_full_data_preflight.py
│   └── common.py
├── docs/
└── requirements.txt
```

Copy the two feature CSVs from the existing pilot output folder into `development_results`. Keep all earlier pilot outputs unchanged. Extract the `scripts` and `requirements.txt` from this pack into the matching locations.

## 2. Activate the existing Python environment

Open Anaconda Prompt or the VS Code terminal:

```bash
conda activate superclass
cd "<LOCAL_PROJECT_PATH>"
python --version
pip install -r requirements.txt
```

If your actual project folder differs, change only the `cd` path. Verify the core packages:

```bash
python -c "import pandas, numpy, scipy, sklearn, matplotlib, seaborn, statsmodels; print('Core packages OK')"
```

SHAP is used by the earlier pilot code. The all-feature XAI script attempts SHAP but records a note if it cannot run.

## 3. Run the remaining pilot analysis in this order

Run each command from the folder containing `development_results`, `scripts`, and `requirements.txt`.

### Task C — EDA and statistical diagnostics

```bash
python scripts/02_eda_statistics.py --data-dir development_results --out-dir analysis_results/eda_statistics
```

Purpose:
- Inspect the MOS distribution and feature distributions.
- Calculate training-only Pearson, Spearman, F-regression/FDR and mutual-information statistics.
- Inspect feature variance, high-correlation pairs and VIF.
- Save figures and CSV tables.

Inspect:
- `analysis_results/eda_statistics/stage_c_statistical_ranking.csv`
- `feature_variance.csv`
- `high_correlation_pairs.csv`
- `feature_vif.csv`
- `missingness_summary.csv`
- `figures/`

The validation table is used for descriptive checks only. Do not use validation MOS to rank or select features.

### Task D — broader regression baselines

```bash
python scripts/03_baseline_models.py --data-dir development_results --out-dir analysis_results/baselines
```

Purpose:
- Compare Linear Regression, Ridge, Random Forest, Gradient Boosting and RBF-SVR.
- Keep imputation/scaling inside a pipeline fitted on training rows only.
- Save validation metrics, predictions and fitted models.

Inspect:
- `baseline_validation_metrics.csv`
- `baseline_validation_predictions.csv`
- `models/`

This is still pilot validation performance, not final test performance.

### Task E — XAI ranking across all 74 features

```bash
python scripts/04_xai_all_features.py --data-dir development_results --out-dir analysis_results/xai
```

Purpose:
- Split the pilot training table internally.
- Fit the ranking model on the internal fit portion.
- Rank every numeric acoustic feature using permutation importance and tree importance; attempt SHAP.
- Keep the official validation labels out of XAI ranking.

Inspect:
- `stage_e_xai_ranking_all_features.csv`
- `xai_run_notes.txt`
- `shap_summary.png` if generated.

If, and only if, a real documented source/speaker group column has been verified in the feature table, use its exact column name:

```bash
python scripts/04_xai_all_features.py --data-dir development_results --out-dir analysis_results/xai_grouped --group-col ACTUAL_VERIFIED_GROUP_COLUMN
```

Do not use the placeholder literally. Do not infer a speaker ID from a filename token.

### Task F — compare feature-subset strategies

Run only after Tasks C and E have completed:

```bash
python scripts/05_feature_subset_experiments.py --data-dir development_results --stat-file analysis_results/eda_statistics/stage_c_statistical_ranking.csv --xai-file analysis_results/xai/stage_e_xai_ranking_all_features.csv --out-dir analysis_results/feature_subsets
```

Purpose:
- Compare all features against statistical, XAI and combined rankings.
- Evaluate 25%, 50% and 75% feature subsets.
- Use matched train/validation rows and common model/preprocessing rules.

Inspect:
- `feature_rankings_for_subset_experiments.csv`
- `feature_subset_validation_metrics.csv`
- `feature_subset_validation_predictions.csv`

The combined ranking is an explicitly defined pilot rule. Report the rule exactly as implemented; do not describe it as universally optimal.

## 4. Task G — full-partition work (do not run prematurely)

The supplied `06_full_data_preflight.py` checks already-extracted train/validation/test feature tables. It does not extract audio, determine which official partitions exist, or calculate final test metrics.

First inspect the official metadata files and confirm:
1. Exact train, validation and test partition names and metadata paths.
2. Whether a test partition is actually supplied and suitable for this study.
3. Whether a documented source/speaker/session/original-recording ID exists.
4. The exact audio-path and MOS columns.
5. Whether the partitions are simulated or live. Keep these domains separate.

The existing `01_pilot_pipeline_reference.py` is the earlier pilot extraction pipeline. It has `MAX_TRAIN_FILES = 500` and `MAX_VAL_FILES = 150`. For a full extraction, work on a copy, set the relevant limits to `None`, change the output directory to a new folder such as `full_features`, and configure only partitions confirmed in the downloaded metadata. Do not overwrite `nisqa_outputs` or the pilot feature tables.

Do not assume that the pilot extractor can create a test table merely by changing a filename. It must be adapted to the actual test metadata schema and audio paths.

Once the actual three feature tables exist, run:

```bash
python scripts/06_full_data_preflight.py --data-dir full_features --out-dir analysis_results/full_data_preflight
```

If no valid test partition or verified grouping key exists, stop and report that limitation. Do not fabricate a test result. The final test-evaluation script should be written after the partition schema and split rules are confirmed, then used once after the modelling protocol is frozen.

## 5. Important checks before writing the final Results section

- Record the exact number of clips in every partition and the exact feature count.
- Save the exact selected feature names for every feature subset.
- Keep the pilot and full-data results in separate folders.
- Report MAE, RMSE, R², PLCC and SRCC consistently.
- Report inference timing as model-only if feature-extraction time was not measured.
- Do not claim unseen-speaker generalisation unless group independence is demonstrated.
- Do not call the 150-clip validation set an untouched test set.
- Do not claim that feature selection improved accuracy if the full 74-feature model remains better.

## 6. Manuscript corrections identified from the current draft

1. The current manuscript says **45/74** features have FDR q < 0.05, while the pilot metadata says Stage A passed exactly **40** candidates to Stage B. These are different statements and can both be true only if the Stage A retention rule is clarified. Inspect the original Stage A code and report the exact top-40 retention rule separately from the q < 0.05 count. Do not silently change either number.
2. The current draft's Limitations says the all-feature XAI ranking is still outstanding. After Task E runs successfully, update this statement to reflect the new output. If Task E does not run, retain the limitation.
3. The current manuscript says the exact 20-feature subset membership is not recorded. Task F creates a ranking/subset record; update this only after confirming the output file contains the exact selected names for every run.
4. The 500/150 pilot results remain preliminary even after Tasks C–F. These tasks do not create a full-corpus result or an untouched test result.

## 7. Professor feedback and Frontiers structure

From the feedback image in the submitted ZIP:
- Update the literature review or merge it into the Introduction. The Frontiers template says an Original Research introduction should be succinct and have no subheadings. The practical option is to integrate the relevant literature into the Introduction and remove a standalone literature-review heading.
- Skip the `2.1 Task and overview` subsection as instructed. Move only essential task-definition or workflow details into the opening of Data and Methods or the Figure 1 caption if needed.
- Merge the material identified as Sections 4.4 and 4.5 into the end of the Conclusion in 1–3 lines, following the professor's wording. Check the numbering against the version he annotated because the current draft's visible headings do not use those section numbers.
- Expand the literature base to 20+ relevant papers. Use primary research and high-quality surveys directly relevant to non-intrusive speech quality, MOS prediction, acoustic/statistical features, feature selection, explainability, and evaluation. Verify each citation's metadata and make sure each paper is actually discussed or cited in the manuscript.

The Frontiers template also requires a 5–8 keyword list, editable equations, figure/table callouts in numerical order, figure legends at the end, editable tables, conflict-of-interest statement, author contributions, funding, acknowledgments, and a data availability statement. Confirm the specific Frontiers article type and journal guidelines before treating the template as a complete submission checklist.
