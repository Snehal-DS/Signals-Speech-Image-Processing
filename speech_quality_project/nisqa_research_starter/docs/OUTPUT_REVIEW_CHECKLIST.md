# Output review checklist

Use this after each task. Do not continue merely because a script finished without an error.

## Task B — audit

- [ ] Train and validation files load and have the expected columns.
- [ ] Feature count matches the actual data (the report described 74; verify again).
- [ ] No unexpected target or identifier column is included as a feature.
- [ ] Sample IDs and audio paths do not overlap unexpectedly.
- [ ] Source/speaker overlap is either checked using a documented group ID or explicitly recorded as unknown.
- [ ] MOS range and missing/infinite values are plausible.
- [ ] No unexplained difference in feature schema across splits.

## Task C — EDA/statistics

- [ ] MOS histograms and feature distributions are inspected.
- [ ] Correlation heatmap is readable and correlated pairs are reviewed.
- [ ] Near-zero variance features are checked in context, not removed automatically.
- [ ] High-correlation pairs and VIF are reviewed; no feature is deleted by threshold alone.
- [ ] F-test, Pearson, Spearman and MI tables were generated on training data only.
- [ ] Statistical ranking rule is documented.
- [ ] No validation MOS was used for feature ranking.

## Task D — baselines

- [ ] All models use the same train/validation partition.
- [ ] Imputation/scaling are fitted on training data only.
- [ ] MAE, RMSE, R², PLCC and SRCC are saved.
- [ ] Baselines are compared against the existing RF pilot, while noting any changed settings.
- [ ] The validation set is treated as development data, not final test evidence.

## Task E — XAI

- [ ] XAI ranking includes every numeric acoustic feature.
- [ ] Importance is calculated on an internal training holdout.
- [ ] Group-aware internal split is used if a verified group field exists.
- [ ] Permutation, impurity and SHAP outputs are distinguished in interpretation.
- [ ] Correlated features are considered when interpreting the ranking.

## Task F — feature subsets

- [ ] All, statistical, XAI and combined strategies are compared.
- [ ] 25%, 50% and 75% subsets are tested for each ranking.
- [ ] Same models and validation rows are used across matched comparisons.
- [ ] Feature count and metrics are reported together.
- [ ] The best score is not presented as final generalisation performance.

## Task G — full data/final test

- [ ] Official partitions and metadata are confirmed.
- [ ] Full feature extraction completed consistently for all intended partitions.
- [ ] Train/validation/test overlap checked at sample and group level where possible.
- [ ] Simulated and live domains are kept identifiable.
- [ ] Model, subset, preprocessing and hyperparameters frozen before test use.
- [ ] Test set evaluated once and results clearly labelled as final test results.
