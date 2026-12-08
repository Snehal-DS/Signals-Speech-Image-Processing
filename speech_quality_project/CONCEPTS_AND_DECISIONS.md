# Concepts and decisions for the NISQA pilot

This guide explains what each task is trying to prove and how to interpret its outputs.

## 1. First settle the research task: classification or regression?

A classification model predicts a category, such as Happy, Sad, Angry or Neutral. A regression model predicts a numeric quantity. MOS is a continuous rating, usually represented on a numeric scale, so predicting MOS is a regression problem.

That means the current NISQA pipeline is not an emotion-classification experiment. Its research question is closer to:

> Can statistical screening and explainable-AI-guided feature selection reduce the number of acoustic features while preserving or improving speech-quality prediction performance?

The title, objectives and evaluation criteria should reflect regression if the supervisor has approved this project direction. Do not call MOS values classes unless you deliberately define rating bands and justify the conversion. Converting MOS into categories loses information and changes the research question.

## 2. Task B — dataset validation and leakage audit

### What is a data split?

- **Training set:** used to fit the model and learn preprocessing parameters.
- **Validation set:** used during development to compare approaches and make decisions.
- **Test set:** held back until the approach is fixed; used for final performance reporting.

The pilot has 500 training and 150 validation clips. It has no test set in the reported output.

### What is data leakage?

Leakage occurs when information that would not be available at prediction time influences model development. Examples include:

- Fitting a scaler using train + validation rows before evaluating validation.
- Selecting features using correlations with validation MOS.
- Choosing feature subsets after repeatedly inspecting the final test score.
- Placing clips from the same original recording in both training and validation when the goal is to generalise to unseen recordings.

A pipeline containing an imputer/scaler and model helps because `.fit()` is called only on training rows. Feature ranking must follow the same rule.

### Why sample ID overlap is not enough

Different clip IDs can still refer to the same source recording or speaker. A source-level audit needs a documented source ID, recording ID or speaker ID from the dataset metadata. Never infer the meaning of an ID token just because it looks like a book number or prefix.

If a group identifier exists, a group-aware split keeps each group in only one partition. This tests generalisation to unseen groups. Whether speaker or source grouping is the correct unit depends on the dataset design and the intended real-world use.

## 3. Task C — EDA and statistical screening

EDA means exploratory data analysis. It checks what the data looks like before a model is trusted.

### MOS distribution

A histogram shows whether MOS values are balanced across the scale or concentrated in certain ranges. A narrow distribution can make prediction harder and can affect how to interpret R² and correlation.

### Feature distributions and variance

A feature with zero variance has the same value for every clip and cannot help distinguish clips. Near-zero variance does not automatically mean a feature is useless: scale and units matter. Compare variability with the feature's physical meaning and predictive relationship.

### Pearson correlation

Pearson's r measures the strength and direction of a linear relationship between one feature and MOS. It ranges from -1 to +1. Values near either end indicate a strong linear association; values near zero indicate little linear association. Pearson correlation does not detect every nonlinear relationship.

### Spearman correlation

Spearman's rho measures monotonic association using ranks. It can detect a consistently increasing or decreasing relationship even when it is not linear. It is less sensitive to extreme numeric values than Pearson correlation, although it is not immune to data problems.

### Mutual information

Mutual information estimates how much information a feature provides about the target, including some nonlinear relationships. It is non-negative and does not provide a positive/negative direction. Its estimate can vary with sample size and settings.

### F-regression and FDR

`f_regression` tests whether a feature has a linear association with a continuous target in a univariate regression. It is a screening statistic, not proof that the feature improves a multivariable model. The p-values are adjusted with Benjamini-Hochberg false-discovery-rate correction to reduce the expected proportion of false discoveries among selected results.

The starter script combines average ranks from adjusted F-test p-values, absolute Pearson correlation, absolute Spearman correlation and mutual information. This makes one transparent ranking for the pilot. It is a chosen ranking rule, not a universal statistical law. In your paper, state the formula and justify it.

### Multicollinearity

Multicollinearity means two or more features contain strongly overlapping information. A pair with |r| above 0.90 is a useful warning, not a universal deletion rule. The Task C script also calculates the Variance Inflation Factor (VIF), which estimates how strongly each feature can be explained by the other features together. VIF values above 5 or 10 are common warning thresholds, not automatic deletion rules. Very high correlation can make VIF extremely large or infinite; inspect the feature definitions before removing anything.

- Linear regression coefficients can become unstable when predictors are highly correlated.
- Ridge regression can reduce coefficient instability through L2 regularisation.
- Random Forest can still predict with correlated features, but importance may be split between them or vary across runs.
- SHAP values can also distribute attribution across correlated features. A high or low attribution should be interpreted with the correlation structure in mind.
- Scaling changes feature units but does not remove correlation.

## 4. Task D — baseline regression models

A baseline gives you a reference point. Feature-selection methods should be judged against a sensible model using all features.

- **Linear Regression:** simple linear relationship; useful as an interpretable reference.
- **Ridge Regression:** linear regression with L2 regularisation; useful when predictors are correlated.
- **Random Forest Regressor:** ensemble of decision trees; captures nonlinear patterns and feature interactions.
- **Gradient Boosting Regressor:** builds trees sequentially, with later trees correcting earlier errors.
- **Support Vector Regression (SVR):** fits a function within a margin; an RBF kernel can model nonlinear relationships. It is sensitive to scaling and hyperparameters.

### Metrics

- **MAE:** average absolute prediction error; lower is better and the unit is MOS points.
- **RMSE:** square root of mean squared error; lower is better and it penalises large errors more than MAE.
- **R²:** proportion of target variation explained relative to predicting the validation mean; higher is generally better, and it can be negative.
- **PLCC:** Pearson correlation between observed and predicted MOS; measures linear association.
- **SRCC:** Spearman correlation between observed and predicted MOS; measures rank-order association.

Correlation scores alone do not measure absolute prediction error. A model can rank clips well but still systematically predict ratings too high or too low. Report error and correlation metrics together.

## 5. Task E — explainable AI ranking

The script uses a Random Forest trained on an internal split from the training partition. Its ranking covers all numeric acoustic features, rather than only the 40 that survived the earlier statistical filter.

- **Permutation importance:** shuffle one feature in evaluation rows and measure how much model performance drops. A large drop suggests the model relies on that feature. Correlated features can mask one another because a substitute may remain available.
- **Tree impurity importance:** sums the reduction in node impurity attributed to each feature across trees. It is fast but can favour certain feature types and can be misleading with correlated predictors.
- **SHAP:** estimates each feature's contribution to individual model predictions relative to a baseline. Mean absolute SHAP gives a global magnitude ranking but loses direction. SHAP attribution is model- and data-dependent; correlated variables complicate interpretation.

XAI explains the fitted model. It does not prove that a feature causes speech quality to change or that the feature is universally important.

## 6. Task F — feature-subset experiments

The purpose is to test whether fewer features retain predictive performance.

The pilot pack compares three rankings:

1. Statistical ranking from Task C.
2. XAI ranking from Task E.
3. Combined ranking: average of the statistical rank and permutation-importance rank.

For each ranking, the top 25%, 50% and 75% of features are tested. All features (100%) are also tested as the reference. The same model types, data rows, split, preprocessing and metrics are used for every feature strategy.

Interpretation examples:

- If 25% features performs close to 100%, the reduced feature set may be more efficient with little performance loss.
- If 50% or 75% performs better, some discarded features may be noisy or redundant.
- If all features perform best, the experiment has not shown that selection improves predictive accuracy. Feature selection may still reduce computational cost, but that benefit must be measured and reported.

Do not compare the best subset from one model with a different model's full-feature result and attribute the whole difference to feature selection. Use matched comparisons.

## 7. Task G — full data and final test protocol

Before a full run, confirm:

- Exact official train, validation and test/live subset names.
- Which metadata row points to which audio file.
- The MOS target field and its scale.
- Source/speaker grouping rules, if the metadata supports them.
- No overlap across partitions at the chosen grouping level.
- The same 74-feature extraction definitions and order are used across partitions.
- Whether simulated and live recordings are separate evaluation domains.

A defensible final procedure is:

1. Use training and validation data as development data for decisions and model configuration.
2. Freeze the feature-selection rule, model, preprocessing and hyperparameters.
3. Refit the fixed pipeline on the designated development data, following the dataset's official split protocol.
4. Evaluate once on the untouched test set.
5. Report test MAE, RMSE, R², PLCC and SRCC, along with the number of clips and features.
6. If live recordings represent a separate domain, report their performance separately rather than mixing it into the simulated test score.

The exact way to combine train and validation for final fitting depends on the official split definition and group structure. Do not implement this final stage until the dataset metadata and supervisor-approved protocol are clear.

## 8. How to describe the current pilot honestly

A suitable description is:

> A preliminary experiment was conducted using 500 training and 150 validation clips from the simulated NISQA partitions. Seventy-four acoustic features were extracted. Initial statistical screening, XAI ranking and regression models were evaluated. The full-feature Random Forest achieved a pilot validation MAE of 0.7335 and R² of 0.4101. These results are preliminary because the sample is limited, the source-level split independence is not yet confirmed, and no untouched test-set evaluation has been completed.

Do not generalise beyond the data and evaluation protocol that were actually used.
