# Results Verification

All integrated numerical values were verified against `final_execution/EXECUTION_REPORT.md` and `execution_audit/EXECUTION_STATUS.md`.

## 1. Pilot Findings (500 Train / 150 Validation, 74 Features)
- **All-feature RBF-SVR:** MAE = `0.7052` (`0.705229`), RMSE = `0.8622` (`0.862176`), R² = `0.4411` (`0.441146`)
- **Best reduced-feature SVR (XAI top 75%, 56 features):** MAE = `0.7162` (`0.716169`), RMSE = `0.8832` (`0.883164`), R² = `0.4136` (`0.413607`)
- **Conclusion:** Feature reduction did not improve MAE in the pilot comparison.

## 2. Official Test Evaluation (Frozen All-Feature RBF-SVR, Trained on 12,500 Simulated Development Clips)

| Test Partition | Clips | MAE | RMSE | R² | PLCC | SRCC |
|---|---:|---:|---:|---:|---:|---:|
| `NISQA_TEST_FOR` | 240 | 0.6841 | 0.8725 | -0.0150 | 0.4334 | 0.3917 |
| `NISQA_TEST_LIVETALK` | 232 | 0.8097 | 1.0122 | -0.1625 | 0.3275 | 0.2973 |
| `NISQA_TEST_P501` | 240 | 0.7800 | 0.9896 | 0.0551 | 0.5215 | 0.5158 |

## 3. Verified Integrity & Limitations
- All five feature tables contain 74 complete, finite numeric features.
- Zero sample-ID, degraded-audio path, or reference-file overlaps between development and test partitions.
- Speaker/source independence remains **UNVERIFIED** (no row-level speaker/recording IDs).
- Test MOS descriptives were inspected during preflight before protocol freeze (not fully blind).
- Reduced-feature models were **not** evaluated on the three official test partitions.
