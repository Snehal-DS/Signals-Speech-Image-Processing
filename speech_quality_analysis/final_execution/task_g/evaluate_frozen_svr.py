"""Fit the protocol frozen from the pilot comparison, then score official tests once."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from scipy.stats import pearsonr, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.common import assert_compatible_features

ROOT = Path("final_execution/task_g/full_features")
OUT = Path("final_execution/task_g/final_test_evaluation")
TARGET = "mos"
TESTS = {
    "NISQA_TEST_FOR": "test_for_features.csv",
    "NISQA_TEST_LIVETALK": "test_livetalk_features.csv",
    "NISQA_TEST_P501": "test_p501_features.csv",
}

train = pd.read_csv(ROOT / "train_features.csv")
validation = pd.read_csv(ROOT / "validation_features.csv")
features = assert_compatible_features(train, validation, TARGET)
development = pd.concat([train, validation], ignore_index=True)
if development.sample_id.nunique() != len(development):
    raise RuntimeError("Duplicate sample IDs across development partitions; refusing final fit.")

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale")),
])
model.fit(development[features], development[TARGET].astype(float))
OUT.mkdir(parents=True, exist_ok=True)
dump(model, OUT / "frozen_all_feature_svr.joblib")

metric_rows = []
prediction_frames = []
for dataset, filename in TESTS.items():
    test = pd.read_csv(ROOT / filename)
    test_features = [
        col for col in test
        if col not in {"sample_id", "audio_path", TARGET}
        and pd.api.types.is_numeric_dtype(test[col])
    ]
    if set(test_features) != set(features):
        raise RuntimeError(f"Feature mismatch for {dataset}.")
    y = test[TARGET].astype(float).to_numpy()
    pred = model.predict(test[features])
    metric_rows.append({
        "dataset": dataset,
        "n_clips": len(test),
        "n_features": len(features),
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "R2": float(r2_score(y, pred)),
        "PLCC": float(pearsonr(y, pred).statistic) if np.std(y) > 0 and np.std(pred) > 0 else np.nan,
        "SRCC": float(spearmanr(y, pred).statistic) if np.std(y) > 0 and np.std(pred) > 0 else np.nan,
    })
    prediction_frames.append(pd.DataFrame({
        "dataset": dataset,
        "sample_id": test["sample_id"],
        "observed_mos": y,
        "predicted_mos": pred,
    }))

metrics = pd.DataFrame(metric_rows)
predictions = pd.concat(prediction_frames, ignore_index=True)
metrics.to_csv(OUT / "official_test_metrics_by_dataset.csv", index=False)
predictions.to_csv(OUT / "official_test_predictions.csv", index=False)
print(metrics.to_string(index=False))
print(f"Saved once-only official test scores: {OUT.resolve()}")
