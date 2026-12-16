from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from common import assert_compatible_features, load_csv


def regression_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    plcc = float(pearsonr(y_true, y_pred).statistic) if np.std(y_true) > 0 and np.std(y_pred) > 0 else np.nan
    srcc = float(spearmanr(y_true, y_pred).statistic) if np.std(y_true) > 0 and np.std(y_pred) > 0 else np.nan
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "PLCC": plcc,
        "SRCC": srcc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline MOS regression models.")
    parser.add_argument("--data-dir", type=Path, default=Path("development_results"))
    parser.add_argument("--train-file", default="train_features.csv")
    parser.add_argument("--validation-file", default="validation_features.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("analysis_results/baselines"))
    parser.add_argument("--target", default="mos")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = load_csv(args.data_dir / args.train_file)
    val = load_csv(args.data_dir / args.validation_file)
    features = assert_compatible_features(train, val, args.target)
    x_train, y_train = train[features], train[args.target].astype(float)
    x_val, y_val = val[features], val[args.target].astype(float)

    models = {
        "LinearRegression": (LinearRegression(), True),
        "Ridge": (Ridge(alpha=10.0), True),
        "RandomForest": (
            RandomForestRegressor(
                n_estimators=400,
                min_samples_leaf=2,
                random_state=args.seed,
                n_jobs=-1,
            ),
            False,
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(
                n_estimators=250,
                learning_rate=0.04,
                max_depth=2,
                random_state=args.seed,
            ),
            False,
        ),
        "SVR_RBF": (SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale"), True),
    }

    out_dir = args.out_dir
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_rows, prediction_frame = [], pd.DataFrame({
        "sample_id": val["sample_id"] if "sample_id" in val.columns else val.index,
        "observed_mos": y_val,
    })

    for name, (estimator, scale) in models.items():
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        steps.append(("model", estimator))
        pipeline = Pipeline(steps)
        start = time.perf_counter()
        pipeline.fit(x_train, y_train)
        train_seconds = time.perf_counter() - start
        start = time.perf_counter()
        predictions = pipeline.predict(x_val)
        inference_seconds = time.perf_counter() - start
        row = {
            "model": name,
            "n_features": len(features),
            **regression_metrics(y_val, predictions),
            "train_seconds": train_seconds,
            "validation_inference_seconds": inference_seconds,
            "inference_ms_per_clip": 1000 * inference_seconds / max(len(val), 1),
        }
        metric_rows.append(row)
        prediction_frame[f"{name}_prediction"] = predictions
        dump(pipeline, model_dir / f"{name}.joblib")

    metrics = pd.DataFrame(metric_rows).sort_values("MAE")
    metrics.to_csv(out_dir / "baseline_validation_metrics.csv", index=False)
    prediction_frame.to_csv(out_dir / "baseline_validation_predictions.csv", index=False)
    print(f"Baseline experiment complete: {out_dir.resolve()}")
    print(metrics[["model", "MAE", "RMSE", "R2", "PLCC", "SRCC"]].to_string(index=False))
    print("Note: this is a pilot validation comparison, not an untouched final test result.")


if __name__ == "__main__":
    main()
