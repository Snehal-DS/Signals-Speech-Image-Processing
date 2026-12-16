from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from scipy.stats import pearsonr, spearmanr

from common import assert_compatible_features, load_csv


def metrics(y, pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "R2": float(r2_score(y, pred)),
        "PLCC": float(pearsonr(y, pred).statistic) if np.std(y) > 0 and np.std(pred) > 0 else np.nan,
        "SRCC": float(spearmanr(y, pred).statistic) if np.std(y) > 0 and np.std(pred) > 0 else np.nan,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare all/statistical/XAI/combined feature subsets.")
    parser.add_argument("--data-dir", type=Path, default=Path("development_results"))
    parser.add_argument("--train-file", default="train_features.csv")
    parser.add_argument("--validation-file", default="validation_features.csv")
    parser.add_argument(
        "--stat-file",
        type=Path,
        default=Path("analysis_results/eda_statistics/stage_c_statistical_ranking.csv"),
    )
    parser.add_argument(
        "--xai-file",
        type=Path,
        default=Path("analysis_results/xai/stage_e_xai_ranking_all_features.csv"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("analysis_results/feature_subsets"))
    parser.add_argument("--target", default="mos")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = load_csv(args.data_dir / args.train_file)
    val = load_csv(args.data_dir / args.validation_file)
    features = assert_compatible_features(train, val, args.target)
    stat = load_csv(args.stat_file)
    xai = load_csv(args.xai_file)
    if not {"feature", "statistical_rank"}.issubset(stat.columns):
        raise ValueError("Statistical ranking must contain feature and statistical_rank columns. Run Task C first.")
    if not {"feature", "permutation_importance_mean"}.issubset(xai.columns):
        raise ValueError("XAI ranking must contain feature and permutation_importance_mean columns. Run Task E first.")

    stat = stat[stat["feature"].isin(features)].copy()
    xai = xai[xai["feature"].isin(features)].copy()
    if len(stat) != len(features) or len(xai) != len(features):
        raise ValueError("Ranking files must cover every numeric feature. Confirm XAI was run on all features.")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ranking = pd.DataFrame({"feature": features})
    ranking = ranking.merge(stat[["feature", "statistical_rank"]], on="feature", how="left")
    ranking = ranking.merge(xai[["feature", "permutation_importance_mean"]], on="feature", how="left")
    ranking["xai_rank"] = ranking["permutation_importance_mean"].rank(method="average", ascending=False)
    ranking["combined_rank"] = ranking[["statistical_rank", "xai_rank"]].mean(axis=1)
    ranking.to_csv(args.out_dir / "feature_rankings_for_subset_experiments.csv", index=False)

    strategies = {
        "statistical": ranking.sort_values("statistical_rank")["feature"].tolist(),
        "xai": ranking.sort_values("xai_rank")["feature"].tolist(),
        "combined": ranking.sort_values("combined_rank")["feature"].tolist(),
    }
    subset_map: dict[str, list[str]] = {"all_features_100pct": features}
    for strategy, ordered_features in strategies.items():
        for fraction in (0.25, 0.50, 0.75):
            k = max(1, int(np.ceil(len(features) * fraction)))
            subset_map[f"{strategy}_top_{int(fraction * 100)}pct"] = ordered_features[:k]

    model_specs = {
        "RandomForest": (
            RandomForestRegressor(
                n_estimators=400,
                min_samples_leaf=2,
                random_state=args.seed,
                n_jobs=-1,
            ),
            False,
        ),
        "Ridge": (Ridge(alpha=10.0), True),
        "SVR_RBF": (SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale"), True),
    }
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_rows, prediction_rows = [], []
    y_train = train[args.target].astype(float)
    y_val = val[args.target].astype(float)

    for subset_name, selected in subset_map.items():
        for model_name, (estimator, scale) in model_specs.items():
            steps = [("imputer", SimpleImputer(strategy="median"))]
            if scale:
                steps.append(("scaler", StandardScaler()))
            steps.append(("model", estimator))
            pipeline = Pipeline(steps)
            start = time.perf_counter()
            pipeline.fit(train[selected], y_train)
            train_seconds = time.perf_counter() - start
            start = time.perf_counter()
            pred = pipeline.predict(val[selected])
            inference_seconds = time.perf_counter() - start
            metric_rows.append({
                "feature_strategy": subset_name,
                "model": model_name,
                "n_features": len(selected),
                **metrics(y_val, pred),
                "train_seconds": train_seconds,
                "validation_inference_seconds": inference_seconds,
            })
            prediction_rows.append(pd.DataFrame({
                "sample_id": val["sample_id"] if "sample_id" in val.columns else val.index,
                "observed_mos": y_val,
                "feature_strategy": subset_name,
                "model": model_name,
                "predicted_mos": pred,
            }))

    results = pd.DataFrame(metric_rows).sort_values(["MAE", "RMSE"])
    results.to_csv(out_dir / "feature_subset_validation_metrics.csv", index=False)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    predictions.to_csv(
        out_dir / "feature_subset_validation_predictions.csv", index=False
    )
    print(f"Feature-subset experiments complete: {out_dir.resolve()}")
    print(results[["feature_strategy", "model", "n_features", "MAE", "RMSE", "R2"]].head(15).to_string(index=False))
    print("Use these results for pilot comparison only; validation results are not final test evidence.")


if __name__ == "__main__":
    main()
