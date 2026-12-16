from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from common import load_csv


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rank all acoustic features using training-only XAI."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("development_results"))
    parser.add_argument("--train-file", default="train_features.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("analysis_results/xai"))
    parser.add_argument("--target", default="mos")
    parser.add_argument(
        "--group-col",
        default=None,
        help="Optional verified source/speaker group column in the training table.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-explain", type=int, default=200)
    args = parser.parse_args()

    train = load_csv(args.data_dir / args.train_file)
    excluded = {"sample_id", "audio_path", "observed_mos", "experiment", args.target}
    if args.group_col:
        if args.group_col not in train.columns:
            raise ValueError(f"Group column '{args.group_col}' not found in training table.")
        excluded.add(args.group_col)
    features = [
        col for col in train.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(train[col])
    ]
    if not features:
        raise ValueError("No numeric feature columns detected.")

    X = train[features].replace([np.inf, -np.inf], np.nan)
    y = train[args.target].astype(float)
    rows = np.arange(len(train))
    if args.group_col:
        groups = train[args.group_col].astype(str).to_numpy()
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=args.seed)
        fit_idx, eval_idx = next(splitter.split(X, y, groups))
    else:
        fit_idx, eval_idx = train_test_split(rows, test_size=0.25, random_state=args.seed)

    imputer = SimpleImputer(strategy="median")
    X_fit = imputer.fit_transform(X.iloc[fit_idx])
    X_eval = imputer.transform(X.iloc[eval_idx])
    y_fit, y_eval = y.iloc[fit_idx], y.iloc[eval_idx]

    model = RandomForestRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        random_state=args.seed,
        n_jobs=-1,
    )
    start = time.perf_counter()
    model.fit(X_fit, y_fit)
    fit_seconds = time.perf_counter() - start

    perm = permutation_importance(
        model,
        X_eval,
        y_eval,
        scoring="neg_mean_absolute_error",
        n_repeats=15,
        random_state=args.seed,
        n_jobs=-1,
    )
    result = pd.DataFrame({
        "feature": features,
        "permutation_importance_mean": perm.importances_mean,
        "permutation_importance_std": perm.importances_std,
        "tree_impurity_importance": model.feature_importances_,
    })

    # SHAP is optional at runtime, even though it is listed in requirements.txt.
    shap_status = "not_run"
    try:
        import shap
        explain_n = min(args.max_explain, len(X_eval))
        explain_values = X_eval[:explain_n]
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(explain_values)
        shap_array = np.asarray(shap_values)
        if shap_array.ndim == 3:
            shap_array = shap_array[..., 0]
        result["mean_abs_shap"] = np.mean(np.abs(shap_array), axis=0)
        shap.summary_plot(
            shap_array,
            explain_values,
            feature_names=features,
            show=False,
            max_display=25,
        )
        plt.tight_layout()
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        plt.savefig(args.out_dir / "shap_summary.png", dpi=180, bbox_inches="tight")
        plt.close()
        shap_status = f"completed on {explain_n} internal training holdout rows"
    except ImportError:
        result["mean_abs_shap"] = np.nan
        shap_status = "SHAP package not installed; run pip install shap and rerun this script"
    except Exception as exc:
        result["mean_abs_shap"] = np.nan
        shap_status = f"SHAP attempt failed: {type(exc).__name__}: {exc}"

    result["xai_rank"] = result["permutation_importance_mean"].rank(
        method="average", ascending=False
    )
    result = result.sort_values("xai_rank")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "stage_e_xai_ranking_all_features.csv", index=False)
    summary = [
        "XAI RANKING — ALL FEATURES",
        "===========================",
        "",
        f"Features evaluated: {len(features)}",
        f"Internal fit rows: {len(fit_idx)}",
        f"Internal explanation/evaluation rows: {len(eval_idx)}",
        f"Model fit seconds: {fit_seconds:.3f}",
        f"Group column: {args.group_col or 'None; row-wise random split used'}",
        f"SHAP status: {shap_status}",
        "",
        "Permutation importance was evaluated on an internal holdout from TRAIN only.",
        "The external validation partition was not used to create this ranking.",
    ]
    (out_dir / "xai_run_notes.txt").write_text("\n".join(summary), encoding="utf-8")
    print(f"XAI ranking complete: {out_dir.resolve()}")
    print(shap_status)


if __name__ == "__main__":
    main()
