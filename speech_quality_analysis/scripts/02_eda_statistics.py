from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import f_regression, mutual_info_regression
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from common import assert_compatible_features, bh_adjust, load_csv, safe_corr


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA and regression-oriented statistical screening.")
    parser.add_argument("--data-dir", type=Path, default=Path("development_results"))
    parser.add_argument("--train-file", default="train_features.csv")
    parser.add_argument("--validation-file", default="validation_features.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("analysis_results/eda_statistics"))
    parser.add_argument("--target", default="mos")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = load_csv(args.data_dir / args.train_file)
    val = load_csv(args.data_dir / args.validation_file)
    features = assert_compatible_features(train, val, args.target)
    out_dir = args.out_dir
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # All feature ranking statistics are computed on TRAIN ONLY.
    x = train[features].replace([np.inf, -np.inf], np.nan)
    y = pd.to_numeric(train[args.target], errors="coerce")
    valid_rows = y.notna()
    x = x.loc[valid_rows].copy()
    y = y.loc[valid_rows].copy()
    x = x.fillna(x.median())

    # 1) MOS distribution: train and validation shown for descriptive context only.
    plt.figure(figsize=(9, 5))
    plt.hist(train[args.target].dropna(), bins=16, density=True, alpha=0.45, label="Train")
    plt.hist(val[args.target].dropna(), bins=16, density=True, alpha=0.35, label="Validation")
    plt.xlabel("Mean Opinion Score (MOS)")
    plt.ylabel("Density")
    plt.title("MOS distribution: train vs validation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "01_mos_distribution.png", dpi=180)
    plt.close()

    # 2) Distributions of 12 features with highest training variance.
    variances = x.var(axis=0, ddof=0).sort_values(ascending=False)
    selected = variances.head(min(12, len(variances))).index.tolist()
    ncols = 3
    nrows = int(np.ceil(len(selected) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4 * nrows))
    axes = np.array(axes).reshape(-1)
    for ax, feature in zip(axes, selected):
        ax.hist(x[feature].dropna(), bins=24, alpha=0.8)
        ax.set_title(feature)
    for ax in axes[len(selected):]:
        ax.axis("off")
    fig.suptitle("Distributions of higher-variance acoustic features", y=1.01)
    fig.tight_layout()
    fig.savefig(fig_dir / "02_feature_distributions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3) Correlation heatmap across training features.
    corr = x.corr(method="pearson")
    plt.figure(figsize=(16, 13))
    sns.heatmap(corr, cmap="vlag", center=0, vmin=-1, vmax=1, xticklabels=True, yticklabels=True)
    plt.title("Training feature Pearson correlation matrix")
    plt.tight_layout()
    plt.savefig(fig_dir / "03_feature_correlation_heatmap.png", dpi=180)
    plt.close()

    # 4) Missingness summary.
    missing = pd.DataFrame({
        "feature": features,
        "train_missing_pct": train[features].isna().mean().values * 100,
        "validation_missing_pct": val[features].isna().mean().values * 100,
    })
    missing.to_csv(out_dir / "missingness_summary.csv", index=False)
    plt.figure(figsize=(10, 4))
    max_missing = float(missing[["train_missing_pct", "validation_missing_pct"]].to_numpy().max())
    if max_missing == 0:
        plt.text(0.5, 0.5, "No missing feature values detected", ha="center", va="center", fontsize=14)
        plt.xlim(0, 1); plt.ylim(0, 1); plt.xticks([]); plt.yticks([])
    else:
        plot_missing = missing.set_index("feature")
        plot_missing.plot(kind="bar", ax=plt.gca())
        plt.ylabel("Missing values (%)")
        plt.xticks(rotation=90)
    plt.title("Feature missingness summary")
    plt.tight_layout()
    plt.savefig(fig_dir / "04_missingness_summary.png", dpi=180)
    plt.close()

    # 5) Feature variance (all features, sorted).
    variance_table = pd.DataFrame({"feature": features, "variance": x.var(axis=0, ddof=0).values})
    variance_table = variance_table.sort_values("variance", ascending=True)
    variance_table.to_csv(out_dir / "feature_variance.csv", index=False)
    plt.figure(figsize=(10, max(6, len(features) * 0.18)))
    plt.barh(variance_table["feature"], variance_table["variance"])
    plt.xscale("symlog", linthresh=1e-10)
    plt.xlabel("Variance (symlog scale)")
    plt.title("Training feature variance")
    plt.tight_layout()
    plt.savefig(fig_dir / "05_feature_variance.png", dpi=180)
    plt.close()

    # 6) Scatterplots for six features with strongest absolute Pearson correlation.
    corr_rows = []
    for feature in features:
        r, p = safe_corr(x[feature], y, "pearson")
        corr_rows.append((feature, r, p))
    corr_df = pd.DataFrame(corr_rows, columns=["feature", "pearson_r", "pearson_p"])
    strongest = corr_df.assign(abs_r=corr_df["pearson_r"].abs()).sort_values("abs_r", ascending=False).head(6)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, feature in zip(axes.flat, strongest["feature"]):
        xv = x[feature].to_numpy(dtype=float)
        yv = y.to_numpy(dtype=float)
        ax.scatter(xv, yv, alpha=0.45, s=16)
        if len(np.unique(xv)) > 1:
            slope, intercept = np.polyfit(xv, yv, 1)
            line_x = np.linspace(np.nanmin(xv), np.nanmax(xv), 100)
            ax.plot(line_x, slope * line_x + intercept)
        ax.set_title(feature)
        ax.set_ylabel("MOS")
    fig.suptitle("MOS vs selected acoustic features (training data)")
    fig.tight_layout()
    fig.savefig(fig_dir / "06_feature_vs_mos_scatter.png", dpi=180)
    plt.close(fig)

    # Regression-oriented univariate screening.
    f_values, f_p_values = f_regression(x, y)
    mi_values = mutual_info_regression(x, y, random_state=args.seed)
    rows = []
    for i, feature in enumerate(features):
        pearson_r, pearson_p = safe_corr(x[feature], y, "pearson")
        spearman_r, spearman_p = safe_corr(x[feature], y, "spearman")
        rows.append({
            "feature": feature,
            "variance": float(x[feature].var(ddof=0)),
            "f_statistic": float(f_values[i]) if np.isfinite(f_values[i]) else np.nan,
            "f_p_value": float(f_p_values[i]) if np.isfinite(f_p_values[i]) else np.nan,
            "pearson_r": pearson_r,
            "pearson_p_value": pearson_p,
            "spearman_rho": spearman_r,
            "spearman_p_value": spearman_p,
            "mutual_information": float(mi_values[i]) if np.isfinite(mi_values[i]) else np.nan,
        })
    stats = pd.DataFrame(rows)
    stats["q_value_fdr_bh"] = bh_adjust(stats["f_p_value"])

    # A transparent composite statistical ranking: average rank across four signals.
    stats["rank_fdr"] = stats["q_value_fdr_bh"].rank(method="average", ascending=True)
    stats["rank_abs_pearson"] = stats["pearson_r"].abs().rank(method="average", ascending=False)
    stats["rank_abs_spearman"] = stats["spearman_rho"].abs().rank(method="average", ascending=False)
    stats["rank_mi"] = stats["mutual_information"].rank(method="average", ascending=False)
    rank_cols = ["rank_fdr", "rank_abs_pearson", "rank_abs_spearman", "rank_mi"]
    stats["statistical_rank"] = stats[rank_cols].mean(axis=1)
    stats = stats.sort_values("statistical_rank")
    stats.to_csv(out_dir / "stage_c_statistical_ranking.csv", index=False)

    # High-correlation pairs; report both positive and negative relationships.
    corr_pairs = []
    for i, f1 in enumerate(features):
        for f2 in features[i + 1:]:
            value = corr.loc[f1, f2]
            if pd.notna(value) and abs(value) >= 0.90:
                corr_pairs.append({"feature_1": f1, "feature_2": f2, "pearson_r": float(value)})
    pd.DataFrame(corr_pairs, columns=["feature_1", "feature_2", "pearson_r"]).sort_values(
        "pearson_r", key=lambda s: s.abs(), ascending=False
    ).to_csv(out_dir / "high_correlation_pairs.csv", index=False)

    # Variance Inflation Factor (VIF): multivariable linear redundancy diagnostic.
    # Standardise first for numerical stability; VIF itself is scale-invariant.
    nonconstant = [feature for feature in features if x[feature].nunique(dropna=True) > 1]
    vif_rows = []
    if len(nonconstant) >= 2:
        scaled_values = StandardScaler().fit_transform(x[nonconstant])
        design = np.column_stack([np.ones(len(scaled_values)), scaled_values])
        for idx, feature in enumerate(nonconstant, start=1):
            try:
                vif_value = float(variance_inflation_factor(design, idx))
            except Exception:
                vif_value = np.inf
            vif_rows.append({"feature": feature, "VIF": vif_value,
                             "interpretation_flag": "high" if vif_value > 10 else ("moderate" if vif_value > 5 else "lower")})
    pd.DataFrame(vif_rows, columns=["feature", "VIF", "interpretation_flag"]).sort_values(
        "VIF", ascending=False
    ).to_csv(out_dir / "feature_vif.csv", index=False)

    print(f"EDA and statistical analysis complete: {out_dir.resolve()}")
    print("Feature rankings used training data only. Validation data was used only for descriptive MOS/missingness comparisons.")


if __name__ == "__main__":
    main()
