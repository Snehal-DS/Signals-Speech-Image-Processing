from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import assert_compatible_features, load_csv, write_json


def normalise_path(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).replace("\\", "/").strip().lower()


def describe_target(series: pd.Series) -> dict:
    numeric = pd.to_numeric(series, errors="coerce")
    return {
        "count": int(numeric.notna().sum()),
        "missing": int(numeric.isna().sum()),
        "min": float(numeric.min()) if numeric.notna().any() else None,
        "max": float(numeric.max()) if numeric.notna().any() else None,
        "mean": float(numeric.mean()) if numeric.notna().any() else None,
        "std": float(numeric.std()) if numeric.notna().sum() > 1 else None,
        "quantiles": {
            str(q): float(numeric.quantile(q))
            for q in [0.00, 0.05, 0.25, 0.50, 0.75, 0.95, 1.00]
            if numeric.notna().any()
        },
        "unique_values": int(numeric.nunique(dropna=True)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit NISQA train/validation feature tables.")
    parser.add_argument("--data-dir", type=Path, default=Path("development_results"))
    parser.add_argument("--train-file", default="train_features.csv")
    parser.add_argument("--validation-file", default="validation_features.csv")
    parser.add_argument("--out-dir", type=Path, default=Path("analysis_results/audit"))
    parser.add_argument("--target", default="mos")
    parser.add_argument("--group-col", default=None,
                        help="Verified source/speaker grouping column present in BOTH feature tables. Do not guess this column.")
    args = parser.parse_args()

    train_path = args.data_dir / args.train_file
    val_path = args.data_dir / args.validation_file
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    train = load_csv(train_path)
    val = load_csv(val_path)
    features = assert_compatible_features(
        train,
        val,
        args.target,
        extra_exclude=[args.group_col] if args.group_col else None,
    )

    checks: dict = {
        "train_file": str(train_path),
        "validation_file": str(val_path),
        "train_shape": list(train.shape),
        "validation_shape": list(val.shape),
        "n_numeric_features": len(features),
        "feature_columns": features,
        "train_exact_duplicate_rows": int(train.duplicated().sum()),
        "validation_exact_duplicate_rows": int(val.duplicated().sum()),
        "train_missing_cells": int(train.isna().sum().sum()),
        "validation_missing_cells": int(val.isna().sum().sum()),
        "train_target": describe_target(train[args.target]),
        "validation_target": describe_target(val[args.target]),
    }

    for label, df in [("train", train), ("validation", val)]:
        numeric = df[features].apply(pd.to_numeric, errors="coerce")
        checks[f"{label}_infinite_feature_values"] = int(
            np.isinf(numeric.to_numpy(dtype=float)).sum()
        )
        checks[f"{label}_non_numeric_feature_values_after_conversion"] = int(numeric.isna().sum().sum())
        variances = numeric.var(axis=0, ddof=0)
        checks[f"{label}_zero_variance_features"] = variances[variances == 0].index.tolist()
        checks[f"{label}_near_zero_variance_bottom_10"] = variances.sort_values().head(10).to_dict()

    if "sample_id" in train.columns and "sample_id" in val.columns:
        train_ids = set(train["sample_id"].dropna().astype(str))
        val_ids = set(val["sample_id"].dropna().astype(str))
        checks["sample_id_overlap_count"] = len(train_ids & val_ids)
        checks["sample_id_overlap_examples"] = sorted(train_ids & val_ids)[:20]
    else:
        checks["sample_id_check"] = "Not performed: sample_id missing from one or both files."

    if "audio_path" in train.columns and "audio_path" in val.columns:
        train_paths = set(train["audio_path"].dropna().map(normalise_path)) - {""}
        val_paths = set(val["audio_path"].dropna().map(normalise_path)) - {""}
        checks["exact_normalised_audio_path_overlap_count"] = len(train_paths & val_paths)
        train_names = {Path(p).name for p in train_paths}
        val_names = {Path(p).name for p in val_paths}
        checks["audio_basename_overlap_count"] = len(train_names & val_names)
        checks["audio_basename_overlap_examples"] = sorted(train_names & val_names)[:20]
    else:
        checks["audio_path_check"] = "Not performed: audio_path missing from one or both files."

    if args.group_col:
        if args.group_col not in train.columns or args.group_col not in val.columns:
            raise ValueError(f"--group-col '{args.group_col}' must exist in both tables.")
        train_groups = set(train[args.group_col].dropna().astype(str))
        val_groups = set(val[args.group_col].dropna().astype(str))
        overlap = sorted(train_groups & val_groups)
        checks["group_column_used"] = args.group_col
        checks["group_overlap_count"] = len(overlap)
        checks["group_overlap_examples"] = overlap[:30]
    else:
        checks["group_overlap_status"] = (
            "NOT VERIFIED. sample_id uniqueness does not prove source/speaker independence. "
            "Inspect the official NISQA metadata and identify a documented source/speaker ID before making this claim."
        )

    # Show patterns for human inspection only; these are not interpreted as speaker/source IDs.
    if "sample_id" in train.columns:
        samples = train["sample_id"].dropna().astype(str).head(20).tolist()
        checks["sample_id_examples_for_manual_inspection"] = samples
        checks["sample_id_prefix_patterns_for_manual_inspection"] = [
            "_".join(value.split("_")[:2]) for value in samples
        ]

    integrity = pd.DataFrame({
        "feature": features,
        "train_variance": train[features].var(axis=0, ddof=0).values,
        "train_missing": train[features].isna().sum().values,
        "validation_missing": val[features].isna().sum().values,
    }).sort_values("train_variance")
    integrity.to_csv(out_dir / "feature_integrity.csv", index=False)

    write_json(out_dir / "audit_summary.json", checks)
    lines = [
        "NISQA DATASET AUDIT", "==================", "",
        f"Train shape: {train.shape}", f"Validation shape: {val.shape}",
        f"Numeric acoustic features: {len(features)}",
        f"Sample-ID overlap: {checks.get('sample_id_overlap_count', 'not checked')}",
        f"Exact audio-path overlap: {checks.get('exact_normalised_audio_path_overlap_count', 'not checked')}",
        f"Audio basename overlap: {checks.get('audio_basename_overlap_count', 'not checked')}",
        f"Train MOS: {checks['train_target']}",
        f"Validation MOS: {checks['validation_target']}", "",
        "IMPORTANT: source/speaker independence is not established unless a verified group identifier is supplied.",
        "Review audit_summary.json and feature_integrity.csv before continuing.",
    ]
    (out_dir / "audit_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"Audit complete. Outputs saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
