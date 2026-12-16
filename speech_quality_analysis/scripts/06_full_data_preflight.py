from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import assert_compatible_features, load_csv, write_json


def as_set(df: pd.DataFrame, col: str) -> set[str]:
    return set(df[col].dropna().astype(str)) if col in df.columns else set()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preflight feature tables before full-data evaluation."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("full_features"))
    parser.add_argument("--train-file", default="train_features.csv")
    parser.add_argument("--validation-file", default="validation_features.csv")
    parser.add_argument("--test-file", default="test_features.csv")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("analysis_results/full_data_preflight"),
    )
    parser.add_argument("--target", default="mos")
    parser.add_argument(
        "--group-col",
        default=None,
        help="Verified source/speaker grouping column present in all three files, if available.",
    )
    args = parser.parse_args()

    train = load_csv(args.data_dir / args.train_file)
    val = load_csv(args.data_dir / args.validation_file)
    test = load_csv(args.data_dir / args.test_file)
    features = assert_compatible_features(
        train,
        val,
        args.target,
        extra_exclude=[args.group_col] if args.group_col else None,
    )
    excluded = {
        "sample_id", "audio_path", "observed_mos", "experiment", args.target,
        args.group_col,
    }
    test_features = [
        col for col in test.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(test[col])
    ]
    if set(features) != set(test_features):
        missing = sorted(set(features) - set(test_features))
        extra = sorted(set(test_features) - set(features))
        raise ValueError(
            f"Test feature columns differ. Missing: {missing}; extra: {extra}"
        )
    if args.target not in test.columns:
        raise ValueError(f"Test table must contain target '{args.target}'.")

    report = {
        "train_shape": list(train.shape),
        "validation_shape": list(val.shape),
        "test_shape": list(test.shape),
        "n_features": len(features),
        "train_validation_sample_id_overlap": len(
            as_set(train, "sample_id") & as_set(val, "sample_id")
        ),
        "train_test_sample_id_overlap": len(
            as_set(train, "sample_id") & as_set(test, "sample_id")
        ),
        "validation_test_sample_id_overlap": len(
            as_set(val, "sample_id") & as_set(test, "sample_id")
        ),
        "target_ranges": {
            "train": [float(train[args.target].min()), float(train[args.target].max())],
            "validation": [float(val[args.target].min()), float(val[args.target].max())],
            "test": [float(test[args.target].min()), float(test[args.target].max())],
        },
    }
    if args.group_col:
        partitions = [("train", train), ("validation", val), ("test", test)]
        for name, df in partitions:
            if args.group_col not in df.columns:
                raise ValueError(f"Group column '{args.group_col}' missing from {name} table.")
        groups = {
            name: as_set(df, args.group_col)
            for name, df in partitions
        }
        report["group_overlap"] = {
            "train_validation": len(groups["train"] & groups["validation"]),
            "train_test": len(groups["train"] & groups["test"]),
            "validation_test": len(groups["validation"] & groups["test"]),
        }
    else:
        report["group_overlap"] = "NOT VERIFIED: no documented source/speaker grouping column supplied."

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "full_data_preflight.json", report)
    print(f"Preflight report saved to: {(args.out_dir / 'full_data_preflight.json').resolve()}")
    print(
        "Review split independence and feature alignment before final test evaluation."
    )


if __name__ == "__main__":
    main()
