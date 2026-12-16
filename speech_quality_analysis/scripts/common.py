from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

DEFAULT_TARGET = "mos"
DEFAULT_ID_COLUMNS = {"sample_id", "audio_path", "observed_mos", "experiment"}


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)


def get_feature_columns(
    df: pd.DataFrame,
    target: str = DEFAULT_TARGET,
    extra_exclude: Iterable[str] | None = None,
) -> list[str]:
    excluded = set(DEFAULT_ID_COLUMNS)
    excluded.add(target)
    if extra_exclude:
        excluded.update(extra_exclude)
    return [
        col for col in df.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(df[col])
    ]


def assert_compatible_features(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    target: str = DEFAULT_TARGET,
    extra_exclude: Iterable[str] | None = None,
) -> list[str]:
    train_features = get_feature_columns(train, target, extra_exclude)
    validation_features = get_feature_columns(validation, target, extra_exclude)
    missing_from_validation = sorted(set(train_features) - set(validation_features))
    missing_from_train = sorted(set(validation_features) - set(train_features))
    if missing_from_validation or missing_from_train:
        raise ValueError(
            "Train/validation feature columns do not match. "
            f"Missing from validation: {missing_from_validation}; "
            f"missing from train: {missing_from_train}"
        )
    if target not in train.columns or target not in validation.columns:
        raise ValueError(f"Target column '{target}' must exist in both files.")
    return train_features


def bh_adjust(p_values: Iterable[float]) -> np.ndarray:
    """Benjamini-Hochberg false-discovery-rate adjustment."""
    p = np.asarray(list(p_values), dtype=float)
    q = np.full(p.shape, np.nan, dtype=float)
    valid = np.isfinite(p)
    pv = p[valid]
    if pv.size == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(ranked)
    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    q[valid] = restored
    return q


def write_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def clean(value):
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value) if np.isfinite(value) else None
        if isinstance(value, (np.bool_,)):
            return bool(value)
        if isinstance(value, Path):
            return str(value)
        raise TypeError(f"Cannot JSON-encode {type(value)}")

    path.write_text(json.dumps(content, indent=2, default=clean), encoding="utf-8")


def safe_corr(a: pd.Series, b: pd.Series, method: str) -> tuple[float, float]:
    from scipy.stats import pearsonr, spearmanr

    pair = pd.concat([a, b], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pair) < 3 or pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
        return np.nan, np.nan
    if method == "pearson":
        result = pearsonr(pair.iloc[:, 0], pair.iloc[:, 1])
    elif method == "spearman":
        result = spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
    else:
        raise ValueError("method must be 'pearson' or 'spearman'")
    return float(result.statistic), float(result.pvalue)
