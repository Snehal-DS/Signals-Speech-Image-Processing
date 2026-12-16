"""Pilot experiment for explainable feature selection in NISQA speech-quality assessment.

This script is intentionally conservative:
- It uses the official NISQA simulated train and validation partitions.
- It predicts the human MOS score first. MOS is a supplied target; it does not
  require us to invent an eight-class mapping from distortion metadata.
- It performs statistical screening and XAI ranking inside the training partition.
- It evaluates models on the official validation partition only after selection.

Before running, inspect the CSV files and update the path/column settings below.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import f_regression, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.multitest import multipletests

# ---------------------------------------------------------------------------
# 1. CONFIGURATION: change these paths to match your extracted NISQA folder.
# ---------------------------------------------------------------------------
DATA_ROOT = Path(r"<LOCAL_NISQA_CORPUS_PATH>")
TRAIN_CSV = DATA_ROOT / "NISQA_TRAIN_SIM" / "NISQA_TRAIN_SIM_file.csv"
VAL_CSV = DATA_ROOT / "NISQA_VAL_SIM" / "NISQA_VAL_SIM_file.csv"

# Verify that the training metadata exists before starting the pipeline.
if not TRAIN_CSV.is_file():
    raise FileNotFoundError(
        f"Training metadata CSV does not exist:\n{TRAIN_CSV}\n"
        "Check TRAIN_CSV in the configuration section."
    )

print(f"Training metadata found: {TRAIN_CSV}")

# The official NISQA repository uses these example column names. Confirm them
# against your local CSV before running. Do not guess a different target column.
FILE_COL = "filepath_deg"
TARGET_COL = "mos"

# If your metadata is one combined CSV instead of two separate files, set
# TRAIN_CSV and VAL_CSV to the same file, then set DB_COL and the values below.
DB_COL = "db"
TRAIN_DB_VALUE: str | None = None  # e.g. "NISQA_TRAIN_SIM"
VAL_DB_VALUE: str | None = None    # e.g. "NISQA_VAL_SIM"

# Set this to a verified speaker/group column if the metadata provides one.
# Leave as None if there is no such column. Never use a guessed group identifier.
SPEAKER_COL: str | None = None

# Pilot mode keeps the first run manageable. Set either value to None to use the
# entire official partition. Pilot metrics are preliminary and must be labelled so.
MAX_TRAIN_FILES: int | None = None
MAX_VAL_FILES: int | None = None

TARGET_SAMPLE_RATE = 16_000
N_FFT = 2_048
HOP_LENGTH = 512
N_MFCC = 13
EPS = 1e-10
SEED = 42
MAX_STAGE_A_FEATURES = 40
FINAL_TOP_K = 20
OUTPUT_DIR = Path("final_execution/task_g/full_features")


# ---------------------------------------------------------------------------
# 2. DATASET AUDIT HELPERS
# ---------------------------------------------------------------------------
def inspect_csv(csv_path: Path) -> None:
    """Print columns, sample rows, missing values, and likely label fields."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    frame = pd.read_csv(csv_path)
    print(f"\n--- {csv_path.name} ---")
    print(f"Rows: {len(frame):,}")
    print("Columns:", list(frame.columns))
    print("First three rows:")
    print(frame.head(3).to_string(index=False))
    print("Missing values:")
    print(frame.isna().sum().sort_values(ascending=False).head(12).to_string())
    print("Potential target columns:", [c for c in frame.columns if c.lower() in {
        "mos", "noi", "col", "dis", "loud", "mos_pred"
    }])


def load_partition(csv_path: Path, split_name: str, db_value: str | None) -> pd.DataFrame:
    """Load one partition and retain rows with a valid numeric MOS target."""
    frame = pd.read_csv(csv_path)

    # A single combined CSV can contain several datasets. Filter by `db` only
    # when the user supplies a verified partition value.
    if db_value is not None:
        if DB_COL not in frame.columns:
            raise KeyError(f"DB_COL={DB_COL!r} is absent from {csv_path.name}")
        frame = frame.loc[frame[DB_COL].astype(str) == db_value].copy()

    for required in (FILE_COL, TARGET_COL):
        if required not in frame.columns:
            raise KeyError(
                f"Required column {required!r} is absent. Available columns: {list(frame.columns)}"
            )

    frame[TARGET_COL] = pd.to_numeric(frame[TARGET_COL], errors="coerce")
    frame = frame.dropna(subset=[FILE_COL, TARGET_COL]).copy()
    frame["_partition"] = split_name

    # Random sampling is used only to make the first pilot fast. The final run
    # must set the limit to None and use the complete official partitions.
    limit = MAX_TRAIN_FILES if split_name == "train" else MAX_VAL_FILES
    if limit is not None and len(frame) > limit:
        frame = frame.sample(n=limit, random_state=SEED).copy()

    return frame.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. AUDIO PATH RESOLUTION AND FEATURE EXTRACTION
# ---------------------------------------------------------------------------
def build_audio_index(root: Path) -> dict[str, list[Path]]:
    """Index audio basenames once so relative CSV paths can be resolved safely."""
    audio_extensions = {".wav", ".flac", ".ogg", ".mp3"}
    index: dict[str, list[Path]] = {}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in audio_extensions:
            index.setdefault(path.name.lower(), []).append(path)
    return index


def resolve_audio_path(raw_path: Any, root: Path, csv_parent: Path,
                       audio_index: dict[str, list[Path]]) -> Path:
    """Resolve an absolute or relative path without silently choosing duplicates."""
    raw = str(raw_path).strip().strip('"').strip("'")
    candidate = Path(raw)

    direct_candidates = [candidate]
    if not candidate.is_absolute():
        direct_candidates.extend([root / candidate, csv_parent / candidate])

    for possible in direct_candidates:
        if possible.exists() and possible.is_file():
            return possible.resolve()

    # Metadata can contain paths from the machine used when the corpus was built.
    # In that case, a basename match can work, but only when it is unique.
    matches = audio_index.get(candidate.name.lower(), [])
    if len(matches) == 1:
        return matches[0].resolve()
    if len(matches) > 1:
        raise RuntimeError(
            f"Ambiguous audio basename {candidate.name!r}: "
            f"{[str(p) for p in matches[:5]]}. Resolve this path manually."
        )
    raise FileNotFoundError(f"Could not resolve audio path from metadata: {raw}")


def _mean_std(values: np.ndarray) -> tuple[float, float]:
    """Return stable summary statistics for a non-empty 1-D feature sequence."""
    values = np.asarray(values, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(values)), float(np.std(values))


def extract_audio_features(audio_path: Path) -> dict[str, float]:
    """Convert one waveform into a fixed-length, interpretable feature vector.

    The signal is resampled to a common rate and converted to mono. We then
    compute waveform, short-time energy, spectral, and MFCC descriptors.
    Each frame-wise descriptor is summarized by its mean and standard deviation.
    """
    # librosa performs decoding, mono conversion, and resampling in one step.
    # The same policy is applied to every file so feature values are comparable.
    y, sr = librosa.load(str(audio_path), sr=TARGET_SAMPLE_RATE, mono=True)
    if y.size == 0:
        raise ValueError("Audio file contains no samples")

    # Very short files can cause edge cases in STFT / delta calculations.
    # Padding keeps the signal valid without changing its original content.
    minimum_length = N_FFT
    if y.size < minimum_length:
        y = np.pad(y, (0, minimum_length - y.size))

    # Time-domain summaries describe amplitude and waveform behaviour.
    peak = float(np.max(np.abs(y)))
    global_rms = float(np.sqrt(np.mean(np.square(y)) + EPS))
    features: dict[str, float] = {
        "wave_mean": float(np.mean(y)),
        "wave_std": float(np.std(y)),
        "wave_abs_mean": float(np.mean(np.abs(y))),
        "wave_peak": peak,
        "wave_global_rms": global_rms,
        "wave_crest_factor": float(peak / (global_rms + EPS)),
    }

    # Frame-level time descriptors.
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT,
                                              hop_length=HOP_LENGTH)[0]
    for name, values in (("rms", rms), ("zcr", zcr)):
        features[f"{name}_mean"], features[f"{name}_std"] = _mean_std(values)

    # STFT magnitude gives a time-frequency representation for spectral features.
    magnitude = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH)) + EPS
    centroid = librosa.feature.spectral_centroid(S=magnitude, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=magnitude, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(S=magnitude, sr=sr, roll_percent=0.85)[0]
    flatness = librosa.feature.spectral_flatness(S=magnitude)[0]

    for name, values in (
        ("spectral_centroid", centroid),
        ("spectral_bandwidth", bandwidth),
        ("spectral_rolloff85", rolloff),
        ("spectral_flatness", flatness),
    ):
        features[f"{name}_mean"], features[f"{name}_std"] = _mean_std(values)

    # Spectral entropy summarizes how spread the spectral energy is across bins.
    power = np.square(magnitude)
    probability = power / (np.sum(power, axis=0, keepdims=True) + EPS)
    entropy = -np.sum(probability * np.log(probability + EPS), axis=0)
    features["spectral_entropy_mean"], features["spectral_entropy_std"] = _mean_std(entropy)

    # Spectral flux measures the frame-to-frame change in normalized spectra.
    normalized = magnitude / (np.linalg.norm(magnitude, axis=0, keepdims=True) + EPS)
    if normalized.shape[1] > 1:
        flux = np.sum(np.square(np.diff(normalized, axis=1)), axis=0)
    else:
        flux = np.array([0.0])
    features["spectral_flux_mean"], features["spectral_flux_std"] = _mean_std(flux)

    # MFCCs describe the broad spectral envelope. They are descriptors, not
    # direct physical measurements. We store mean and standard deviation per coefficient.
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    for index in range(N_MFCC):
        features[f"mfcc_{index + 1:02d}_mean"], features[f"mfcc_{index + 1:02d}_std"] = _mean_std(
            mfcc[index]
        )

    # Delta MFCCs describe changes in cepstral features over time.
    try:
        delta_mfcc = librosa.feature.delta(mfcc, order=1, mode="nearest")
        for index in range(N_MFCC):
            features[f"delta_mfcc_{index + 1:02d}_mean"], features[
                f"delta_mfcc_{index + 1:02d}_std"
            ] = _mean_std(delta_mfcc[index])
    except Exception as error:
        # Keep a failed derivative explicit. The imputer will handle these NaNs.
        warnings.warn(f"Could not calculate MFCC deltas for {audio_path.name}: {error}")
        for index in range(N_MFCC):
            features[f"delta_mfcc_{index + 1:02d}_mean"] = float("nan")
            features[f"delta_mfcc_{index + 1:02d}_std"] = float("nan")

    return features


def extract_partition(frame: pd.DataFrame, split_name: str,
                      audio_index: dict[str, list[Path]]) -> pd.DataFrame:
    """Extract features for all selected rows and record failures for inspection."""
    records: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    for row_number, row in frame.iterrows():
        try:
            path = resolve_audio_path(row[FILE_COL], DATA_ROOT,
                                      TRAIN_CSV.parent if split_name == "train" else VAL_CSV.parent,
                                      audio_index)
            feature_row = extract_audio_features(path)
            record = {
                "sample_id": path.stem,
                "audio_path": str(path),
                TARGET_COL: float(row[TARGET_COL]),
                **feature_row,
            }
            # Carry a verified speaker/group ID through extraction so the
            # internal ranking split can keep groups separate when available.
            if SPEAKER_COL is not None and SPEAKER_COL in row.index:
                record["speaker_group"] = row[SPEAKER_COL]
            records.append(record)
        except Exception as error:
            failures.append({
                "row": str(row_number),
                "metadata_path": str(row[FILE_COL]),
                "error": repr(error),
            })

        if (row_number + 1) % 50 == 0:
            print(f"{split_name}: processed {row_number + 1}/{len(frame)} metadata rows")

    if failures:
        pd.DataFrame(failures).to_csv(OUTPUT_DIR / f"{split_name}_failures.csv", index=False)
        print(f"{split_name}: {len(failures)} failures. See {split_name}_failures.csv")

    result = pd.DataFrame(records)
    if result.empty:
        raise RuntimeError(
            f"No audio features extracted for {split_name}. Check FILE_COL and DATA_ROOT."
        )
    result.to_csv(OUTPUT_DIR / f"{split_name}_features.csv", index=False)
    print(f"{split_name}: extracted {len(result)} clips and {result.shape[1] - 3} features")
    return result


# ---------------------------------------------------------------------------
# 4. METRICS AND SELECTION HELPERS
# ---------------------------------------------------------------------------
def safe_correlation(function: Any, observed: np.ndarray,
                     predicted: np.ndarray) -> float:
    """Return NaN rather than crashing when correlation is undefined."""
    if np.std(observed) < EPS or np.std(predicted) < EPS:
        return float("nan")
    return float(function(observed, predicted).statistic)


def statistical_screen(X_fit: pd.DataFrame, y_fit: pd.Series) -> tuple[list[str], pd.DataFrame]:
    """Rank features with F-regression and mutual information, then remove redundancy.

    F-regression measures linear association with MOS. Mutual information can
    detect broader dependence. Spearman correlation is used as a redundancy
    screen. All calculations use only an internal training subset.
    """
    f_values, p_values = f_regression(X_fit, y_fit)
    mi_values = mutual_info_regression(X_fit, y_fit, random_state=SEED)

    p_values = np.nan_to_num(p_values, nan=1.0, posinf=1.0, neginf=1.0)
    f_values = np.nan_to_num(f_values, nan=0.0, posinf=0.0, neginf=0.0)
    mi_values = np.nan_to_num(mi_values, nan=0.0, posinf=0.0, neginf=0.0)

    # Benjamini-Hochberg controls the expected false-discovery proportion
    # across the many individual feature tests.
    q_values = multipletests(p_values, method="fdr_bh")[1]
    screen = pd.DataFrame({
        "feature": X_fit.columns,
        "f_statistic": f_values,
        "p_value": p_values,
        "q_value_fdr_bh": q_values,
        "mutual_information": mi_values,
    })
    screen = screen.sort_values("mutual_information", ascending=False).reset_index(drop=True)

    # Greedy redundancy filter: keep high-MI features, but skip a candidate if
    # it is strongly correlated with a feature already retained.
    correlation = X_fit.corr(method="spearman").abs().fillna(0.0)
    selected: list[str] = []
    for feature in screen["feature"]:
        if not selected:
            selected.append(feature)
        else:
            maximum_correlation = correlation.loc[feature, selected].max()
            if maximum_correlation < 0.95:
                selected.append(feature)
        if len(selected) >= MAX_STAGE_A_FEATURES:
            break

    return selected, screen


def evaluate_regressor(name: str, model: Any, features: list[str],
                       X_train: pd.DataFrame, y_train: pd.Series,
                       X_val: pd.DataFrame, y_val: pd.Series) -> tuple[dict[str, Any], np.ndarray]:
    """Fit one model, evaluate it, and record training/inference time."""
    start = time.perf_counter()
    model.fit(X_train[features], y_train)
    train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    predictions = model.predict(X_val[features])
    inference_seconds = time.perf_counter() - start

    observed = y_val.to_numpy(dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    record = {
        "experiment": name,
        "n_features": len(features),
        "MAE": float(mean_absolute_error(observed, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(observed, predictions))),
        "R2": float(r2_score(observed, predictions)),
        "PLCC": safe_correlation(pearsonr, observed, predictions),
        "SRCC": safe_correlation(spearmanr, observed, predictions),
        "train_seconds": train_seconds,
        "validation_inference_seconds": inference_seconds,
        "inference_ms_per_clip": 1000.0 * inference_seconds / max(1, len(observed)),
    }
    return record, predictions


# ---------------------------------------------------------------------------
# 5. MAIN EXPERIMENT
# ---------------------------------------------------------------------------
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    partitions = {
        "train": TRAIN_CSV,
        "validation": VAL_CSV,
        "test_for": DATA_ROOT / "NISQA_TEST_FOR" / "NISQA_TEST_FOR_file.csv",
        "test_livetalk": DATA_ROOT / "NISQA_TEST_LIVETALK" / "NISQA_TEST_LIVETALK_file.csv",
        "test_p501": DATA_ROOT / "NISQA_TEST_P501" / "NISQA_TEST_P501_file.csv",
    }
    # Metadata paths were verified against DATA_ROOT. Resolve them directly;
    # do not scan or guess by basename.
    audio_index: dict[str, list[Path]] = {}
    summary = {}
    for split_name, metadata_path in partitions.items():
        inspect_csv(metadata_path)
        frame = load_partition(metadata_path, split_name, None)
        print(f"Selected {split_name} rows: {len(frame):,}", flush=True)
        table = extract_partition(frame, split_name, audio_index)
        summary[split_name] = {"metadata": str(metadata_path), "metadata_rows": len(frame),
                               "extracted_rows": len(table), "features": len(table.columns) - 3}
        if len(table) != len(frame):
            raise RuntimeError(f"Incomplete extraction for {split_name}: {len(table)} of {len(frame)}")
    (OUTPUT_DIR / "extraction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("All requested official simulated development and available test partitions extracted.")


if __name__ == "__main__":
    main()
