import json
from itertools import combinations
from pathlib import Path

import pandas as pd

ROOT = Path(r"<LOCAL_NISQA_CORPUS_PATH>")
OUT = Path("final_execution/task_g")
PARTITIONS = [
    "NISQA_TRAIN_SIM",
    "NISQA_VAL_SIM",
    "NISQA_TEST_FOR",
    "NISQA_TEST_LIVETALK",
    "NISQA_TEST_P501",
]
frames = {}
summary = {}
for name in PARTITIONS:
    path = ROOT / name / f"{name}_file.csv"
    df = pd.read_csv(path)
    frames[name] = df
    speaker_fields = [
        col for col in df.columns
        if any(term in col.lower() for term in ("speaker", "spk", "talker", "recording_id"))
    ]
    summary[name] = {
        "metadata_path": str(path),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "speaker_or_recording_identifier_columns": speaker_fields,
        "source_values": (
            sorted(df["source"].dropna().astype(str).unique().tolist())
            if "source" in df else None
        ),
        "language_values": (
            sorted(df["lang"].dropna().astype(str).unique().tolist())
            if "lang" in df else None
        ),
        "missing_mos": int(df["mos"].isna().sum()),
        "missing_degraded_path": int(df["filepath_deg"].isna().sum()),
        "unique_degraded_paths": int(df["filepath_deg"].nunique()),
    }

rows = []
for a, b in combinations(PARTITIONS, 2):
    left, right = frames[a], frames[b]
    for col in ("filepath_deg", "filename_deg", "filepath_ref", "filename_ref"):
        if col in left and col in right:
            av = set(left[col].dropna().astype(str))
            bv = set(right[col].dropna().astype(str))
            rows.append({
                "partition_a": a,
                "partition_b": b,
                "field": col,
                "overlap_count": len(av & bv),
            })
    if "source" in left and "source" in right:
        av = set(left["source"].dropna().astype(str))
        bv = set(right["source"].dropna().astype(str))
        rows.append({
            "partition_a": a,
            "partition_b": b,
            "field": "source_dataset_label",
            "overlap_count": len(av & bv),
            "shared_values": "|".join(sorted(av & bv)),
        })

pd.DataFrame(rows).to_csv(OUT / "official_metadata_overlap.csv", index=False)
(OUT / "official_metadata_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("Wrote official_metadata_audit.json and official_metadata_overlap.csv")
