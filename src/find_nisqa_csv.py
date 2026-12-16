from pathlib import Path

DATASET_ROOT = Path(
    r"<NISQA_CORPUS_ROOT>"
)

if not DATASET_ROOT.exists():
    print(f"Dataset folder does not exist: {DATASET_ROOT}")
else:
    csv_files = sorted(DATASET_ROOT.rglob("*.csv"))
    if not csv_files:
        print("No CSV files found. Check the dataset extraction.")
    else:
        print(f"Found {len(csv_files)} CSV file(s):")
        for csv_path in csv_files:
            print(csv_path)
