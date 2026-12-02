from pathlib import Path

# Root directory where you extracted the NISQA dataset.
DATASET_ROOT = Path(
    r"D:\Btech Rsrcs\Sem 5 SK\Sig,Spch&Img\Project\Dataset\NISQA_Corpus"
)

print("Searching for NISQA CSV files...\n")

if not DATASET_ROOT.exists():
    print(f"Dataset folder does not exist: {DATASET_ROOT}")
else:
    csv_files = sorted(DATASET_ROOT.rglob("*.csv"))

    if not csv_files:
        print("No CSV files found. Check your dataset extraction.")
    else:
        print(f"Found {len(csv_files)} CSV file(s):\n")

        for file in csv_files:
            print(file)