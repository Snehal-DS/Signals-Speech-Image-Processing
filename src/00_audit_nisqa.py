from pathlib import Path
import pandas as pd

# Point this at the extracted NISQA corpus directory.
DATA_ROOT = Path(r"<LOCAL_NISQA_CORPUS_PATH>")

# Inspect CSV files without assuming a particular directory layout.
csv_files = sorted(DATA_ROOT.rglob("*.csv"))
print(f"Found {len(csv_files)} CSV files")

for csv_path in csv_files:
    try:
        preview = pd.read_csv(csv_path, nrows=5)
        print("\nFILE:", csv_path.relative_to(DATA_ROOT))
        print("COLUMNS:", list(preview.columns))
        print(preview.head(3).to_string(index=False))
    except Exception as error:
        print(f"Could not read {csv_path}: {error!r}")

# Counting files can take a while on a large corpus.
audio_files = [p for p in DATA_ROOT.rglob("*")
               if p.suffix.lower() in {".wav", ".flac", ".ogg", ".mp3"}]
print(f"\nFound {len(audio_files)} audio files")
print("Example audio paths:")
for path in audio_files[:10]:
    print(path.relative_to(DATA_ROOT))


