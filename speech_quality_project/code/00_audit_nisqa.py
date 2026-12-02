from pathlib import Path
import pandas as pd

# Setting the dataroot path as the extracted Dataset folder - NISQA_Corpus.zip.
DATA_ROOT = Path(r"D:\Btech Rsrcs\Sem 5 SK\Sig,Spch&Img\Project\Dataset\NISQA_Corpus\NISQA_Corpus")

# Listing all the CSV's and no assumtions are made regarding the filenames or their layout
csv_files = sorted(DATA_ROOT.rglob("*.csv"))
print(f"Found {len(csv_files)} CSV files")

for csv_path in csv_files:
    try:
        frame = pd.read_csv(csv_path, nrows=5)
        print("\nFILE:", csv_path.relative_to(DATA_ROOT))
        print("COLUMNS:", list(frame.columns))
        print(frame.head(3).to_string(index=False))
    except Exception as error:
        print("Could not read", csv_path, "➡️", repr(error))

# Count the audio files. Takes large time for a larger dataset folder.
audio_files = [p for p in DATA_ROOT.rglob("*")
               if p.suffix.lower() in [".wav", ".flac", ".ogg", ".mp3"]]
print(f"\nFound {len(audio_files)} audio files")
print("Example audio paths:")
for path in audio_files[:10]:
    print(path.relative_to(DATA_ROOT))


