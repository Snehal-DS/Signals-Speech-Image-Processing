import re
from pathlib import Path

source = Path(r"<LOCAL_PROJECT_PATH>\src\feature_extraction_and_baseline.py")
target = Path("final_execution/task_g/extract_full_partitions.py")
text = source.read_text(encoding="utf-8")
root = r"<LOCAL_NISQA_CORPUS_PATH>"
text = re.sub(r'DATA_ROOT = Path\(r"[^"]+"\)', lambda _: f'DATA_ROOT = Path(r"{root}")', text, count=1)
text = re.sub(r'TRAIN_CSV = DATA_ROOT / "[^"]+" / "[^"]+"', 'TRAIN_CSV = DATA_ROOT / "NISQA_TRAIN_SIM" / "NISQA_TRAIN_SIM_file.csv"', text, count=1)
text = re.sub(r'VAL_CSV = DATA_ROOT / "[^"]+" / "[^"]+"', 'VAL_CSV = DATA_ROOT / "NISQA_VAL_SIM" / "NISQA_VAL_SIM_file.csv"', text, count=1)
text = re.sub(r'MAX_TRAIN_FILES: int \| None = \d+', 'MAX_TRAIN_FILES: int | None = None', text, count=1)
text = re.sub(r'MAX_VAL_FILES: int \| None = \d+', 'MAX_VAL_FILES: int | None = None', text, count=1)
out = r"<LOCAL_PROJECT_PATH>\speech_quality_analysis\final_execution\task_g\full_features"
text = re.sub(r'OUTPUT_DIR = Path\("[^"]+"\)', lambda _: f'OUTPUT_DIR = Path(r"{out}")', text, count=1)
head, sep, _ = text.partition('def main() -> None:')
if not sep:
    raise SystemExit("main() marker not found")
replacement = '''def main() -> None:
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
'''
target.write_text(head + replacement, encoding="utf-8")
print(target)
