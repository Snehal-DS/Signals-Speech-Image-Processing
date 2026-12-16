# Pilot execution outputs: Tasks C–F

These results were generated from the existing pilot feature tables. They are not full-corpus, speaker-independent, or final-test results. The external validation partition is the same 150-row pilot split for Tasks D and F; it is used for development evaluation and must not be treated as an untouched test set.

Each `task_*` folder contains the exact command (`command.txt`), captured console output (`run.log`), exit/timing record (`status.txt`), and actual configuration (`config.json`). An error log is emitted if a command fails; all four runs exited successfully, so no error logs were needed.

- `task_c/`: EDA/statistical CSVs and six figures in `figures/`.
- `task_d/`: metrics, predictions, and five fitted model pipelines in `models/`.
- `task_e/`: all-feature XAI ranking, run notes, and SHAP summary figure.
- `task_f/`: combined ranking, subset metrics, and long-form validation predictions.
- `task_g/full_features/`: full 10,000/2,500 simulated development feature tables and three separate official test tables (FOR, LIVETALK, P501).
- `task_g/preflight_test_*/`: schema/sample-overlap preflight JSONs, commands and logs for each official test dataset.
- `task_g/final_test_evaluation/`: frozen all-feature SVR, per-dataset official test metrics and predictions. `attempt1/` preserves the first import-path failure; the corrected run is recorded at the folder root. Test MOS descriptives were inspected during setup before protocol freeze, so the evaluation was not fully blind.
- `task_g/extraction_config.json`, `official_metadata_audit.json`, and `official_metadata_overlap.csv`: source partition, extraction settings, metadata fields and exact path/reference overlap checks.
- `task_g/extraction_run.log`, `extraction_status.txt`, `extract_full_partitions.py`, and `create_execution_copy.py`: extraction provenance and code.

Each successful task folder contains its exact command, configuration, log and exit status. See `EXECUTION_REPORT.md` for the consolidated Tasks B–G record, verified metrics, article implications and limitations. No speaker-independent claim is supported because row-level speaker/source IDs are unavailable.
