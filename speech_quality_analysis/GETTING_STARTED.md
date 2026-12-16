START HERE
==========
1. Copy your current development_results folder into this project folder.
2. Open a terminal at this folder.
3. Activate your existing Anaconda environment: conda activate superclass
4. Install dependencies: pip install -r requirements.txt
5. Read README.md, then docs/CONCEPTS_AND_DECISIONS.md.
6. Run Task B only:
   python scripts/01_dataset_audit.py --data-dir development_results --out-dir analysis_results/audit
7. Inspect audit_report.txt, audit_summary.json and feature_integrity.csv.
8. Do not proceed to Task C until source/speaker overlap limitations are understood.
