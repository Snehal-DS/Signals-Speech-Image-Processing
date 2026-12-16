# Content Change Log

**Working Copy:** `submission/Research_Article_Draft.docx`  
**Source Manuscript (Preserved Unchanged):** `<LOCAL_PROJECT_PATH>\Prompts\Final Draft\SS&I  Edited.docx`

## Preserved Sections (Textually Unchanged)
- **Title, Authors, Keywords**
- **Abstract** (original 3 paragraphs preserved verbatim; 1 new paragraph appended)
- **1. Introduction** (all paragraphs preserved verbatim)
- **2. Related Work and Research Gap** (`2.1 Related work`, `2.2 Research gap` — all paragraphs preserved verbatim)
- **3. Data and Methods** (`3.1`–`3.7` — all paragraphs preserved verbatim)
- **4. Results** (`4.1`–`4.6` — all paragraphs and tables preserved verbatim)
- **5. Discussion** (`5.1`–`5.4` — all existing paragraphs preserved verbatim)
- **References** (all 28 existing references preserved verbatim)

## Added Content
1. **Abstract (1 new paragraph appended before `1. Introduction`):** Summarizes the extended 30-run pilot comparison (all-feature SVR MAE = 0.7052 vs. 56-feature SVR MAE = 0.7162) and the frozen all-feature SVR evaluation on the three official test partitions (`NISQA_TEST_FOR`, `NISQA_TEST_LIVETALK`, `NISQA_TEST_P501`).
2. **Section `3.8 Full-Corpus Extraction and Frozen Test Protocol` (3 paragraphs added before `4. Results`):** Documents the 12,500 simulated development clips, 3 official test partitions, 74-feature extraction, preflight overlap checks, frozen RBF-SVR protocol, and non-blindness disclosure.
3. **Section `4.7 Extended Pilot Baselines, Subset Sweep, and Official Test Evaluation` (3 paragraphs + 1 table added before `5. Discussion`):** Reports the extended pilot results (MAE 0.7052 vs. 0.7162), the 3-row official test table, and interpretation of negative/weak R² and domain shift.
4. **Section `5.4 Limitations` (1 paragraph appended before `7. Conclusion`):** Documents unverified speaker/source independence, non-blind preflight inspection of test MOS descriptives, and untested reduced-feature models on official test sets.

## Removed / Consolidated Subsections
- **`6. Next Steps`:** Removed as a standalone future-work section because Tasks C–G are now completed; remaining future work (speaker-independent validation and strictly blind evaluation of compact subsets) was consolidated into `7. Conclusion`.

## Modified Existing Sections
- **`7. Conclusion`:** Updated to reflect completed Tasks C–G, consolidated future work (2 concise lines), and ensured zero citations.
- **`8. End Matter` (`Data Availability Statement`):** Updated with a clean author-facing placeholder (`[Insert public GitHub repository URL before submission]`) without exposing local Windows paths.
