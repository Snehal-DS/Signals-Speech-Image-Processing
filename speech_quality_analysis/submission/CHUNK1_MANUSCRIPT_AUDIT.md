# CHUNK 1 — Manuscript Audit and Professor Feedback Analysis

**Audit Date:** 2026-12-08  
**Project Folder:** `<LOCAL_PROJECT_PATH>\speech_quality_analysis\`  
**Status:** Inspection and Planning Only (No manuscript edits performed)

---

## A. Latest Manuscript Identification

- **Authoritative Latest Draft:** `<LOCAL_PROJECT_PATH>\Prompts\Final Draft\SS&I  Edited.docx` (411 paragraphs, 2,168,044 bytes; contains teammate's rephrased text, numbered sections 1–8, and 28 references).
- **Earlier Drafts (Superseded):**
  - `<LOCAL_PROJECT_PATH>\NISQA_MOS_Regression_Frontiers format.docx` (302 paragraphs; unnumbered sections; earlier "Task and overview" Section 2.1).
  - `<LOCAL_PROJECT_PATH>\NISQA_MOS_Regression_Research_Article_First_Draft.docx`
  - `<LOCAL_PROJECT_PATH>\NISQA_MOS_Regression_Research_Article_Revised.docx`
- **Formatting Template & Guidelines:**
  - `<LOCAL_PROJECT_PATH>\Prompts\Final Draft\Frontiers_Template.docx`
  - `<LOCAL_PROJECT_PATH>\Prompts\Final Draft\Term_Paper_Writing_Guidelines_SolBridge.pptx` (13 slides)

---

## B. Existing Article Structure (`SS&I  Edited.docx`)

1. **Front Matter:** Title, Author/Affiliation (`¹ JW Kim College of Future Studies, Woosong University, Daejeon, South Korea`), Keywords
2. **Abstract**
3. **1. Introduction**
4. **2. Related Work and Research Gap**
   - **2.1 Related work**
   - **2.2 Research gap**
5. **3. Data and Methods**
   - **3.1 Task and block diagram**
   - **3.2 Data** (Pilot 500 train / 150 validation)
   - **3.3 Integrity checks**
   - **3.4 Acoustic features** (74 features)
   - **3.5 Two-stage feature selection**
   - **3.6 Models and feature configurations**
   - **3.7 Evaluation**
6. **4. Results**
   - **4.1 Hardware and metrics**
   - **4.2 The pilot data**
   - **4.3 Redundancy and scale among the features**
   - **4.4 What the two rankings found**
   - **4.5 Model results** (Pilot RF & SVR 5-run table)
   - **4.6 Comparison results** (Pilot compact vs. full-feature RF/SVR)
7. **5. Discussion**
   - **5.1 What the pilot suggests**
   - **5.2 Why the two rankings overlap but differ**
   - **5.3 Redundancy and physical scale**
   - **5.4 Limitations**
8. **6. Next Steps** (Lists planned Tasks C–G as future work)
9. **7. Conclusion** (Summarizes only the older 5-run pilot)
10. **8. End Matter** (Conflict of Interest, Author Contributions, Funding, Acknowledgments, Data Availability Statement)
11. **References** (28 entries)

---

## C. Exact Professor Feedback and Interpretation

No embedded Word comments (`word/comments.xml` is absent in `SS&I  Edited.docx`) were found. Distinguishing **explicit written guidelines** from **user-recalled verbal instructions**:

1. **Literature Review / Introduction:**
   - *User recollection:* Update the Literature Review section or merge it with the Introduction.
   - *Current manuscript:* `SS&I  Edited.docx` already has `2. Related Work and Research Gap` (`2.1 Related work`, `2.2 Research gap`) separate from `1. Introduction`.
2. **Skip Section 2.1 ("Task and Overview"):**
   - *User recollection:* Skip Section 2.1, titled "Task and Overview".
   - *Current manuscript:* In the earlier draft (`NISQA_MOS_Regression_Frontiers format.docx`), Section 2.1 was `Task and overview`. In `SS&I  Edited.docx`, that section became `3.1 Task and block diagram`.
3. **Consolidate Sections 4.4 and 4.5 with Conclusion (1–3 lines):**
   - *User recollection:* Sections 4.4 and 4.5 should be consolidated with the Conclusion at the end, summarized in ~1–3 lines.
   - *Note:* In `SS&I  Edited.docx`, `4.4` is "What the two rankings found" and `4.5` is "Model results", whereas `6. Next Steps` and `7. Conclusion` are at the end. In `Term_Paper_Writing_Guidelines_SolBridge.pptx` (Slide 10), Section 5 is Conclusion ("answer the research questions... No citations"). Consolidating future/next-steps & concluding remarks into `7. Conclusion` (and removing/condensing `6. Next Steps` since Tasks C–G are now executed) aligns with both.
4. **20+ References & Abstract/Introduction Citations:**
   - *Explicit written guideline:* `Term_Paper_Writing_Guidelines_SolBridge.pptx` (Slide 11) explicitly requires **`20+`** high-quality, verified references in LNCS style.
   - *Current manuscript:* `SS&I  Edited.docx` already has **28 references** (exceeding 20+).

---

## D. Sections That Must Remain Textually Unchanged

Per the critical manuscript preservation rule, existing wording in `SS&I  Edited.docx` through **Section 5** is **LOCKED** (no paraphrasing, grammar edits, technical rewrites, shortening, or terminology changes):
- **Abstract** (locked except if adding a brief sentence on completed full-corpus/test results if authorized later, without altering existing sentences)
- **1. Introduction**
- **2. Related Work and Research Gap** (`2.1`, `2.2`)
- **3. Data and Methods** (`3.1`–`3.7`)
- **4. Results** (`4.1`–`4.6`)
- **5. Discussion** (`5.1`–`5.4`)

---

## E. Proposed Treatment of the Literature Review

**Recommendation:** **Keep `2. Related Work and Research Gap` as a separate section** and only append any newly required literature citations/sentences without rewriting existing paragraphs.  
*Rationale:* `SS&I  Edited.docx` already separates `1. Introduction` and `2. Related Work and Research Gap`, and all existing text through Section 5 is locked. Keeping it separate is the least disruptive option and preserves the teammate's exact wording.

---

## F. Proposed Handling of Section 2.1

- In `SS&I  Edited.docx`, `2.1` is `Related work` (NOT "Task and Overview"; "Task and overview" was in the older unnumbered draft and is now `3.1 Task and block diagram`).
- **Action:** Do **not** delete `2.1 Related work`. Confirm with the user whether `3.1 Task and block diagram` should be kept or skipped, as `2.1` in the current draft is the Literature Review.

---

## G. Proposed Handling of Sections 4.4 and 4.5

- In `SS&I  Edited.docx`, `4.4` ("What the two rankings found") and `4.5` ("Model results") are core Results subsections (locked).
- **Action:** Preserve `4.4` and `4.5` in Results, and consolidate `6. Next Steps` (which is now largely completed by Tasks C–G) with `7. Conclusion` at the end, summarizing remaining future work (e.g., speaker-independent validation, untouched blind test for reduced-feature models) in 1–3 lines.

---

## H. Current Reference Count and Missing Literature Areas

- **Current Count:** **28 references** in `SS&I  Edited.docx` (already meets the `20+` requirement in `Term_Paper_Writing_Guidelines_SolBridge.pptx` Slide 11).
- **Potential Additions (if needed):** Official corpus/dataset license citations if required by `NISQA_Corpus` readmes (e.g., AusTalk, DNS, UKIRE, ITU-T P.501), and LNCS formatting verification.

---

## I. Experimental Evidence Available for New Writing

All values below are verified from `final_execution/EXECUTION_REPORT.md` and `execution_audit/EXECUTION_STATUS.md`:

- **Pilot Baselines & Subset Sweep (500 train / 150 validation, 74 features):**
  - All-feature RBF-SVR MAE: **0.7052** (`0.705229`), RMSE: `0.862176`, R²: `0.441146`
  - Best reduced-feature SVR (XAI top 75%, 56 features) MAE: **0.7162** (`0.716169`), RMSE: `0.883164`, R²: `0.413607`
  - 30 pilot subset/model runs completed (`final_execution/task_f/feature_subset_validation_metrics.csv`).
- **Official Test Evaluation (Frozen All-Feature RBF-SVR trained on 12,500 simulated development examples: 10,000 `NISQA_TRAIN_SIM` + 2,500 `NISQA_VAL_SIM`):**

| Test Dataset | Clips | MAE | RMSE | R² | PLCC | SRCC |
|---|---:|---:|---:|---:|---:|---:|
| `NISQA_TEST_FOR` | 240 | 0.6841 | 0.8725 | -0.0150 | 0.4334 | 0.3917 |
| `NISQA_TEST_LIVETALK` | 232 | 0.8097 | 1.0122 | -0.1625 | 0.3275 | 0.2973 |
| `NISQA_TEST_P501` | 240 | 0.7800 | 0.9896 | 0.0551 | 0.5215 | 0.5158 |

- **Verified Integrity & Scope Limitations:**
  - 74 features in all five feature tables (`NISQA_TRAIN_SIM`, `NISQA_VAL_SIM`, `NISQA_TEST_FOR`, `NISQA_TEST_LIVETALK`, `NISQA_TEST_P501`).
  - Zero detected sample-ID overlap between development and test datasets; zero exact degraded-audio and reference-file overlaps.
  - Speaker/source independence remains **UNVERIFIED** (no row-level speaker/recording IDs in official metadata).
  - Test MOS examples and descriptive statistics were inspected during preflight before protocol freeze; no test performance scores were used for model selection, but the evaluation was **not fully blind**.
  - Reduced-feature models were **not** evaluated on the three official test partitions.

---

## J. Proposed Missing or Incomplete Sections and Required Additions

1. **Methods (`3. Data and Methods`):** Append a brief subsection or paragraph documenting the full-corpus extraction (12,500 simulated development clips + 3 official test sets), preflight checks, and frozen all-feature SVR protocol.
2. **Results (`4. Results`):** Add the Task C–F pilot summary (all-feature SVR MAE 0.7052 vs. reduced-feature SVR MAE 0.7162) and the 3-row Official Test Evaluation table (`NISQA_TEST_FOR`, `NISQA_TEST_LIVETALK`, `NISQA_TEST_P501`).
3. **Discussion / Limitations (`5.4 Limitations`):** Append disclosures on weak/negative external R², unverified speaker/source independence, non-blind preflight inspection of test MOS descriptives, and that reduced-feature models were not tested on official test sets.
4. **Conclusion (`7. Conclusion`):** Rewrite/update to reflect completed Tasks C–G, remove outdated `6. Next Steps` (consolidating remaining future work into 1–3 lines), and ensure no citations appear in Conclusion.
5. **Data Availability (`8. End Matter`):** Include the GitHub/project repository link as required by `Term_Paper_Writing_Guidelines_SolBridge.pptx` Slide 12.

---

## K. Chunk-by-Chunk Execution Plan

- **Chunk 1 (Current):** Manuscript audit, professor feedback verification, and revision plan (`submission/CHUNK1_MANUSCRIPT_AUDIT.md`). **Complete.**
- **Chunk 2:** Confirm structural decisions with user (e.g., `3.1 Task and block diagram` handling) and prepare exact additive text blocks for Methods, Results, and Limitations without altering locked text.
- **Chunk 3:** Update `7. Conclusion` (consolidating `6. Next Steps` into 1–3 lines), `8. End Matter` (Data Availability), and verify LNCS reference formatting.
- **Chunk 4:** Final DOCX assembly into `Frontiers_Template.docx` / `SS&I  Edited.docx`, figure/table numbering check, and pre-submission checklist verification.
