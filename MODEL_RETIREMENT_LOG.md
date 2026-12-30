# Model Retirement Log

Manual record of clinically-promoted models retired from clinical use.
(Interim record until the audit-trail export feature, roadmap item #6, is built.)

---

## 2026-12-18 — Retired 7 models for row-index data leakage

**Reason:** All 7 then-promoted models were trained on a feature matrix that
included `other_row_number_in_original_upload` — a row-index/ordering column,
not a biomarker. A row's position in the source file carries no clinical signal;
its presence inflated reported evaluation metrics (it appeared as the #2 feature
on the dashboard). This is a label/data-leakage artifact, so the headline
AUC/accuracy below are **not trustworthy**.

**Fix:** `app/ml/training/dataset_generator.py` now excludes row-index/ordering
columns (`row_number`, `row_num`, `index`, `unnamed:0`, `*_index`) from features.
Verified on fresh dataset generation: feature count 93 → 91, `row_number`
excluded.

**Action taken:** The 7 models below were **demoted** (removed from clinical use)
— not deleted, so they remain available for audit and comparison. Replacements
must be **retrained leak-free** and pass **Clinical Review sign-off** before any
return to clinical use (no auto-promotion).

**Known clinical-use gap:** after this demotion there are **0 models in clinical
use** until leak-free replacements are trained and signed off.

### Retired models (inflated metrics — do not trust)

| job_id | model | type | dataset target | reported test_auc | reported test_acc |
|---|---|---|---|---|---|
| 64baf5a7 | logistic_regression | base | organ_involvement | 0.808 | 0.579 |
| aee8081c | xgboost | base | organ_involvement | 0.701 | 0.632 |
| 714cb943 | random_forest | base | organ_involvement | 0.726 | 0.711 |
| 1f230e43 | ensemble | ensemble | (see note) | 0.690 | 0.421 |
| f23c2d5c | ensemble | ensemble | disease_classification | 0.816 | 0.667 |
| bf9ebbc1 | random_forest | base | disease_classification | 0.748 | 0.692 |
| 4a5ee0fb | xgboost | base | disease_classification | 0.696 | 0.667 |

### Retrain complications (to resolve during rebuild)
- Ensemble `1f230e43` references base models `0c0ee0cb` and `aab1f3a3` that were
  **not** themselves promoted — a faithful rebuild must retrain those too.
- Ensemble `1f230e43` has an internal inconsistency: its dataset
  (`79787537`) was generated for target `labels_organ_involvement`, but the
  ensemble's own params say `target_column = labels_disease_classification`.
  Recommend rebuilding this ensemble deliberately rather than replaying the
  inconsistent config.

### Replacement models

| retired job_id | model | replaced by (new job_id) | status |
|---|---|---|---|
| bf9ebbc1 | random_forest (disease) | `2d12bc7e` | leak-free draft — awaiting sign-off |
| 4a5ee0fb | xgboost (disease) | `9099220a` | leak-free draft — awaiting sign-off |
| f23c2d5c | ensemble (disease) | `e3266847` | leak-free draft (test_auc 0.809, meta=logistic_regression) — awaiting sign-off |
| 64baf5a7 | logistic_regression (organ) | **none — task dropped** | see below |
| aee8081c | xgboost (organ) | **none — task dropped** | see below |
| 714cb943 | random_forest (organ) | **none — task dropped** | see below |
| 1f230e43 | ensemble (organ) | **none — task dropped** | see below |

---

## 2026-12-21 — Deeper leakage found; organ-involvement task retired

While verifying the leak-free retrains, the `row_number` fix **unmasked** further
leakage. The leakage guard (`app/ml/training/dataset_generator.py`) was extended
to also exclude:
- **Patient/admission identifiers** — `hospitalization_number`, `admission_number`,
  `visit_number`, `patient_number`, `medical_record`, `mrn` (same memorisation
  failure as a row index).
- **PII used as features** — `contact_information`, phone, email, address,
  patient/full name. (These were being fed to the organ model — a privacy issue
  as well as leakage.)
- **Free-text `clinical_diagnosis_*`** one-hots — the diagnosis text names the
  diagnosis/organs, so it encodes the label rather than measuring a biomarker.
  (Scoped to `clinical_diagnosis` so temporal features like `time_since_diagnosis`
  are kept.)

### Disease-classification (kept)
Retrained leak-free and biomarker-only: `2d12bc7e` (rf, test_auc **0.782**) and
`9099220a` (xgb, test_auc **0.713**). Honest numbers; drafts awaiting Clinical
Review sign-off. (Losing `clinical_diagnosis` moved AUC from ~0.80 to ~0.78,
confirming the models were not leaning on it.)

### Organ-involvement (retired, no replacement)
Even after removing identifiers, PII, and `clinical_diagnosis`, organ models still
scored **~0.99 AUC**. Root cause is **not** a droppable column — the task is
**definitionally circular** on this dataset: the features that define organ
involvement are also inputs (`urine_protein`/`urinary_protein_*` = renal
involvement; `cytopenia`/`platelets`/`lymphocytes` = hematologic involvement),
plus `other_sledai` is a composite disease-activity score that includes organ
domains. Predicting organ involvement from the labs that define it is not a
genuine prediction task.

**Decision (2026-12-21):** retire the organ-involvement models entirely and keep
only disease-classification (the Zhu et al. paper-faithful task). Organ drafts
from the retrain rounds are left **unpromoted** and will be removed in the
job-purge cleanup. No organ models are in clinical use.

## Registry cleanup (2026-12-21)

The researcher registry (`Syarifah`, user 5) had accumulated **46 completed
models**, of which only three were leak-free. The rest polluted the
Explainability / Comparison / Registry views (the Explainability picker sorts by
AUC, so AUC-1.0 junk models trained on 1–2 leaky features such as `other_sledai`
floated to the top and the page auto-loaded a 1-feature "model").

**Kept (3 leak-free, 53-feature, biomarker-only disease models):**

| model_id | algorithm | test_auc |
|---|---|---|
| `e3266847` | stacking_ensemble | 0.809 |
| `2d12bc7e` | random_forest | 0.782 |
| `9099220a` | xgboost | 0.713 |

**Deleted (43 unpromoted models):** the 17 AUC-1.0 leaky experiments (1–10
features), the earlier **retired 93-feature disease models** (`f23c2d5c`,
`bf9ebbc1`, `4a5ee0fb`) and 91-feature pre-guard intermediates, the organ drafts,
and assorted 2/5/8/10/33-feature experiments. FK references
(`forked_from_job_id`, `pipeline_runs.feature_selection_job_id`,
`pipeline_runs.training_job_id`) were nulled before hard-delete. Other users'
models were left untouched. MinIO artifacts for deleted models remain as
orphaned objects (registry/UI read from the DB, so views are clean).

**Job table purge (2026-12-21):** 13 stuck `RUNNING`/`PENDING` jobs (zombies —
base-model training is synchronous and its dataset cache is wiped on restart)
were marked `FAILED`, then all **59 `FAILED`** jobs were hard-deleted (FK-safe).
Only `COMPLETED` jobs remain. Still **0 models promoted** — the 3 leak-free
drafts await Clinical Review sign-off (researcher must Promote them first).
