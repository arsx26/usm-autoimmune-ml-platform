# November 2026 Fix Plan — Stakeholder Feedback (Oct 6 + Oct 29)

**Context:** Development started January 2026. A demo was shown in April 2026, at
which point we were still waiting on (1) real usable data — only 1 CSV was
provided, PDFs were sourced externally by us, (2) UI/UX comments, (3) real usable
data, and (4) flow comments from the stakeholders. The demo was well received and
a document handoff was promised, but the stakeholders did not respond again until
November 2026 (7 months later), via two rounds of feedback (Oct 6 data-cleaning
report, and Oct 29 consolidated list of 7 issues).

**Plan:** fix what we can before the next meeting (6 days out from Nov 10 2026),
show them what's working on a clean account, hand it over for their own trial,
then scope the rest based on their comments.

Next meeting: **6 days from 2026-11-10**.

---

## Status legend
- ✅ **Fixed** — code changed, done in this pass
- 🟡 **Partial / needs their input** — real gap, but needs a decision from them before more work is justified
- ⛔ **Not started** — net-new feature or out of scope for this pass

---

## 1. Data Cleaning Error ✅ Fixed

**Reported:** Data cleaning fails even with default settings (demo'd Oct 6, 2026).

**Root cause:** `app/services/staging_preprocessing_service.py` called
`Series.mode()` unconditionally on any categorical/object-dtype column with
missing values — regardless of which cleaning method the user picked. Columns
loaded from the JSONB staging table (`import_preview_staging`) can contain
dict/list values (e.g. nested OCR/NER extraction output), which makes
`mode()` raise `TypeError: unhashable type`. This hit the "default settings"
path too, not just edge cases.

**Fix:** Added `_safe_mode()` helper that stringifies unhashable values before
computing mode, with a safe fallback instead of raising. Applied at all three
call sites: `clean_selected_rows()`, `handle_missing_values()`, and
`_aggregate_merge()` (same bug family, same file).

**Files changed:**
- `app/services/staging_preprocessing_service.py`

---

## 2. Access to a Trainable Model 🟡 Partial — real end-to-end run completed, found real bugs

**2026-11-11 update:** ran the actual recovered dataset (109 real patients,
`data/AAM-SLE-E_real_data_DB_BACKUP_2026-11-11.xlsx`) through the live
platform end-to-end as `testuser`: upload → labeling → prepare-dataset →
5 base models → stacking ensemble → feature importance → Clinical
Scorecard. Every endpoint responded with zero code changes - but the
results exposed real bugs, not just missing features:

- **Feature engineering explodes continuous labs into one-hot dummies.**
  ✅ **Fixed** (`app/ml/feature_engineering_pipeline.py`, commit `14d01ce`).
  Mixed-type lab columns (e.g. `"<2"`, `"+"`, numeric values in the same
  column) were treated as categorical instead of coerced to numeric; 61
  real columns became 2,052 engineered features. Fix: columns that are
  ≥60% numeric-coercible (after handling lab-report censoring prefixes
  like `<`/`>`) are now coerced to real numeric dtype instead of one-hot
  encoded. Verified live on the box: re-running the same real batch now
  produces 283-287 total features, not 2,052 - confirmed via
  `numeric_coerce_columns` in the prepare-dataset response (31 real lab
  columns now numeric) and `categorical_columns` now limited to genuinely
  categorical fields (+/- results, free-text diagnosis).
  **Still open, confirmed present even with the fix live:** LASSO still
  collapses to exactly 1 surviving feature (`other_sledai`) - but this is
  a *labeling-choice leakage* issue, not this bug: the demo target column
  was itself derived from `other_sledai` during this validation run, so
  LASSO correctly identifies it as perfectly correlated. A real demo needs
  a target that isn't derived from a feature still in the training set
  (e.g. `clinical_diagnosis_category` instead of an SLEDAI-threshold
  label) - flagged for the next pass, not yet done.
- **Stacking ensemble, `oof_auc`, and `test_auc` bugs** ✅ **Fixed**
  (`app/ml/training/base_models.py`, `app/api/endpoints/training.py`,
  commit `<pending>`). All four symptoms traced back to two root causes:
  - `_train_with_cv()` (the shared CV helper used by xgboost, lightgbm,
    random_forest, adaboost, svm, mlp, knn, decision_tree, and
    logistic_regression) always took `predict_proba(X_val)[:, 1]` -
    collapsing every model to a single "probability of class 1" number
    regardless of how many classes the target actually has. For a 3-class
    problem this fed the stacking meta-learner only 1/3 of the information
    per base model, which is almost certainly why the ensemble scored worse
    than chance (0.316 test accuracy) despite near-perfect base models.
    Fixed: now produces a full per-class probability matrix for multiclass
    targets, matching the pattern already used correctly by catboost/
    gradient_boosting/ridge/linear_discriminant.
  - `_calculate_auc()` never passed `multi_class='ovr'` to `roc_auc_score`,
    so it silently raised and returned 0.0 for any 3+ class target,
    regardless of model - this alone explains `oof_auc` always showing 0.0.
    `train_decision_tree`/`train_logistic_regression`'s own test-evaluation
    code also hardcoded `[:, 1]` with no multiclass branch (unlike
    xgboost/random_forest, which already branched correctly) - this
    explains why `test_auc` was 0.0 specifically for those two models.
  - Separately, `EnsembleTrainingRequest.batch_id` defaults to `None` and
    is always present as a dict key after `request.dict()`, so
    `params.get('batch_id', dataset_id[:8])` never fell back - producing
    the literal `"None_ensemble/..."` MinIO path whenever the caller didn't
    pass `batch_id` explicitly. Fixed with `params.get('batch_id') or
    dataset_id[:8]`.
  - The meta-weight enum bug (`"ModelName.XGBOOST"` instead of `"xgboost"`)
    was `BaseModelTrainingRequest.model_name` keeping the raw `ModelName`
    enum member through `request.dict()` instead of its `.value`, which then
    propagated into every downstream dict key. Normalized once at the top
    of `run_base_model_training`.
  - **Verified live** by retraining decision_tree/logistic_regression/
    xgboost/lightgbm/random_forest + the ensemble against the same real
    batch: `oof_auc` is now real for all 5 models (was 0.0 across the
    board); `test_auc` for decision_tree/logistic_regression is now 1.0
    (was 0.0); ensemble test accuracy is now 1.0 (was 0.316); meta-weight
    keys are plain strings with a healthy mix of positive/negative values
    (was all-negative with enum-repr keys); artifact path is
    `508b1c0b-..._ensemble/...` (was `None_ensemble/...`). Same labeling-
    leakage caveat as above still applies to the "1.0" number itself - the
    fix is to the mechanics, not to this demo dataset's target choice.
- Cosmetic, not yet fixed: saved model paths are prefixed `unknown_<modelname>`
  instead of the real model name, for every model (root cause:
  `dataset_metadata.get('batch_id', 'unknown')` at the base-model save path -
  same family of bug as the ensemble's `None_ensemble` issue, just not yet
  addressed here since base models already train and save successfully
  despite the cosmetic name).
- **`POST /ml/train/full-pipeline` was an unimplemented stub** ✅ **Fixed**
  (`app/api/endpoints/training.py`, `app/schemas/training.py`). It returned
  "Full pipeline training not yet implemented" with a fake job_id - getting
  a model trained meant manually sequencing prepare-dataset → N×base-model
  → ensemble (7+ separate calls). The request schema also had no `batch_id`
  field at all, so there was no way to tell it which dataset to use even if
  it had been implemented. Fixed: added `batch_id`/`min_events_per_patient`
  to the request schema, and implemented `run_full_pipeline()` as a single
  background task that calls the same dataset-generation, base-model, and
  ensemble logic the individual endpoints already use (no duplicated ML
  code) - one model failing doesn't sink the whole run, it's just excluded
  from the ensemble; the ensemble step is skipped with a clear message if
  fewer than 2 models succeed. **Verified live:** one `POST
  /train/full-pipeline` call with 5 models took 15 seconds end-to-end
  (dataset generation → 5 base models → ensemble, all completed) and
  returned `dataset_job_id`, `base_model_job_ids`, `ensemble_job_id` in the
  job's result - a doctor or demo operator now gets one button, not 7 calls.

**Clean final validation run (all fixes above applied):** re-ran the full
pipeline with a non-leaky target - `labels_kidney_involvement`, auto-labeled
from `urinary_protein` via `/labeling/auto-label` (label_type=`kidney`),
independent of the features actually used for prediction. One
`POST /train/full-pipeline` call, 17 seconds, real results:
- LASSO selected 5 clinically sensible features (not a circular one):
  `other_acr`, `lab_results_c3`, `lab_results_wbc`,
  `lab_results_urine_protein_quantification`,
  `lab_results_24-hour_urine_protein_quantification` - all plausible kidney-
  involvement markers.
- Base models: AUC 0.73-0.78, test accuracy 0.55-0.73 across xgboost/
  lightgbm/random_forest/decision_tree/logistic_regression - realistic
  numbers for 109 patients, not suspicious 1.0s.
- Ensemble: oof_auc 0.88, test_auc 0.79, test_accuracy 0.64 - a genuine, if
  modest, improvement from stacking, with sensible meta-weights.
- Feature importance (`GET /ml/feature-importance/by-job/{id}`) returned
  real ranked features for the base model and real meta-weights for the
  ensemble, both correctly.
- Clinical Scorecard (`POST /ml/scorecard/by-job`) on the random_forest
  base model: `predicted_class: "Lupus-nephritis"` (real label, not
  "Class_1"), risk score 27.4, risk group "Moderate Risk", full probability
  distribution across all 3 real class names, real per-feature contribution
  breakdown. This is what a doctor would actually see.

**New bug found during this clean run, not yet fixed:** Clinical Scorecard
on an **ensemble** job fails (`"Failed to generate scorecard: 'decision_tree'"`).
`ClinicalScorecardService` passes raw patient features straight to the
ensemble's `predict_proba()`, but `StackingEnsemble.predict_proba()` expects
a dict of each base model's own predictions, not raw features - it's a
different calling convention the scorecard service was never adapted for.
Scorecard on individual base models works correctly; scorecard on the
ensemble model does not. Flagged, not fixed this pass.

**What's still genuinely needs their input:** sample size target, static
artifact vs. live retrain, shared vs. per-doctor demo account - unchanged
from before.

**Original finding:**

**Reported:** Doctors want access to an already-trainable model to evaluate
binning effectiveness with limited data, and to test core functionality.

**Finding:** No pretrained/demo model exists anywhere in the codebase — every
path (including the Clinical Scorecard feature where binning is actually
exercised) requires a `model_name`/`job_id` from a completed full training
run first. Dataset size is not actually a hard blocker in validation (only a
warning under 100 samples) — the real gate is "must fully train before you
can see anything."

**What we're doing for this pass:** Running one real training job end-to-end
on existing data (the 1 CSV + any OCR-processed PDFs), on a clean account, so
there's a concrete, inspectable artifact to hand over — deliberately on a
small dataset, since that's what the platform's low-data design is meant to
demonstrate.

**Needs their input before further work:**
- What sample size should the demo realistically target?
- Static artifact to inspect, or something they can retrain live themselves?
- Single shared demo account, or something reusable per doctor?

---

## 3. Feature Importance View Not Clickable ✅ Fixed

**Reported:** Feature Importance view isn't clickable; want to click into all
experiments, or at least their own data.

**Root cause:** `FeatureImportancePage.jsx` rendered entirely hardcoded mock
data — rows showed a chevron implying drill-down but had no `onClick` at all,
and the disease/model dropdowns updated state that nothing read. Separately,
the dashboard widget (`FeatureImportancePanel.jsx`) was wired to call
`GET /ml/global-importance/{modelId}`, which never existed on the backend, so
it silently fell back to hardcoded mock numbers on every load; it also read
`latestModel.id`, but the backend field is `model_id`, so the call was broken
twice over.

**Fix:**
- Added a new backend capability: `GET /ml/feature-importance/by-job/{job_id}`
  reads the model's own `feature_importances_`/`coef_` straight off the saved
  MinIO artifact (fast — no per-patient SHAP computation needed). For stacking
  ensembles, which don't expose per-biomarker importance, it returns the
  meta-learner's per-base-model weights instead, clearly labeled — not
  fabricated feature values.
- Added `GET /ml/global-importance/{model_id}` as a thin alias over the same
  logic, matching the path/shape the dashboard widget's existing (dead)
  integration already expected, so that pre-written code now actually works.
- Rebuilt `FeatureImportancePage.jsx` to list the user's own completed
  training jobs (via the existing, already-scoped `/ml/training-history`),
  make them clickable, and show real ranked features for whichever one is
  selected. Added a working CSV export; "Recalculate" now re-fetches live.
- Fixed `FeatureImportancePanel.jsx`'s two dead "View All" buttons to
  navigate to the full page, and replaced its hardcoded "Model Trained: 1
  hour ago" / fabricated dataset name with real data (or an honest empty
  state when there's no trained model yet).
- Fixed the `latestModel.id` → `latestModel.model_id` bug in
  `DashboardPage.jsx` that was silently breaking the existing call.

**Files changed:**
- `app/api/endpoints/explainability.py`
- `frontend/src/pages/FeatureImportancePage.jsx`
- `frontend/src/components/dashboard/FeatureImportancePanel.jsx`
- `frontend/src/pages/DashboardPage.jsx`
- `frontend/src/services/api.js`

**Scope note:** cross-user visibility ("see how all uploaded data appears"
for everyone, not just their own) was not built — the ask was ambiguous
between that and "at least see our own," and per-user scoping is what the
rest of the platform already does. Flagged for their input.

---

## 4. Data Preparation Flow & Error Handling 🟡 Partial — dead-ends fixed, policy question still open

**Reported:** No "Next" button/status indicator during Data Preparation
stages; errors don't halt the process until the very end (training fails).

**Finding:**
- If a user runs the four individual preprocessing steps (filtration /
  imputation / winsorization / standardization) instead of the one-click
  "Quick Start" button, `preprocessingStep` never reaches `'complete'`, so
  the "Next" button never renders — silent dead end
  (`frontend/src/pages/DataPreparationPage.jsx`).
- The Validation tab had no explicit "Next" button at all; the only
  progression path was an Enter-keypress handler, with no visible
  on-screen affordance if the user didn't know to press Enter.
- Backend validation (`app/services/ml_data_validator.py`) treats most data
  problems as warnings only (`can_proceed: True`), so a bad dataset can reach
  model `.fit()` time before failing — matches the reported behavior.

**Fixed (the dead-ends only):**
- `isPreprocessingComplete` now also passes when all 4 individual step
  reports exist (not just when Quick Start was used), so the "Next: Feature
  Engineering" button appears either way.
- Added a visible "Next: Summary" button on the Validation tab, shown
  whenever validation has already passed — same condition the old Enter-key
  shortcut used, just now with a button instead of a hidden keyboard-only
  path.

**Still needs their input before touching further (deliberately untouched):**
should "Next" appear per-step, or only after the full pipeline (today's
Quick Start behavior)? And should a hard stop apply to any validation issue,
or only above some severity? No severity/`can_proceed` logic was changed —
deferred to their comments rather than guessing twice.

**Files changed:**
- `frontend/src/pages/DataPreparationPage.jsx`

---

## 5. Collaborative Group Workspace ⛔ Not started — net-new feature

**Reported:** Shared workspace for the team to upload data, see others'
uploads, and train collaboratively — said to be part of the original plan.

**Finding:** Confirmed fully absent, not partially built. No `Group` /
`Team` / `Workspace` concept anywhere in the data model — `User` has only a
flat `role` string, and every resource (`datasets`, `uploaded_files`,
`training_jobs`, etc.) is owned by a single `user_id` with no sharing
mechanism at all.

**Needs their input:** confirm where this was documented as in-scope
originally, and what the actual collaboration need is (shared datasets?
shared training runs? just visibility into teammates' uploads?) before
scoping new tables/migrations.

---

## 6. Binning Section 🟡 Partial — same gate as #2, plus one labeling bug found

**Reported:** Binning section seems not fully integrated.

**Finding:** The binning implementation itself (`app/ml/scorecard/dynamic_binning.py`)
is real and complete — 5 strategies, not a stub. But it's wired into exactly
one feature: Clinical Scorecard, which itself requires an existing trained
model (same gate as item #2). It's never used by the main training/feature
engineering pipeline.

**2026-11-11 update:** ran it for real via `POST /ml/scorecard/by-job` on
the model trained in item #2's test run. It works - real risk score (65.5),
risk group ("High Risk"), risk level, clinical recommendation text, and
feature-level contribution breakdown all came back correctly. One bug
found and **now fixed**: `predicted_class` was returning `"Class_1"`
instead of the real label ("Moderate"). Root cause: `dataset_generator.py`
computes the real `class_mapping` (e.g. `{"Mild": 0, "Moderate": 1,
"Severe": 2}`) during `prepare-dataset`, but `training.py` never copied it
into the per-model metadata saved to MinIO for either base models or the
stacking ensemble - so `ClinicalScorecardService` always read an empty
mapping and fell back to `f"Class_{idx}"`. Fixed by adding `class_mapping`
and `label_encoder_classes` to both `save_model(...)` calls in
`app/api/endpoints/training.py`. Verified live: a fresh scorecard call now
returns `"predicted_class": "Moderate"` and a `probability_distribution`
keyed by `"Mild"/"Moderate"/"Severe"` instead of `"Class_0"/"Class_1"/"Class_2"`.

**Not attempted further this pass** — exposing binning as a standalone
sandbox feature independent of full training is effectively the same ask
as #2 ("access to a trainable model"), so it's deferred to the same
conversation rather than solved twice.

---

## 7. Data Processing Code for Ethical Clearance 🟡 Ready to send, pending format confirmation

**Reported:** Need the data processing code/documentation for an ethical
clearance application.

**What we have:** a compiled list of the ingestion → schema validation →
Layer-5 cleaning → anonymization → provenance → Layer-6 ML preprocessing/
feature-engineering/binning pipeline, file by file, with a one-line
description of what each does. Costs nothing to send — independent of the
rest of this fix pass, and may be blocking something on their end.

**Needs confirmation:** do they need raw source files, a written pipeline
description/diagram, or both — and is there an IRB/ethics template dictating
the level of detail required?

---

## Before the meeting

- [ ] Clean up the demo account's training history (no stuck/failed jobs
      visible) before handing it over.
- [ ] Run one real training job on existing data so Feature Importance has
      something to show.
- [ ] Send the ethics-clearance file list ahead of the meeting, independent
      of the rest.
- [ ] Walk through the platform ourselves end-to-end before they do, to
      catch anything else that would be a dead end on first contact.
