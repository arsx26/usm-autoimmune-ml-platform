# Batch Freezing & Versioning Safeguard — Design Draft

**Status:** Phases 1, 2 & 3 implemented · retention policy still open for research-team / SME review
**Author:** Platform engineering
**Related:** Dataset-persistence fix in `_regenerate_dataset_for_job` (serving-side), `dataset_versions.py` (existing version infra)

---

## 0. Decision & implementation status (2026-12-14)

- **Freeze policy chosen: FREEZE-ON-TRAIN.** A batch is considered frozen the
  moment any model trains on it, so *every* trained model — not only promoted
  ones — stays reproducible. (Alternative considered: freeze-on-promote; rejected
  because experimental models that inform a decision would still be irreproducible.)
- **Phase 1 (Detect) is implemented and live** — no DB migration:
  - `app/services/batch_fingerprint.py` — deterministic SHA256 content
    fingerprint of a batch's source rows + a cheap row-count fast path for
    drift checks.
  - `run_dataset_generation` (training.py) captures the baseline fingerprint
    (`source_fingerprint`, `captured_at_train: true`) into the dataset job's
    result JSONB at generation time.
  - `/review/summary` returns a per-model `data_integrity` verdict
    (`verified` / `drifted` / `unverified`); the clinician Clinical Review card
    shows a subtle, factual integrity note.
  - **Existing models** (trained before today) correctly report `unverified` —
    their data was never fingerprinted; they are **not** back-filled, because the
    one batch in use (`4c1a1ed5`) is the known-mutated one and baselining its
    current state would mis-label a corrupted batch as clean. Serving is already
    protected by the persisted-artifact load. Fingerprinting protects every model
    trained from now on.
- **Phase 2 (Prevent) is implemented and live** — no DB migration:
  - `app/services/batch_freeze.py` — derived lock: a batch is frozen iff a
    BASE_MODEL/ENSEMBLE job references a dataset-generation job whose
    params.batch_id == batch. `assert_batch_mutable()` raises **HTTP 409** (with
    the blocking models named + a pointer to fork); `get_frozen_batches()` is a
    bulk, O(1)-query variant for list views.
  - Guard wired into every in-place content mutation of a committed batch:
    `/labeling/assign`, `/labeling/bulk-assign`, `/labeling/batch-assign`,
    `/labeling/auto-label`. (The actual incident was relabeling after training.)
  - Escape hatch already existed: `POST /pipeline-runs/{batch_id}/fork` copies
    the rows into a new, editable batch — the guard's 409 points there.
  - `GET /pipeline-runs` now returns a `frozen` flag per run for UI badges.
  - `POST /pipeline-runs/{batch_id}/start-monitoring` — opt-in: a researcher
    confirms a pre-tracking batch is in its intended state; it snapshots the
    current content as a post-hoc baseline (`captured_at_train: false` →
    integrity shows `monitoring`, never `verified`). Never overwrites a real
    train-time baseline.
- **Phase 3 (Version UX) — implemented 2026-12-14.**
  - `GET /pipeline-runs/{batch_id}/lock` returns `{frozen, model_count,
    model_names, promoted, monitoring}` independently of whether a PipelineRun
    row exists (source batches that produced models often have none, so the
    assemble endpoint 404s for them). `_assemble` also carries `lock` when a run
    row does exist.
  - DataPreparation (ML-prep workflow) shows a frozen banner on the selected
    batch: a lock icon, "This dataset is frozen", the blocking model names, an
    "In clinical use" badge when a promoted model depends on it, a "Monitoring
    on" badge once a baseline exists, a **Fork to edit** button (switches the
    workflow to the new editable copy), and a **Start monitoring** button (shown
    only while monitoring is off).
  - Labeling actions that hit the 409 guard now surface the backend's readable
    `batch_frozen` message (and light up the banner) instead of a generic error.
  - Verified live as researcher Syarifah on batch `4c1a1ed5` (7 models, promoted,
    monitoring) and on `77b59cbf` (3 models, not promoted, not monitored): both
    banner variants render, correct badges/buttons, 0 JS errors.
- **start-monitoring was run on `4c1a1ed5`** (2026-12-14) at the user's request:
  4 dataset jobs baselined, so the 4 clinical-use models now read `monitoring`
  (was `unverified`) in Clinical Review.
- **Retention policy still open** — how long frozen batches + their MinIO
  training splits are kept for audit. To define with the SME. See §5 / §7.

---

## 1. Problem

A promoted model's training data was silently changed out from under it.

Concretely: models were trained on batch `4c1a1ed5` with a 5-feature LASSO set
(incl. `lab_results_c3`, `lab_results_wbc`). The batch was later edited (more
records imported). Because the serving path *regenerated* the dataset from the
batch's current rows, LASSO re-ran against the changed data and selected a
**different** feature set that dropped c3/wbc. Nothing errored — the model just
quietly received the wrong features (0-filled), i.e. **train/serve skew**.

We already closed the *serving* hole: `_regenerate_dataset_for_job` now loads
the **frozen training split** persisted to MinIO at generation time instead of
regenerating. That makes scoring/explanation correct again.

**But the underlying governance gap remains:** a batch that a promoted model
depends on can still be mutated in place. The live batch no longer matches what
the model learned from, there is no record that it drifted, and the next model
trained on that batch inherits the ambiguity. This document proposes making
training data **immutable-once-used**, with drift **detectable** and edits
routed through **versioning**.

## 2. Current state (what exists)

- A "batch" = the set of `FlexibleDatasetWide` rows sharing an `import_batch_id`
  (`app/models/flexible_data.py`). Rows carry a JSONB `data` blob and can be
  appended, edited (`is_edited`, `edit_history`), or soft-deleted (`is_deleted`).
- `forked_from_batch_id` already exists on the row model — the data model
  **already supports forking** a batch into a new one.
- `dataset_versions.py` already provides version lineage, tags, and
  promote-to-production — but it is **advisory**; nothing forces its use, and
  nothing links "this batch is frozen because model X depends on it."
- A model → its data: `TrainingJob.dataset_id` → dataset-generation job →
  `params.batch_id`. The dataset job already persists the exact split
  (`minio_path`) and `feature_names`.

## 3. Principles

1. **Training data is immutable once a model is trained on it.** A batch that
   any `BASE_MODEL`/`ENSEMBLE` job references becomes read-only.
2. **Edits create a new version, never mutate the frozen one.** Use the existing
   fork mechanism: editing a frozen batch produces a new `import_batch_id`
   (child), leaving the model's batch untouched.
3. **Drift is always detectable.** A content fingerprint is stored at training
   time and re-checked on serving; any mismatch is surfaced, not swallowed.
4. **Backwards compatible.** Serving already loads the frozen split, so these
   safeguards are about *governance and auditability*, not fixing live scoring.

## 4. Mechanism

### 4.1 Content fingerprint (detect)

At dataset generation (`run_dataset_generation` in `training.py`), compute a
deterministic hash of the source batch and store it on the dataset job:

```python
# canonical, order-independent fingerprint of the batch's contents
def batch_fingerprint(rows) -> str:
    items = sorted(
        (r.record_id, json.dumps(r.data, sort_keys=True, separators=(",", ":")))
        for r in rows if not r.is_deleted
    )
    h = hashlib.sha256()
    for rid, blob in items:
        h.update(rid.encode()); h.update(b"\x00"); h.update(blob.encode()); h.update(b"\x1e")
    return h.hexdigest()
```

Store `batch_fingerprint` + `batch_row_count` in the dataset job `result`
(JSONB — **no schema migration**). This is Phase 1 and is pure addition.

### 4.2 Drift detection (surface)

On the serving/governance path (e.g. `review.py` summary, or a nightly check),
recompute the current batch fingerprint and compare to the stored one. On
mismatch, surface a clear flag:

> ⚠️ *The source data for `random_forest` has changed since it was trained
> (batch `4c1a1ed5`: 109 rows now vs. 68 at training). Scores still use the
> frozen training split, but the live batch no longer matches this model.*

This turns today's silent skew into an explicit, auditable signal for the SME.

### 4.3 Freeze flag + mutation guard (prevent)

Add a lightweight lock keyed by `import_batch_id`. Two options:

- **Option A (no migration):** a `batch_locks` concept stored as a row in an
  existing JSONB/settings table, or derived on the fly: a batch is "locked" iff
  `exists(TrainingJob where job_type in (BASE_MODEL, ENSEMBLE) and
  dataset_job.params.batch_id == this_batch)`. Derived-on-the-fly needs no new
  state at all and is self-maintaining.
- **Option B (migration):** add `is_frozen BOOLEAN` + `frozen_reason`,
  `frozen_at` to the batch (or a dedicated `dataset_batches` table). Explicit,
  queryable, slightly more work.

**Recommendation: start with Option A derived check** (zero migration, always
correct), upgrade to Option B if an explicit queryable flag is needed for UI.

The mutation endpoints that write to `FlexibleDatasetWide` for a batch — row
append/edit/soft-delete and re-import — call a single guard:

```python
def assert_batch_mutable(db, import_batch_id):
    if _batch_is_used_by_a_model(db, import_batch_id):
        raise HTTPException(409, detail={
            "error": "batch_frozen",
            "message": "This batch is used by a trained model and is read-only. "
                       "Fork it to a new version to make changes.",
            "fork_endpoint": "POST /api/v1/datasets/{batch_id}/fork",
        })
```

### 4.4 Fork-on-edit (the escape hatch)

Editing a frozen batch is not blocked outright — it is **redirected**. A
`fork` operation (building on `forked_from_batch_id`) copies the rows to a new
`import_batch_id`, applies the edit there, and leaves the original intact. New
models train on the fork; the old model keeps its provenance.

## 5. Rollout plan

| Phase | Change | Risk | Migration |
|---|---|---|---|
| **1 — Detect** ✅ | Compute + store batch fingerprint at generation; surface drift warning in review summary | Low (additive) | None (JSONB) |
| **2 — Prevent** ✅ | `assert_batch_mutable` guard on the labeling batch-mutation endpoints; derived lock | Medium (changes write behavior) | None (Option A) |
| **3 — Version UX** ✅ | Frozen badge + Fork-to-edit / Start-monitoring buttons on the ML-prep workflow; `GET .../lock` endpoint | Medium | None (derived lock, no column) |

Each phase is independently shippable and valuable on its own. Phase 1 alone
would have caught this incident.

## 6. Touch points (implementation map)

- **Fingerprint + store:** `app/api/endpoints/training.py :: run_dataset_generation`
  (after `_extract_base_features`), store in the dataset job `result`.
- **Drift check + surface:** `app/api/endpoints/review.py` summary builder;
  compare stored vs. recomputed fingerprint.
- **Mutation guard:** wrap the `FlexibleDatasetWide` writers — row edit / append /
  delete / re-import endpoints (`flexible_preview.py`, `labeling.py`,
  `pipeline_runs.py`) with `assert_batch_mutable`.
- **Fork:** `POST /pipeline-runs/{batch_id}/fork` copies rows under a new
  `import_batch_id` and sets `forked_from_batch_id`.
- **Phase 3 UI:** `GET /pipeline-runs/{batch_id}/lock`; frozen banner +
  Fork/Start-monitoring in `frontend/src/pages/DataPreparationPage.jsx`;
  `pipelineRunAPI.getLock` / `.startMonitoring` in `frontend/src/services/api.js`.

## 7. Non-goals / open questions

- Not changing how models are scored (already fixed via the frozen split).
- Should a batch freeze on **train** or only on **promote**? Recommended: freeze
  on train (any model depending on it), since even non-promoted models need
  reproducibility for comparison. SME to confirm.
- Retention: frozen batches + their MinIO splits must be retained for the audit
  window; define a policy with the SME.
