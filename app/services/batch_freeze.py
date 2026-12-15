"""
Batch freezing (Phase 2: Prevent) under a FREEZE-ON-TRAIN policy.

Once a model trains on a batch, that batch's content must not change in place --
otherwise the model can no longer be reproduced and silently suffers train/serve
skew (the c3/wbc incident: relabeling after training changed the labeled subset,
so LASSO re-selected a different feature set).

This module answers "is this batch frozen?" and provides a guard that mutation
endpoints call before changing a batch's rows. The escape hatch is to FORK the
batch (see POST /pipeline-runs/{batch_id}/fork), which copies the rows into a
new batch the caller can freely edit.

Derived lock, NO MIGRATION: a batch is frozen iff some BASE_MODEL / ENSEMBLE
training job references a dataset-generation job whose params.batch_id == batch.
We never add a column; the lock is computed from existing job rows.
"""
import logging
from typing import Optional

from fastapi import HTTPException, status

from app.models.training_job import TrainingJob, JobType

logger = logging.getLogger(__name__)


def _dataset_jobs_for_batch(db, batch_id: str) -> list:
    """Dataset-generation job ids whose source batch is `batch_id`."""
    bstr = str(batch_id)
    try:
        # Fast path: filter in SQL on the JSON params column (Postgres).
        rows = (
            db.query(TrainingJob.job_id)
            .filter(
                TrainingJob.job_type == JobType.DATASET_GENERATION,
                TrainingJob.params["batch_id"].astext == bstr,
            )
            .all()
        )
        return [r[0] for r in rows]
    except Exception:
        # Fallback: load dataset-gen jobs and filter in Python.
        jobs = (
            db.query(TrainingJob)
            .filter(TrainingJob.job_type == JobType.DATASET_GENERATION)
            .all()
        )
        return [j.job_id for j in jobs if (j.params or {}).get("batch_id") == bstr]


def get_batch_lock(db, batch_id: str) -> dict:
    """
    Is this batch frozen (a model was trained on it)?

    Returns {frozen: bool, model_count: int, model_names: [str],
             promoted: bool, dataset_job_ids: [str]}.
    """
    empty = {"frozen": False, "model_count": 0, "model_names": [],
             "promoted": False, "dataset_job_ids": []}
    if not batch_id:
        return empty

    ds_ids = _dataset_jobs_for_batch(db, batch_id)
    if not ds_ids:
        return empty

    model_jobs = (
        db.query(TrainingJob)
        .filter(
            TrainingJob.job_type.in_([JobType.BASE_MODEL, JobType.ENSEMBLE]),
            TrainingJob.dataset_id.in_(ds_ids),
        )
        .all()
    )
    if not model_jobs:
        return empty

    names = []
    for m in model_jobs:
        nm = m.model_name or (m.job_id[:8] if m.job_id else "model")
        if nm not in names:
            names.append(nm)
    return {
        "frozen": True,
        "model_count": len(model_jobs),
        "model_names": names,
        "promoted": any(getattr(m, "is_promoted", False) for m in model_jobs),
        "dataset_job_ids": ds_ids,
    }


def get_frozen_batches(db, batch_ids) -> set:
    """
    Bulk variant of get_batch_lock for listing endpoints: given many batch ids,
    return the subset that are frozen, in a constant number of queries (not N).
    """
    ids = [str(b) for b in batch_ids if b]
    if not ids:
        return set()

    # batch_id -> [dataset_job_id], for the batches asked about
    ds_jobs = (
        db.query(TrainingJob.job_id, TrainingJob.params)
        .filter(TrainingJob.job_type == JobType.DATASET_GENERATION)
        .all()
    )
    want = set(ids)
    dsjob_to_batch = {}
    for job_id, params in ds_jobs:
        b = (params or {}).get("batch_id")
        if b in want:
            dsjob_to_batch[job_id] = b
    if not dsjob_to_batch:
        return set()

    # dataset job ids that have a model trained on them
    model_ds_ids = {
        r[0] for r in db.query(TrainingJob.dataset_id)
        .filter(
            TrainingJob.job_type.in_([JobType.BASE_MODEL, JobType.ENSEMBLE]),
            TrainingJob.dataset_id.in_(list(dsjob_to_batch.keys())),
        )
        .all()
        if r[0]
    }
    return {dsjob_to_batch[dsid] for dsid in model_ds_ids if dsid in dsjob_to_batch}


def assert_batch_mutable(db, batch_id: str) -> None:
    """
    Guard for any endpoint about to change a batch's rows in place.

    Raises HTTP 409 if the batch is frozen (a model was trained on it), with a
    message that points to forking as the way forward. No-op if the batch isn't
    frozen or can't be resolved.
    """
    lock = get_batch_lock(db, batch_id)
    if not lock["frozen"]:
        return
    names = ", ".join(lock["model_names"][:5]) or "a trained model"
    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={
            "error": "batch_frozen",
            "message": (
                f"This dataset is frozen because {lock['model_count']} model(s) "
                f"were trained on it ({names}). Changing its data in place would "
                f"make those models impossible to reproduce. Fork the dataset to "
                f"a new copy to make changes."
            ),
            "model_count": lock["model_count"],
            "model_names": lock["model_names"],
            "promoted": lock["promoted"],
            "fork_endpoint": f"/api/v1/pipeline-runs/{batch_id}/fork",
        },
    )


def batch_id_for_record(db, record_id: str) -> Optional[str]:
    """Resolve the committed batch a FlexibleDatasetWide record belongs to, for
    guards on record-scoped mutation endpoints (label assign / bulk-assign)."""
    from app.models.flexible_data import FlexibleDatasetWide

    row = (
        db.query(FlexibleDatasetWide.import_batch_id)
        .filter(FlexibleDatasetWide.record_id == record_id)
        .first()
    )
    return str(row[0]) if row and row[0] else None
