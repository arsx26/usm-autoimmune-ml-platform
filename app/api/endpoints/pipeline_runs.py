"""
Pipeline Run Lookup API

Answers "which version of what produced this model": given a batch id,
assembles the dataset -> preprocessing -> labeling -> feature selection ->
trained model chain from the PipelineRun row and the TrainingJob rows it
references.

Also backs cross-researcher continuation (backlog #10): a Team-wide listing
of every batch with its owner and stage, and a fork endpoint that physically
copies another researcher's batch (plus whatever prep already happened to
it) into a brand-new batch owned by the caller, never touching the source.
"""
import copy
import uuid
from typing import Any, List, Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.api.deps import get_current_active_user, require_researcher_or_admin
from app.models.user import User
from app.models.pipeline_run import PipelineRun
from app.models.training_job import TrainingJob
from app.models.flexible_data import FlexibleDatasetWide
from app.services.pipeline_run_service import get_or_create_run, set_target_config, patch_feature_selection_summary

router = APIRouter()


class TargetConfigRequest(BaseModel):
    target_column: Optional[str] = None
    train_test_split: Optional[float] = None
    stratify_enabled: Optional[bool] = None


class FeatureSelectionConfirmRequest(BaseModel):
    final_features: List[str] = []
    mode: Optional[str] = None


def _job_summary(job: Optional[TrainingJob]) -> Optional[dict]:
    if job is None:
        return None
    return {
        "job_id": job.job_id,
        "job_type": job.job_type.value if job.job_type else None,
        "status": job.status.value if job.status else None,
        "model_name": job.model_name,
        "created_at": job.created_at,
        "completed_at": job.completed_at,
        "result": job.result,
    }


def _owner_display(user: Optional[User]) -> str:
    if user is None:
        return "Unknown User"
    return user.full_name or user.username


def _stage(run: PipelineRun) -> str:
    if run.training_job_id:
        return "trained"
    if run.labeling_summary or run.feature_selection_summary:
        return "prepped"
    return "uploaded"


@router.get("/pipeline-runs")
async def list_pipeline_runs(
    mine_only: bool = False,
    limit: int = 100,
    current_user: User = Depends(require_researcher_or_admin),
    db: Session = Depends(get_db),
):
    """Team-wide listing of every batch (default: everyone's), each row tagged
    with owner, stage reached (uploaded/prepped/trained), and fork lineage.
    Powers the Team / All Researchers page."""
    query = db.query(PipelineRun)
    if mine_only:
        query = query.filter(PipelineRun.created_by_id == current_user.id)
    runs = query.order_by(PipelineRun.created_at.desc()).limit(limit).all()

    owner_ids = {r.created_by_id for r in runs if r.created_by_id}
    source_batch_ids = {r.forked_from_batch_id for r in runs if r.forked_from_batch_id}

    source_runs_by_id = {}
    if source_batch_ids:
        source_runs = db.query(PipelineRun).filter(PipelineRun.batch_id.in_(source_batch_ids)).all()
        source_runs_by_id = {r.batch_id: r for r in source_runs}
        owner_ids |= {r.created_by_id for r in source_runs if r.created_by_id}

    users_by_id = {}
    if owner_ids:
        users_by_id = {u.id: u for u in db.query(User).filter(User.id.in_(owner_ids)).all()}

    row_counts = {}
    batch_ids = [r.batch_id for r in runs]
    if batch_ids:
        counts = (
            db.query(FlexibleDatasetWide.import_batch_id, func.count(FlexibleDatasetWide.id))
            .filter(FlexibleDatasetWide.import_batch_id.in_(batch_ids))
            .group_by(FlexibleDatasetWide.import_batch_id)
            .all()
        )
        row_counts = {str(batch_uuid): count for batch_uuid, count in counts}

    # Phase 2 freeze-on-train: which of these batches are frozen (a model was
    # trained on them)? Bulk-computed so the list stays O(1) queries.
    from app.services.batch_freeze import get_frozen_batches
    frozen_set = get_frozen_batches(db, batch_ids)

    results = []
    for r in runs:
        forked_from = None
        if r.forked_from_batch_id:
            src = source_runs_by_id.get(r.forked_from_batch_id)
            forked_from = {
                "batch_id": r.forked_from_batch_id,
                "dataset_label": src.dataset_label if src else None,
                "owner_name": _owner_display(users_by_id.get(src.created_by_id)) if src else None,
            }

        training_job = None
        if r.training_job_id:
            training_job = db.query(TrainingJob).filter(TrainingJob.job_id == r.training_job_id).first()

        results.append({
            "batch_id": r.batch_id,
            "dataset_label": r.dataset_label,
            "owner_id": r.created_by_id,
            "owner_name": _owner_display(users_by_id.get(r.created_by_id)),
            "is_mine": r.created_by_id == current_user.id,
            "stage": _stage(r),
            "forked_from": forked_from,
            "row_count": row_counts.get(r.batch_id, 0),
            "frozen": str(r.batch_id) in frozen_set,
            "created_at": r.created_at,
            "updated_at": r.updated_at,
            "training_job": _job_summary(training_job),
        })

    return {"runs": results, "total": len(results)}


@router.post("/pipeline-runs/{batch_id}/fork")
async def fork_pipeline_run(
    batch_id: str,
    current_user: User = Depends(require_researcher_or_admin),
    db: Session = Depends(get_db),
):
    """Physically copy another researcher's batch into a brand-new batch owned
    by the caller. Copies the rows' CURRENT data (so any labeling/preprocessing
    already baked into them comes along), plus the descriptive prep record on
    PipelineRun, without ever mutating the source batch - labeling writes into
    rows in place, so a shared-reference fork would let the two researchers'
    labeling collide on the same rows."""
    source_rows = db.query(FlexibleDatasetWide).filter(FlexibleDatasetWide.import_batch_id == batch_id).all()
    if not source_rows:
        raise HTTPException(status_code=404, detail=f"No uploaded data found for batch {batch_id}")

    # forked_from_batch_id is a FK into pipeline_runs.batch_id - batches
    # uploaded before this feature shipped (or via a path that doesn't stamp
    # one) may not have a row yet, so guarantee one exists before referencing it.
    get_or_create_run(db, str(batch_id), source_rows[0].created_by)

    new_batch_id = uuid.uuid4()
    for row in source_rows:
        db.add(FlexibleDatasetWide(
            record_id=row.record_id,
            dataset_type=row.dataset_type,
            dataset_name=row.dataset_name,
            dataset_version=row.dataset_version,
            data=copy.deepcopy(row.data),
            schema_definition=copy.deepcopy(row.schema_definition),
            dataset_source=row.dataset_source,
            import_batch_id=new_batch_id,
            import_method=row.import_method,
            is_normalized=row.is_normalized,
            data_quality_score=row.data_quality_score,
            missing_fields_count=row.missing_fields_count,
            created_by=current_user.id,
            forked_from_batch_id=batch_id,
        ))
    db.commit()

    source_run = db.query(PipelineRun).filter(PipelineRun.batch_id == str(batch_id)).first()
    source_label = (source_run.dataset_label if source_run else None) or "Dataset"

    new_run = PipelineRun(
        batch_id=str(new_batch_id),
        dataset_label=f"{source_label} (forked)",
        preprocessing_steps=(source_run.preprocessing_steps if source_run else None) or [],
        labeling_summary=source_run.labeling_summary if source_run else None,
        feature_selection_summary=source_run.feature_selection_summary if source_run else None,
        forked_from_batch_id=str(batch_id),
        created_by_id=current_user.id,
    )
    db.add(new_run)
    db.commit()

    return {
        "batch_id": str(new_batch_id),
        "forked_from_batch_id": str(batch_id),
        "row_count": len(source_rows),
    }


@router.post("/pipeline-runs/{batch_id}/start-monitoring")
async def start_monitoring_batch(
    batch_id: str,
    current_user: User = Depends(require_researcher_or_admin),
    db: Session = Depends(get_db),
):
    """Opt-in integrity monitoring for a batch whose models predate fingerprint
    tracking (freeze-on-train, Phase 1). The researcher confirms the batch is in
    its intended state; this snapshots its current content as the baseline so any
    later change is flagged. It is captured post-hoc (captured_at_train=false), so
    integrity shows as 'monitoring' (unchanged since monitoring began), never
    'verified' (which only a train-time baseline can claim). Existing train-time
    baselines are never overwritten."""
    from datetime import datetime, timezone
    from app.services.batch_fingerprint import compute_batch_fingerprint
    from app.services.batch_freeze import _dataset_jobs_for_batch

    fp = compute_batch_fingerprint(db, batch_id)
    if not fp:
        raise HTTPException(status_code=404, detail=f"No data found for batch {batch_id}")

    ds_job_ids = _dataset_jobs_for_batch(db, batch_id)
    if not ds_job_ids:
        raise HTTPException(
            status_code=409,
            detail="This batch has no dataset-generation job, so there is nothing to monitor yet.",
        )

    baseline = {
        **fp,
        "captured_at_train": False,
        "monitoring_started_by": current_user.id,
        "monitoring_started_at": datetime.now(timezone.utc).isoformat(),
    }

    jobs = db.query(TrainingJob).filter(TrainingJob.job_id.in_(ds_job_ids)).all()
    updated, skipped = 0, 0
    for j in jobs:
        res = dict(j.result or {})
        existing = res.get("source_fingerprint") or {}
        # Never clobber a real train-time baseline.
        if existing.get("captured_at_train"):
            skipped += 1
            continue
        res["source_fingerprint"] = baseline
        j.result = res  # reassign so the JSON column change is detected
        updated += 1
    db.commit()

    return {
        "batch_id": str(batch_id),
        "status": "monitoring",
        "row_count": fp["row_count"],
        "fingerprint": fp["fingerprint"][:16],
        "dataset_jobs_updated": updated,
        "dataset_jobs_skipped_train_baseline": skipped,
    }


@router.get("/pipeline-runs/{batch_id}/lock")
async def get_pipeline_run_lock(
    batch_id: str,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    """Freeze-on-train lock for a batch, independent of whether a PipelineRun row
    exists (a source batch that produced models may have no run row). Returns
    {frozen, model_count, model_names, promoted, monitoring}."""
    from app.services.batch_freeze import get_batch_lock

    lock = get_batch_lock(db, str(batch_id))
    monitoring = False
    for djid in lock.get("dataset_job_ids", []):
        dj = db.query(TrainingJob).filter(TrainingJob.job_id == djid).first()
        if dj and (dj.result or {}).get("source_fingerprint"):
            monitoring = True
            break
    out = {k: v for k, v in lock.items() if k != "dataset_job_ids"}
    out["monitoring"] = monitoring
    return out


@router.put("/pipeline-runs/{batch_id}/target-config")
async def save_target_config(
    batch_id: str,
    request: TargetConfigRequest,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    """Persist the Target tab's choices (backlog #5) so they survive a reload
    or show correctly when another researcher views this batch."""
    run = set_target_config(db, batch_id, request.dict(exclude_unset=True), current_user.id)
    return {"batch_id": run.batch_id, "target_config": run.target_config}


@router.put("/pipeline-runs/{batch_id}/feature-selection-confirm")
async def confirm_feature_selection(
    batch_id: str,
    request: FeatureSelectionConfirmRequest,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    """Persist the Feature Selection tab's confirmed final feature list
    (backlog #5), merged into feature_selection_summary without clobbering a
    prior LASSO run's alpha/threshold fields."""
    run = patch_feature_selection_summary(
        db, batch_id,
        {"final_features": request.final_features, "confirmed_mode": request.mode},
        current_user.id,
    )
    return {"batch_id": run.batch_id, "feature_selection_summary": run.feature_selection_summary}


@router.get("/pipeline-runs/by-job/{job_id}")
async def get_pipeline_run_by_job(
    job_id: str,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    """Same lookup as get_pipeline_run, but by a training or feature-selection
    job id — convenient from a Training Jobs card, which only has job_id."""
    run = (
        db.query(PipelineRun)
        .filter((PipelineRun.training_job_id == job_id) | (PipelineRun.feature_selection_job_id == job_id))
        .first()
    )
    if run is None:
        raise HTTPException(status_code=404, detail=f"No pipeline run found for job {job_id}")
    return _assemble(run, db)


@router.get("/pipeline-runs/{batch_id}")
async def get_pipeline_run(
    batch_id: str,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    """Assembled lineage for one dataset batch: prep steps, labeling, feature
    selection, and the trained model it produced (if any)."""
    run = db.query(PipelineRun).filter(PipelineRun.batch_id == str(batch_id)).first()
    if run is None:
        raise HTTPException(status_code=404, detail=f"No pipeline run found for batch {batch_id}")
    return _assemble(run, db)


def _diff_hop(prev: Optional[PipelineRun], curr: PipelineRun) -> List[str]:
    """Plain-language summary of what changed at this fork hop vs its parent.
    Deliberately a readable digest, not a field-by-field diff - the per-stage
    JSONB blobs (target_config, feature_engineering_summary, etc.) are rich
    enough that a raw diff would be noisy rather than useful."""
    if prev is None:
        return ["Original upload"]

    changes: List[str] = []

    prev_target = (prev.target_config or {}).get("target_column")
    curr_target = (curr.target_config or {}).get("target_column")
    if curr_target and curr_target != prev_target:
        changes.append(
            f"Changed target column to \"{curr_target}\"" if prev_target
            else f"Set target column to \"{curr_target}\""
        )

    prev_steps = {s.get("endpoint") or s.get("step") for s in (prev.preprocessing_steps or []) if isinstance(s, dict)}
    curr_steps = {s.get("endpoint") or s.get("step") for s in (curr.preprocessing_steps or []) if isinstance(s, dict)}
    new_steps = {s for s in (curr_steps - prev_steps) if s}
    if new_steps:
        changes.append(f"Ran preprocessing: {', '.join(sorted(new_steps))}")

    prev_features = set((prev.feature_engineering_summary or {}).get("new_features") or [])
    curr_features = set((curr.feature_engineering_summary or {}).get("new_features") or [])
    if curr_features != prev_features:
        if curr_features - prev_features:
            changes.append(f"Added {len(curr_features - prev_features)} engineered feature(s)")
        if prev_features - curr_features:
            changes.append(f"Removed {len(prev_features - curr_features)} engineered feature(s)")

    prev_final = (prev.feature_selection_summary or {}).get("final_features")
    curr_final = (curr.feature_selection_summary or {}).get("final_features")
    if curr_final is not None and curr_final != prev_final:
        changes.append(f"Selected {len(curr_final)} final feature(s) for training"
                        + (f" (was {len(prev_final)})" if prev_final is not None else ""))

    prev_valid = (prev.validation_summary or {}).get("passed")
    curr_valid = (curr.validation_summary or {}).get("passed")
    if curr_valid is not None and curr_valid != prev_valid:
        changes.append(f"Re-ran validation: {'passed' if curr_valid else 'failed'}")

    prev_labels = prev.labeling_summary
    curr_labels = curr.labeling_summary
    if curr_labels and curr_labels != prev_labels:
        changes.append("Updated labeling")

    return changes or ["Forked - no prep changes recorded yet"]


@router.get("/pipeline-runs/{batch_id}/lineage")
async def get_pipeline_run_lineage(
    batch_id: str,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    """Full fork ancestry for one batch: walks forked_from_batch_id back to
    the original upload, then returns the chain origin-first, each hop with
    who did it, when, a plain-language summary of what changed versus its
    parent, and which models were trained from that exact version of the
    data - answering "where did this come from and what changed, exactly"
    for data that has been forked and continued across researchers."""
    from sqlalchemy import text as sa_text

    start = db.query(PipelineRun).filter(PipelineRun.batch_id == str(batch_id)).first()
    if start is None:
        raise HTTPException(status_code=404, detail=f"No pipeline run found for batch {batch_id}")

    # Walk backward to the root, guarding against a cycle
    chain: List[PipelineRun] = []
    visited = set()
    node = start
    while node is not None and node.batch_id not in visited:
        visited.add(node.batch_id)
        chain.append(node)
        node = (
            db.query(PipelineRun).filter(PipelineRun.batch_id == node.forked_from_batch_id).first()
            if node.forked_from_batch_id else None
        )
    chain.reverse()  # origin first

    owner_ids = {r.created_by_id for r in chain if r.created_by_id}
    batch_ids = [r.batch_id for r in chain]

    # Models trained from any batch in this chain - matched on either
    # TrainingJob.dataset_id or result->>'batch_id' (training-history uses
    # the same fallback: older/ensemble jobs don't always set dataset_id to
    # the raw upload batch id).
    job_ids_matched = set()
    if batch_ids:
        for row in db.execute(
            sa_text(
                "SELECT job_id FROM training_jobs WHERE (dataset_id = ANY(:ids) OR result->>'batch_id' = ANY(:ids)) "
                "AND job_type IN ('BASE_MODEL', 'ENSEMBLE')"
            ),
            {"ids": batch_ids},
        ):
            job_ids_matched.add(row[0])
    jobs = db.query(TrainingJob).filter(TrainingJob.job_id.in_(job_ids_matched)).all() if job_ids_matched else []
    owner_ids |= {j.user_id for j in jobs if j.user_id}

    users_by_id = {u.id: u for u in db.query(User).filter(User.id.in_(owner_ids)).all()} if owner_ids else {}

    def _job_batch_id(job: TrainingJob) -> Optional[str]:
        result = job.result or {}
        rbid = result.get("batch_id")
        if rbid and rbid != "unknown" and rbid in batch_ids:
            return rbid
        return job.dataset_id if job.dataset_id in batch_ids else None

    jobs_by_batch: dict = {}
    for j in jobs:
        bid = _job_batch_id(j)
        if bid:
            jobs_by_batch.setdefault(bid, []).append(j)

    hops = []
    prev = None
    for r in chain:
        models = sorted(jobs_by_batch.get(r.batch_id, []), key=lambda j: j.created_at or j.completed_at)
        hops.append({
            "batch_id": r.batch_id,
            "dataset_label": r.dataset_label,
            "owner_id": r.created_by_id,
            "owner_name": _owner_display(users_by_id.get(r.created_by_id)),
            "is_current": r.batch_id == str(batch_id),
            "is_origin": prev is None,
            "created_at": r.created_at,
            "changes": _diff_hop(prev, r),
            "models": [
                {
                    "job_id": j.job_id,
                    "model_name": j.model_name,
                    "job_type": j.job_type.value if j.job_type else None,
                    "status": j.status.value if j.status else None,
                    "test_auc": j.test_auc,
                    "created_at": j.created_at,
                    "owner_name": _owner_display(users_by_id.get(j.user_id)),
                }
                for j in models
            ],
        })
        prev = r

    return {"batch_id": str(batch_id), "chain": hops}


def _assemble(run: PipelineRun, db: Session) -> dict:
    feature_selection_job = None
    if run.feature_selection_job_id:
        feature_selection_job = db.query(TrainingJob).filter(TrainingJob.job_id == run.feature_selection_job_id).first()

    training_job = None
    if run.training_job_id:
        training_job = db.query(TrainingJob).filter(TrainingJob.job_id == run.training_job_id).first()

    owner = db.query(User).filter(User.id == run.created_by_id).first() if run.created_by_id else None

    # Freeze-on-train lock + whether drift monitoring has a baseline yet, so the
    # researcher UI can show a "frozen" badge and the Fork / Start-monitoring
    # actions without a second round-trip.
    from app.services.batch_freeze import get_batch_lock
    lock = get_batch_lock(db, run.batch_id)
    monitoring = False
    for _djid in lock.get("dataset_job_ids", []):
        _dj = db.query(TrainingJob).filter(TrainingJob.job_id == _djid).first()
        if _dj and (_dj.result or {}).get("source_fingerprint"):
            monitoring = True
            break
    lock = {k: v for k, v in lock.items() if k != "dataset_job_ids"}
    lock["monitoring"] = monitoring

    forked_from = None
    if run.forked_from_batch_id:
        src = db.query(PipelineRun).filter(PipelineRun.batch_id == run.forked_from_batch_id).first()
        if src:
            src_owner = db.query(User).filter(User.id == src.created_by_id).first() if src.created_by_id else None
            forked_from = {
                "batch_id": src.batch_id,
                "dataset_label": src.dataset_label,
                "owner_name": _owner_display(src_owner),
                "created_at": src.created_at,
            }
        else:
            forked_from = {"batch_id": run.forked_from_batch_id, "dataset_label": None, "owner_name": None, "created_at": None}

    return {
        "batch_id": run.batch_id,
        "dataset_label": run.dataset_label,
        "owner_id": run.created_by_id,
        "owner_name": _owner_display(owner),
        "stage": _stage(run),
        "forked_from": forked_from,
        "created_at": run.created_at,
        "updated_at": run.updated_at,
        "preprocessing_steps": run.preprocessing_steps or [],
        "labeling_summary": run.labeling_summary,
        "target_config": run.target_config,
        "feature_engineering_summary": run.feature_engineering_summary,
        "validation_summary": run.validation_summary,
        "feature_selection_summary": run.feature_selection_summary,
        "feature_selection_job": _job_summary(feature_selection_job),
        "training_job": _job_summary(training_job),
        "lock": lock,
    }
