"""
Pipeline Run Service

Small upsert helper so every pipeline stage (preprocessing, labeling,
feature selection, training) can stamp its own piece of the lineage
record onto the same row without duplicating lookup logic.
"""
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from app.models.pipeline_run import PipelineRun


def get_or_create_run(db: Session, batch_id: str, user_id: Optional[int] = None) -> PipelineRun:
    """Fetch the PipelineRun for this batch, creating an empty one if needed."""
    run = db.query(PipelineRun).filter(PipelineRun.batch_id == str(batch_id)).first()
    if run is None:
        run = PipelineRun(
            batch_id=str(batch_id),
            preprocessing_steps=[],
            created_by_id=user_id,
        )
        db.add(run)
        db.commit()
        db.refresh(run)
    return run


def append_preprocessing_step(db: Session, batch_id: str, endpoint: str, params: Dict[str, Any], user_id: Optional[int] = None) -> PipelineRun:
    """Record one preprocessing call against this batch's pipeline run."""
    run = get_or_create_run(db, batch_id, user_id)
    steps = list(run.preprocessing_steps or [])
    steps.append({
        "endpoint": endpoint,
        "params": params,
        "at": datetime.now(timezone.utc).isoformat(),
    })
    run.preprocessing_steps = steps
    db.commit()
    db.refresh(run)
    return run


def set_labeling_summary(db: Session, batch_id: str, method: str, params: Dict[str, Any], user_id: Optional[int] = None) -> PipelineRun:
    run = get_or_create_run(db, batch_id, user_id)
    run.labeling_summary = {"method": method, "params": params, "at": datetime.now(timezone.utc).isoformat()}
    db.commit()
    db.refresh(run)
    return run


def set_feature_selection_summary(db: Session, batch_id: str, summary: Dict[str, Any], job_id: Optional[str] = None, user_id: Optional[int] = None) -> PipelineRun:
    run = get_or_create_run(db, batch_id, user_id)
    run.feature_selection_summary = summary
    if job_id:
        run.feature_selection_job_id = job_id
    db.commit()
    db.refresh(run)
    return run


def patch_feature_selection_summary(db: Session, batch_id: str, patch: Dict[str, Any], user_id: Optional[int] = None) -> PipelineRun:
    """Merge into the existing feature_selection_summary rather than replace it,
    so confirming final features doesn't clobber a prior LASSO run's alpha/
    threshold/tie-breaking fields already stored there."""
    run = get_or_create_run(db, batch_id, user_id)
    run.feature_selection_summary = {**(run.feature_selection_summary or {}), **patch}
    db.commit()
    db.refresh(run)
    return run


def set_target_config(db: Session, batch_id: str, config: Dict[str, Any], user_id: Optional[int] = None) -> PipelineRun:
    run = get_or_create_run(db, batch_id, user_id)
    run.target_config = {**config, "at": datetime.now(timezone.utc).isoformat()}
    db.commit()
    db.refresh(run)
    return run


def set_feature_engineering_summary(db: Session, batch_id: str, summary: Dict[str, Any], user_id: Optional[int] = None) -> PipelineRun:
    run = get_or_create_run(db, batch_id, user_id)
    run.feature_engineering_summary = {**summary, "at": datetime.now(timezone.utc).isoformat()}
    db.commit()
    db.refresh(run)
    return run


def set_validation_summary(db: Session, batch_id: str, summary: Dict[str, Any], user_id: Optional[int] = None) -> PipelineRun:
    run = get_or_create_run(db, batch_id, user_id)
    run.validation_summary = {**summary, "at": datetime.now(timezone.utc).isoformat()}
    db.commit()
    db.refresh(run)
    return run


def set_training_job(db: Session, batch_id: str, job_id: str, user_id: Optional[int] = None) -> PipelineRun:
    run = get_or_create_run(db, batch_id, user_id)
    run.training_job_id = job_id
    db.commit()
    db.refresh(run)
    return run
