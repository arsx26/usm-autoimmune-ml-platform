"""
Notifications API — derives real-time notifications from training jobs,
uploads, and batch predictions. No separate DB table required.
"""
from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
import logging

from app.core.database import get_db
from app.api.deps import get_current_active_user
from app.models.user import User
from app.models.training_job import TrainingJob, JobStatus
from app.models.pipeline_run import PipelineRun

logger = logging.getLogger(__name__)
router = APIRouter()

# Shared across the comment and sign-off sections below.
ARTIFACT_LINK = {
    "labeling_ruleset": "/data-preparation",
    "preprocessing_run": "/ml-prep-workflow",
    "trained_model": "/training",
    "scorecard": "/scorecard",
    "pipeline_run": "/review",
}
ARTIFACT_LABEL = {
    "labeling_ruleset": "labeling rules",
    "preprocessing_run": "a preprocessing run",
    "trained_model": "a trained model",
    "scorecard": "a scorecard",
    "pipeline_run": "an ML prep run",
}


def _resolve_artifact_owner_id(db: Session, artifact_type: str, artifact_id: str):
    """Who should be notified about activity on this artifact — the
    researcher who trained the model, or who owns the batch it was prepped
    from. labeling_ruleset/preprocessing_run are addressed by the same
    batch_id as pipeline_run, so they share the PipelineRun lookup.
    Returns None for types with no persisted owner (e.g. scorecard, which
    is a session-scoped calculation, not a stored, owned artifact)."""
    if artifact_type == "trained_model":
        job = db.query(TrainingJob).filter(TrainingJob.job_id == artifact_id).first()
        return job.user_id if job else None
    if artifact_type in ("pipeline_run", "labeling_ruleset", "preprocessing_run"):
        run = db.query(PipelineRun).filter(PipelineRun.batch_id == artifact_id).first()
        return run.created_by_id if run else None
    return None


def _fmt_model(raw: str) -> str:
    """Convert snake_case model name to Title Case."""
    MAP = {
        "stacking_ensemble": "Stacking Ensemble",
        "xgboost":           "XGBoost",
        "lightgbm":          "LightGBM",
        "catboost":          "CatBoost",
        "random_forest":     "Random Forest",
        "logistic_regression": "Logistic Regression",
        "svm":               "SVM",
        "neural_network":    "Neural Network",
        "mlp":               "Neural Network",
        "base_model":        "Base Model",
        "ensemble":          "Ensemble",
        "dataset_generation":"Dataset Preparation",
        "feature_selection": "Feature Selection",
        "full_pipeline":     "Full Pipeline",
    }
    key = (raw or "").lower()
    return MAP.get(key) or raw.replace("_", " ").title()


@router.get("")
async def get_notifications(
    limit: int = Query(default=30, ge=1, le=50),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """
    Return recent notifications derived from:
      - ML training jobs (completed / failed / running)
      - Dataset uploads
      - Batch prediction results in MinIO
    """
    notifications = []
    cutoff = datetime.utcnow() - timedelta(days=14)

    # ── 1. Training jobs ─────────────────────────────────────────────────────
    try:
        jobs = (
            db.query(TrainingJob)
            .filter(
                TrainingJob.user_id == current_user.id,
                TrainingJob.created_at >= cutoff,
            )
            .order_by(TrainingJob.created_at.desc())
            .limit(30)
            .all()
        )

        for job in jobs:
            model = _fmt_model(job.model_name or job.job_type.value)
            ts = (job.completed_at or job.started_at or job.created_at).isoformat()

            if job.status == JobStatus.COMPLETED:
                auc_tag = f" · AUC {job.oof_auc:.2f}" if job.oof_auc else ""
                notifications.append({
                    "id":       f"job_{job.job_id}",
                    "type":     "training_complete",
                    "title":    "Training Complete",
                    "message":  f"{model} finished successfully{auc_tag}",
                    "timestamp": ts,
                    "link":     "/training",
                    "severity": "success",
                })

            elif job.status == JobStatus.FAILED:
                err = (job.error or "Unknown error")[:100]
                notifications.append({
                    "id":       f"job_{job.job_id}",
                    "type":     "training_failed",
                    "title":    "Training Failed",
                    "message":  f"{model} · {err}",
                    "timestamp": ts,
                    "link":     "/training",
                    "severity": "error",
                })

            elif job.status in (JobStatus.RUNNING, JobStatus.PENDING):
                label = "running" if job.status == JobStatus.RUNNING else "queued"
                notifications.append({
                    "id":       f"job_{job.job_id}",
                    "type":     "training_running",
                    "title":    "Training In Progress",
                    "message":  f"{model} is currently {label}…",
                    "timestamp": ts,
                    "link":     "/training",
                    "severity": "info",
                })

    except Exception as exc:
        logger.warning(f"[Notifications] training jobs error: {exc}")

    # ── 2. Recent dataset uploads ─────────────────────────────────────────────
    try:
        from app.models.flexible_data import FlexibleDatasetWide
        from sqlalchemy import func

        rows = (
            db.query(
                FlexibleDatasetWide.import_batch_id,
                func.count(FlexibleDatasetWide.id).label("record_count"),
                func.max(FlexibleDatasetWide.created_at).label("uploaded_at"),
            )
            .filter(
                FlexibleDatasetWide.created_by == current_user.id,
                FlexibleDatasetWide.created_at >= cutoff,
            )
            .group_by(FlexibleDatasetWide.import_batch_id)
            .order_by(func.max(FlexibleDatasetWide.created_at).desc())
            .limit(10)
            .all()
        )

        for row in rows:
            notifications.append({
                "id":       f"upload_{row.import_batch_id}",
                "type":     "upload",
                "title":    "Dataset Uploaded",
                "message":  f"{row.record_count} patient records added to registry",
                "timestamp": row.uploaded_at.isoformat(),
                "link":     "/data-preparation",
                "severity": "info",
            })

    except Exception as exc:
        logger.warning(f"[Notifications] uploads error: {exc}")

    # ── 3. Batch prediction results from MinIO ────────────────────────────────
    try:
        from app.services.minio_service import get_minio_service
        import json

        minio = get_minio_service()
        bucket = "predictions"

        if minio.client.bucket_exists(bucket):
            all_objs = list(minio.client.list_objects(bucket, recursive=True))
            meta_objs = [o for o in all_objs if o.object_name.endswith("_metadata.json")]
            meta_objs.sort(key=lambda x: x.last_modified, reverse=True)

            for obj in meta_objs[:10]:
                try:
                    raw = minio.client.get_object(bucket, obj.object_name)
                    meta = json.loads(raw.read().decode("utf-8"))
                    ts_str = meta.get("predicted_at", obj.last_modified.isoformat())
                    # Normalize timezone
                    ts_cmp = datetime.fromisoformat(ts_str.replace("Z", "+00:00")).replace(tzinfo=None)
                    if ts_cmp < cutoff:
                        continue
                    n = meta.get("total_predictions", 0)
                    mdl = _fmt_model(meta.get("model_name", "Model"))
                    notifications.append({
                        "id":       f"pred_{str(obj.object_name)[:48]}",
                        "type":     "prediction",
                        "title":    "Batch Prediction Done",
                        "message":  f"{mdl} · {n} patients scored",
                        "timestamp": ts_str,
                        "link":     "/predictions",
                        "severity": "success",
                    })
                except Exception:
                    continue

    except Exception as exc:
        logger.warning(f"[Notifications] predictions error: {exc}")

    # ── 4. Clinical review comments ────────────────────────────────────────
    try:
        from app.models.comment import Comment

        recent_comments = (
            db.query(Comment)
            .filter(Comment.created_at >= cutoff)
            .order_by(Comment.created_at.desc())
            .limit(20)
            .all()
        )

        for c in recent_comments:
            # Clinicians can't open the researcher-only wizard pages
            # (/training, /data-preparation, /ml-prep-workflow) that
            # ARTIFACT_LINK points non-clinicians to — send them to the
            # Review page instead, where the same comment thread is
            # embedded. Scorecard stays as-is; it's clinician-accessible.
            if current_user.role == "clinician" and c.artifact_type != "scorecard":
                link = "/review"
            else:
                link = ARTIFACT_LINK.get(c.artifact_type, "/dashboard")
            label = ARTIFACT_LABEL.get(c.artifact_type, "an item")
            owner_id = _resolve_artifact_owner_id(db, c.artifact_type, c.artifact_id)
            # Scope to the researcher who actually owns this model/batch. For
            # artifact types with no persisted owner (e.g. scorecard, a
            # session-scoped calculation), fall back to notifying anyone
            # who isn't the author, same as before this was scoped.
            is_my_artifact = owner_id is not None and owner_id == current_user.id
            is_unowned_type = owner_id is None

            if c.author_id != current_user.id and (is_my_artifact or is_unowned_type):
                author_name = (c.author.full_name or c.author.username) if c.author else "Someone"
                if c.author_role == "clinician" and is_my_artifact:
                    what = "Model" if c.artifact_type == "trained_model" else "Data"
                    title = f"Clinician Commented On Your {what}"
                    message = f'{author_name} flagged something on {label}: "{c.body[:100]}"'
                else:
                    title = "New Clinical Review Comment"
                    message = f"{author_name} commented on {label}"
                notifications.append({
                    "id":       f"comment_{c.id}",
                    "type":     "comment_new",
                    "title":    title,
                    "message":  message,
                    "timestamp": c.created_at.isoformat(),
                    "link":     link,
                    "severity": "info",
                })

            if c.status == "resolved" and c.author_id == current_user.id and c.resolved_by_id != current_user.id:
                resolver_name = (c.resolved_by.full_name or c.resolved_by.username) if c.resolved_by else "The team"
                notifications.append({
                    "id":       f"comment_resolved_{c.id}",
                    "type":     "comment_resolved",
                    "title":    "Comment Resolved",
                    "message":  f"{resolver_name} resolved your comment on {label}",
                    "timestamp": (c.resolved_at or c.created_at).isoformat(),
                    "link":     link,
                    "severity": "success",
                })

    except Exception as exc:
        logger.warning(f"[Notifications] comments error: {exc}")

    # ── 5. Clinical sign-offs (the researcher/owner side was previously never
    #       told a clinician had signed off or flagged a concern) ────────────
    try:
        from app.models.review_signoff import ReviewSignOff

        recent_signoffs = (
            db.query(ReviewSignOff)
            .filter(ReviewSignOff.signed_at >= cutoff)
            .order_by(ReviewSignOff.signed_at.desc())
            .limit(20)
            .all()
        )

        for s in recent_signoffs:
            owner_id = _resolve_artifact_owner_id(db, s.artifact_type, s.artifact_id)

            if owner_id is None or owner_id != current_user.id or s.signed_by_id == current_user.id:
                continue

            link = ARTIFACT_LINK.get(s.artifact_type, "/review")
            label = ARTIFACT_LABEL.get(s.artifact_type, "an item")
            signer_name = (s.signed_by.full_name or s.signed_by.username) if s.signed_by else "A clinician"

            if s.status == "concerns":
                notifications.append({
                    "id":       f"signoff_{s.artifact_type}_{s.artifact_id}",
                    "type":     "signoff_concerns",
                    "title":    "Clinical Concern Flagged",
                    "message":  f"{signer_name} flagged concerns on your {label}" + (f": \"{s.note[:100]}\"" if s.note else ""),
                    "timestamp": s.signed_at.isoformat(),
                    "link":     link,
                    "severity": "warning",
                })
            else:
                notifications.append({
                    "id":       f"signoff_{s.artifact_type}_{s.artifact_id}",
                    "type":     "signoff_reasonable",
                    "title":    "Signed Off",
                    "message":  f"{signer_name} signed off on your {label} as clinically reasonable",
                    "timestamp": s.signed_at.isoformat(),
                    "link":     link,
                    "severity": "success",
                })

    except Exception as exc:
        logger.warning(f"[Notifications] sign-offs error: {exc}")

    # ── Sort newest first, cap at limit ──────────────────────────────────────
    notifications.sort(key=lambda n: n.get("timestamp", ""), reverse=True)
    trimmed = notifications[:limit]

    return {"notifications": trimmed, "total": len(trimmed)}
