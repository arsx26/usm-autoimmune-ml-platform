"""
Aggregated Clinical Review API

Backs the Review page (backlog #1.6): every open comment in one place,
plus a sign-off control ("looks clinically reasonable" / "has concerns")
on both trained models and pipeline runs (showing the actual LASSO /
feature-engineering thresholds that produced them).
"""
import asyncio
import logging
import time
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session
from sqlalchemy import or_
from pydantic import BaseModel, Field
from datetime import datetime

from app.core.database import get_db
from app.api.deps import get_current_active_user, UserRole
from app.models.user import User
from app.models.comment import Comment
from app.models.review_signoff import ReviewSignOff
from app.models.pipeline_run import PipelineRun
from app.models.training_job import TrainingJob, JobType, JobStatus

logger = logging.getLogger(__name__)
router = APIRouter()

VALID_ARTIFACT_TYPES = {"labeling_ruleset", "preprocessing_run", "trained_model", "scorecard", "pipeline_run"}


def _display_name(user: Optional[User]) -> str:
    if not user:
        return "Unknown user"
    return user.full_name or user.username


class SignOffCreate(BaseModel):
    artifact_type: str
    artifact_id: str
    status: str = Field(..., description="'reasonable' or 'concerns'")
    note: Optional[str] = None


class SignOffOut(BaseModel):
    artifact_type: str
    artifact_id: str
    status: str
    note: Optional[str] = None
    signed_by_name: str
    signed_at: datetime


def _signoff_out(s: ReviewSignOff) -> SignOffOut:
    return SignOffOut(
        artifact_type=s.artifact_type,
        artifact_id=s.artifact_id,
        status=s.status,
        note=s.note,
        signed_by_name=_display_name(s.signed_by),
        signed_at=s.signed_at,
    )


@router.post("/sign-off", response_model=SignOffOut, status_code=status.HTTP_201_CREATED)
async def create_sign_off(
    payload: SignOffCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Give the overall clinical verdict on an artifact. Clinician-only —
    this is the clinical judgment call the Review page exists for."""
    if current_user.role != UserRole.CLINICIAN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only a clinician account can give the clinical sign-off",
        )
    if payload.artifact_type not in VALID_ARTIFACT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"artifact_type must be one of: {', '.join(sorted(VALID_ARTIFACT_TYPES))}",
        )
    if payload.status not in ("reasonable", "concerns"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="status must be 'reasonable' or 'concerns'")
    if payload.status == "concerns" and not (payload.note and payload.note.strip()):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A note explaining the concern is required when flagging 'Has concerns'",
        )

    existing = (
        db.query(ReviewSignOff)
        .filter(ReviewSignOff.artifact_type == payload.artifact_type, ReviewSignOff.artifact_id == str(payload.artifact_id))
        .first()
    )
    if existing:
        existing.status = payload.status
        existing.note = payload.note
        existing.signed_by_id = current_user.id
        existing.signed_at = datetime.utcnow()
        db.commit()
        db.refresh(existing)
        return _signoff_out(existing)

    signoff = ReviewSignOff(
        artifact_type=payload.artifact_type,
        artifact_id=str(payload.artifact_id),
        status=payload.status,
        note=payload.note,
        signed_by_id=current_user.id,
    )
    db.add(signoff)
    db.commit()
    db.refresh(signoff)
    return _signoff_out(signoff)


@router.get("/summary")
async def get_review_summary(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Everything the Review page shows: open comments grouped by artifact,
    every trained model, and every pipeline run — each with its current
    sign-off status and, for pipeline runs, the thresholds that were used."""
    open_comments = (
        db.query(Comment)
        .filter(Comment.status == "open")
        .order_by(Comment.created_at.desc())
        .all()
    )
    comments_by_artifact: dict = {}
    for c in open_comments:
        key = f"{c.artifact_type}:{c.artifact_id}"
        comments_by_artifact.setdefault(key, []).append({
            "id": c.id,
            "body": c.body,
            "author_name": _display_name(c.author),
            "author_role": c.author_role,
            "created_at": c.created_at,
        })

    signoffs = {f"{s.artifact_type}:{s.artifact_id}": _signoff_out(s) for s in db.query(ReviewSignOff).all()}

    models = (
        db.query(TrainingJob)
        .filter(TrainingJob.job_type.in_([JobType.BASE_MODEL, JobType.ENSEMBLE]))
        .filter(TrainingJob.status == JobStatus.COMPLETED)
        .order_by(TrainingJob.completed_at.desc())
        .limit(100)
        .all()
    )
    model_rows = []
    for m in models:
        key = f"trained_model:{m.job_id}"
        result = m.result or {}
        auc = result.get("test_auc") or result.get("oof_auc")
        model_rows.append({
            "job_id": m.job_id,
            "model_name": m.model_name,
            "trained_at": m.completed_at,
            "trained_by": _display_name(m.user),
            "test_auc": auc,
            "auc_words": _auc_in_words(auc),
            "open_comment_count": len(comments_by_artifact.get(key, [])),
            "sign_off": signoffs.get(key),
        })

    runs = db.query(PipelineRun).order_by(PipelineRun.created_at.desc()).limit(100).all()

    # Resolve the model each run produced, so the clinician can trace a run all
    # the way to the model it trained (data → prep → LASSO → model).
    run_job_ids = {r.training_job_id for r in runs if r.training_job_id}
    jobs_by_id = {}
    if run_job_ids:
        for j in db.query(TrainingJob).filter(TrainingJob.job_id.in_(run_job_ids)).all():
            jobs_by_id[j.job_id] = j
    label_by_batch = {r.batch_id: r.dataset_label for r in runs}

    run_rows = []
    for r in runs:
        key = f"pipeline_run:{r.batch_id}"
        produced = None
        if r.training_job_id and r.training_job_id in jobs_by_id:
            j = jobs_by_id[r.training_job_id]
            jauc = j.test_auc if j.test_auc is not None else (j.result or {}).get("test_auc") or (j.result or {}).get("oof_auc")
            produced = {
                "job_id": j.job_id,
                "model_name": j.model_name or j.job_id[:8],
                "test_auc": jauc,
                "auc_words": _auc_in_words(jauc),
            }
        run_rows.append({
            "batch_id": r.batch_id,
            "dataset_label": r.dataset_label,
            "created_at": r.created_at,
            "run_by": _display_name(r.created_by),
            "preprocessing_steps": r.preprocessing_steps or [],
            "labeling_summary": r.labeling_summary,
            "feature_selection_summary": r.feature_selection_summary,
            "target_config": r.target_config,
            "training_job_id": r.training_job_id,
            "produced_model": produced,
            "forked_from_batch_id": r.forked_from_batch_id,
            "forked_from_label": label_by_batch.get(r.forked_from_batch_id) if r.forked_from_batch_id else None,
            "open_comment_count": len(comments_by_artifact.get(key, [])),
            "sign_off": signoffs.get(key),
        })

    # Promoted models = what the research team actually put into clinical use.
    # These are the only models a clinician needs to review. Each carries its
    # reconstructed lineage (the run that produced it: data → cleaning → LASSO),
    # linked by training_job_id first, then falling back to the dataset batch.
    promoted_jobs = (
        db.query(TrainingJob)
        .filter(TrainingJob.is_promoted == True)  # noqa: E712
        .order_by(TrainingJob.promoted_at.desc())
        .all()
    )
    # Resolve each model's dataset-generation job (holds the ML-prep config).
    _ds_ids = [m.dataset_id for m in promoted_jobs if m.dataset_id]
    ds_jobs_by_id = (
        {j.job_id: j for j in db.query(TrainingJob).filter(TrainingJob.job_id.in_(_ds_ids)).all()}
        if _ds_ids else {}
    )

    # A trained model's dataset_id points to its dataset-GENERATION job, not the
    # raw upload batch — but PipelineRun lineage (labeling, preprocessing, LASSO,
    # target) is keyed by the raw batch. Resolve each promoted model's raw batch
    # (from the model's own result, else its dataset-generation job's params) so
    # base models get their full lineage too, not just ensembles that happen to
    # match on training_job_id.
    raw_batch_by_model: dict = {}
    for m in promoted_jobs:
        rb = (m.result or {}).get("batch_id")
        if not rb or rb == "unknown":
            dsj = ds_jobs_by_id.get(m.dataset_id)
            rb = (dsj.params or {}).get("batch_id") if dsj else None
        if rb and rb != "unknown":
            raw_batch_by_model[m.job_id] = rb

    # Lineage lookups are only consulted for the promoted models above — by
    # training_job_id, by raw batch, and by dataset_id. Load just those runs
    # (plus any fork ancestors they reference, for the forked-from label) rather
    # than every PipelineRun ever created, which was an unbounded table scan on
    # each dashboard load.
    _promoted_ids = [m.job_id for m in promoted_jobs]
    _dataset_ids = [m.dataset_id for m in promoted_jobs if m.dataset_id]
    _raw_batches = list({v for v in raw_batch_by_model.values()})
    if _promoted_ids or _dataset_ids or _raw_batches:
        primary_runs = (
            db.query(PipelineRun)
            .filter(or_(
                PipelineRun.training_job_id.in_(_promoted_ids),
                PipelineRun.batch_id.in_(_dataset_ids),
                PipelineRun.batch_id.in_(_raw_batches),
            ))
            .all()
        )
    else:
        primary_runs = []
    # Pull the fork ancestors those runs point at so forked_from_label resolves.
    _forked_ids = [r.forked_from_batch_id for r in primary_runs if r.forked_from_batch_id]
    forked_runs = (
        db.query(PipelineRun).filter(PipelineRun.batch_id.in_(_forked_ids)).all()
        if _forked_ids else []
    )
    all_runs_lineage = primary_runs + forked_runs
    run_by_trainjob = {r.training_job_id: r for r in all_runs_lineage if r.training_job_id}
    run_by_batch = {r.batch_id: r for r in all_runs_lineage}
    label_by_batch2 = {r.batch_id: r.dataset_label for r in all_runs_lineage}
    promoted_rows = []
    _drift_cache = {}  # batch drift verdicts, deduped per batch within this request
    for m in promoted_jobs:
        key = f"trained_model:{m.job_id}"
        result = m.result or {}
        auc = m.test_auc if m.test_auc is not None else result.get("test_auc") or result.get("oof_auc")
        lr = (
            run_by_trainjob.get(m.job_id)
            or run_by_batch.get(raw_batch_by_model.get(m.job_id))
            or (run_by_batch.get(m.dataset_id) if m.dataset_id else None)
        )
        lineage = None
        if lr:
            lineage = {
                "batch_id": lr.batch_id,
                "dataset_label": lr.dataset_label,
                "labeling_summary": lr.labeling_summary,
                "preprocessing_steps": lr.preprocessing_steps or [],
                "feature_selection_summary": lr.feature_selection_summary,
                "forked_from_batch_id": lr.forked_from_batch_id,
                "forked_from_label": label_by_batch2.get(lr.forked_from_batch_id) if lr.forked_from_batch_id else None,
            }
        promoted_rows.append({
            "job_id": m.job_id,
            "model_name": m.model_name or m.job_id[:8],
            "trained_by": _display_name(m.user),
            "trained_at": m.completed_at,
            "promoted_at": m.promoted_at,
            "test_auc": auc,
            "auc_words": _auc_in_words(auc),
            # Whether the model has saved prediction files (MinIO artifacts). A
            # model promoted only to document its build trace has none, so it
            # can't score/explain an individual patient — the UI uses this to
            # show a clear state instead of an error.
            "has_artifacts": bool(m.artifact_paths),
            "open_comment_count": len(comments_by_artifact.get(key, [])),
            "sign_off": signoffs.get(key),
            "lineage": lineage,
            "training_report": _training_report(m),
            "data_used": _data_used(m, lineage),
            "ml_prep": _ml_prep(ds_jobs_by_id.get(m.dataset_id)),
            "data_integrity": _data_integrity(db, ds_jobs_by_id.get(m.dataset_id), _drift_cache),
        })

    return {
        "open_comments_by_artifact": comments_by_artifact,
        "open_comment_count": len(open_comments),
        "models": model_rows,
        "pipeline_runs": run_rows,
        "promoted_models": promoted_rows,
    }


_EXPLAIN_CACHE: dict = {}
_EXPLAIN_CACHE_TTL_SECONDS = 600


@router.get("/models/{job_id}/explain")
async def explain_model_for_review(
    job_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Clinician-friendly explanation of a model's score: what the AUC
    means in plain words, plus the top factors it actually relies on
    (from the model's own SHAP / feature-importance), optionally rewritten
    by the LLM into one short paragraph. Same try-LLM-then-fallback contract
    as /plain-summary, so this never blocks or breaks the Review page."""
    from app.api.endpoints.explainability import _compute_feature_importance

    job = db.query(TrainingJob).filter(TrainingJob.job_id == job_id).first()
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Training job not found: {job_id}")

    auc = job.test_auc
    if auc is None:
        auc = (job.result or {}).get("test_auc") or (job.result or {}).get("oof_auc")

    top_features = []
    try:
        importance = await run_in_threadpool(_compute_feature_importance, job_id, 5, db, current_user)
        top_features = importance.get("features", [])
    except HTTPException as e:
        logger.info(f"[review/explain] feature importance unavailable for {job_id}: {e.detail}")
    except Exception as e:
        logger.warning(f"[review/explain] feature importance error for {job_id}: {e}")

    auc_words = _auc_in_words(auc)
    model_name = job.model_name or job_id[:8]

    fallback_parts = [f'"{model_name}" is {auc_words}.']
    if top_features:
        names = ", ".join(f["feature"] for f in top_features[:5])
        fallback_parts.append(f"It mainly relies on: {names}.")
    fallback_text = " ".join(fallback_parts)

    cache_key = (job_id, round(auc, 4) if auc is not None else None, tuple(f["feature"] for f in top_features[:5]))
    cached = _EXPLAIN_CACHE.get(cache_key)
    if cached and (time.time() - cached[1]) < _EXPLAIN_CACHE_TTL_SECONDS:
        summary_text, _, source = cached
        return {"summary": summary_text, "source": source, "auc_words": auc_words, "top_features": top_features}

    summary_text = fallback_text
    source = "template"
    try:
        from app.services.gemma_conversational_service import GemmaConversationalService
        service = GemmaConversationalService(db)
        llm_text = await asyncio.wait_for(
            run_in_threadpool(
                service.explain_model_for_clinician,
                {"model_name": model_name, "test_auc": auc, "top_features": top_features},
            ),
            timeout=12,
        )
        if llm_text:
            summary_text = llm_text
            source = "llm"
    except asyncio.TimeoutError:
        logger.info(f"[review/explain] LLM explanation timed out for {job_id}, using template fallback")
    except Exception as e:
        logger.warning(f"[review/explain] LLM explanation failed for {job_id}, using template fallback: {e}")

    _EXPLAIN_CACHE[cache_key] = (summary_text, time.time(), source)
    return {"summary": summary_text, "source": source, "auc_words": auc_words, "top_features": top_features}


def _auc_in_words(auc: Optional[float]) -> str:
    # Neutral and factual only — the platform is not the clinical authority,
    # so it states the measured number and lets the clinician judge quality.
    # (No "good / fair / excellent / suspicious" wording.)
    if auc is None:
        return "not yet tested on held-out patients"
    return f"measured at AUC {auc:.2f} in testing"


def _ml_prep(dj) -> Optional[dict]:
    """The ML-preparation the dataset went through before training, read from
    its dataset-generation job: the train/test split, the LASSO alpha and how
    many measurements it narrowed down to, the scaling strategy, and the class
    balance of the cohort. Stated as facts, for the clinician to see the run."""
    if not dj:
        return None
    p = dj.params or {}
    r = dj.result or {}
    meta = r.get("metadata") or {}
    return {
        "found": True,
        "test_size": p.get("test_size"),
        "random_state": p.get("random_state"),
        "scaling_strategy": p.get("scaling_strategy"),
        "use_lasso": p.get("use_lasso_feature_selection"),
        "lasso_alpha": p.get("lasso_alpha"),
        "skip_preprocessing": p.get("skip_preprocessing"),
        "min_events_per_patient": p.get("min_events_per_patient"),
        "target_column": p.get("target_column") or meta.get("target_column"),
        "total_samples": meta.get("total_samples"),
        "train_samples": meta.get("train_samples"),
        "test_samples": meta.get("test_samples"),
        "n_features": meta.get("n_features"),
        "n_features_original": meta.get("n_features_original"),
        "class_distribution": meta.get("class_distribution"),
        "feature_names": meta.get("feature_names") or r.get("feature_names"),
    }


def _data_integrity(db, dj, cache: dict) -> dict:
    """Batch-freezing Phase 1 (freeze-on-train): has the source batch this
    model was trained on changed since training? Reads the baseline fingerprint
    captured at generation time from the dataset job, and compares it to the
    batch's current content. Cheap (row-count fast path; results cached per
    batch within the request). Returns {status: verified|monitoring|drifted|
    unverified, ...}."""
    if not dj:
        return {"status": "unverified", "reason": "no dataset job"}
    p = dj.params or {}
    r = dj.result or {}
    batch_id = p.get("batch_id")
    baseline = r.get("source_fingerprint")
    if not batch_id:
        return {"status": "unverified", "reason": "no source batch recorded"}
    ck = (str(batch_id), (baseline or {}).get("fingerprint"))
    if ck in cache:
        return cache[ck]
    try:
        from app.services.batch_fingerprint import check_batch_drift
        verdict = check_batch_drift(db, baseline, batch_id)
    except Exception as e:  # never let integrity-checking break the dashboard
        logger.warning("data-integrity check failed for batch %s: %s", batch_id, e)
        verdict = {"status": "unverified", "reason": "integrity check error"}
    cache[ck] = verdict
    return verdict


def _training_report(m) -> dict:
    """The researcher's run, as a clinician-readable report: the algorithm,
    how it was tuned/validated, the hyperparameters it settled on, every test
    metric, and the exact columns it used. Works for every model — including
    the older ones with no step-by-step lineage — because it reads the
    training job's own stored params + result."""
    r = m.result or {}
    p = m.params or {}
    metric_keys = [
        ("test_auc", "AUC"), ("test_accuracy", "Accuracy"),
        ("test_precision", "Precision"), ("test_recall", "Recall"),
        ("test_f1", "F1 score"), ("test_specificity", "Specificity"),
        ("test_brier_score", "Brier score"),
    ]
    metrics = {label: r.get(k) for k, label in metric_keys if r.get(k) is not None}
    feats = r.get("feature_names") or []
    oof = r.get("oof_predictions")
    n_patients = r.get("train_samples")
    if n_patients is None and isinstance(oof, list):
        n_patients = len(oof)
    return {
        "algorithm": m.model_name,
        "target_column": r.get("target_column") or p.get("target_column"),
        "n_patients": n_patients,
        "n_features": r.get("n_features") or (len(feats) or None),
        "feature_names": feats,
        "cv_folds": p.get("cv_folds"),
        "n_trials": p.get("n_trials"),
        "use_selected_features": p.get("use_selected_features"),
        "best_params": r.get("best_params"),
        "training_time_seconds": r.get("training_time_seconds"),
        "oof_auc": r.get("oof_auc"),
        "cv_auc": r.get("cv_auc"),
        "metrics": metrics,
        "is_ensemble": bool(p.get("base_model_jobs")),
        "n_base_models": len(p.get("base_model_jobs") or []) or None,
        # Ensemble (stacking) specifics — the meta-learner that combines the
        # base models, which base models were blended, their learned weights,
        # and how probabilities were calibrated.
        "meta_learner": r.get("meta_learner_type") or p.get("meta_learner_type"),
        "base_models": r.get("base_models_included"),
        "meta_weights": r.get("meta_weights"),
        "calibration_method": r.get("calibration_method"),
        "is_calibrated": r.get("is_calibrated"),
        "batch_id": r.get("batch_id") or m.dataset_id,
    }


def _data_used(m, lineage: Optional[dict]) -> dict:
    """Plain 'which data was used' summary: dataset, how many patients, the
    outcome being predicted, and the list of input columns — so a clinician
    can see the actual data behind the model without exposing patient rows."""
    r = m.result or {}
    cols = r.get("feature_names") or []
    if not cols and lineage and lineage.get("feature_selection_summary"):
        cols = (lineage["feature_selection_summary"] or {}).get("selected_features") or []
    oof = r.get("oof_predictions")
    n_patients = r.get("train_samples")
    if n_patients is None and isinstance(oof, list):
        n_patients = len(oof)
    return {
        "batch_id": r.get("batch_id") or m.dataset_id,
        "dataset_label": (lineage or {}).get("dataset_label"),
        "target_column": r.get("target_column"),
        "n_patients": n_patients,
        "n_columns": len(cols),
        "columns": cols,
    }


def _plain_language_fallback(stats: dict) -> str:
    """Deterministic, always-correct plain-English summary. Used whenever the
    LLM (CPU-only, not always loaded - see gemma_conversational_service.py)
    isn't available or doesn't return usable output in time."""
    parts = []
    n = stats["open_review_count"]
    parts.append(
        "You're all caught up - nothing is waiting for your sign-off right now."
        if n == 0 else
        f"You have {n} case{'s' if n != 1 else ''} waiting for your review."
    )
    c = stats["unresolved_comment_count"]
    if c > 0:
        parts.append(
            f"There {'are' if c != 1 else 'is'} also {c} open comment{'s' if c != 1 else ''} "
            f"across {stats['cases_with_comments']} case{'s' if stats['cases_with_comments'] != 1 else ''} "
            "the team hasn't closed out yet."
        )
    pm = stats.get("promoted_model")
    if pm:
        sentence = (
            f'The AI model currently being used for patient scoring ("{pm["model_name"]}") has been '
            f'{_auc_in_words(pm["test_auc"])} during testing'
        )
        sentence += f", based on {pm['test_samples']} patients" if pm.get("test_samples") else ""
        sentence += "."
        parts.append(sentence)
        if pm.get("suspicious"):
            parts.append(
                "That said, its score is unusually high for a dataset this size, so the technical "
                "team is double-checking it for a data issue before you rely on it too heavily."
            )
    else:
        parts.append("No AI model is currently approved for patient scoring.")
    if stats.get("patients_this_week"):
        p = stats["patients_this_week"]
        parts.append(f"It has been used to check {p} patient{'s' if p != 1 else ''} this week.")
    return " ".join(parts)


_PLAIN_SUMMARY_CACHE: dict = {}
_PLAIN_SUMMARY_TTL_SECONDS = 600


@router.get("/plain-summary")
async def get_plain_language_summary(
    patients_this_week: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Clinician-friendly, plain-English version of the dashboard's numbers
    (open reviews, unresolved comments, the promoted model's trustworthiness).
    Tries the Gemma LLM for a more natural paraphrase, bounded by a timeout,
    and always falls back to a deterministic (but still plain-English)
    template so this never blocks or breaks the dashboard."""
    open_comments = db.query(Comment).filter(Comment.status == "open").all()
    cases_with_comments = len({f"{c.artifact_type}:{c.artifact_id}" for c in open_comments})

    signed_off_keys = {
        f"{s.artifact_type}:{s.artifact_id}" for s in db.query(ReviewSignOff).all()
    }

    models = (
        db.query(TrainingJob)
        .filter(TrainingJob.job_type.in_([JobType.BASE_MODEL, JobType.ENSEMBLE]))
        .filter(TrainingJob.status == JobStatus.COMPLETED)
        .all()
    )
    runs = db.query(PipelineRun).all()
    open_review_count = sum(1 for m in models if f"trained_model:{m.job_id}" not in signed_off_keys)
    open_review_count += sum(1 for r in runs if f"pipeline_run:{r.batch_id}" not in signed_off_keys)

    promoted = (
        db.query(TrainingJob)
        .filter(TrainingJob.is_promoted == True)  # noqa: E712
        .order_by(TrainingJob.promoted_at.desc())
        .first()
    )
    promoted_model = None
    if promoted:
        result = promoted.result or {}
        auc = promoted.test_auc if promoted.test_auc is not None else result.get("test_auc")
        promoted_model = {
            "model_name": promoted.model_name or promoted.job_id[:8],
            "test_auc": auc,
            "test_samples": result.get("test_samples"),
            "suspicious": auc is not None and auc >= 0.99,
        }

    stats = {
        "open_review_count": open_review_count,
        "unresolved_comment_count": len(open_comments),
        "cases_with_comments": cases_with_comments,
        "promoted_model": promoted_model,
        "patients_this_week": patients_this_week,
    }

    cache_key = (
        open_review_count,
        len(open_comments),
        cases_with_comments,
        promoted.job_id if promoted else None,
        round(promoted_model["test_auc"], 3) if promoted_model and promoted_model["test_auc"] is not None else None,
        patients_this_week,
    )
    cached = _PLAIN_SUMMARY_CACHE.get(cache_key)
    if cached and (time.time() - cached[1]) < _PLAIN_SUMMARY_TTL_SECONDS:
        return {"summary": cached[0], "source": cached[2]}

    fallback_text = _plain_language_fallback(stats)
    summary_text = fallback_text
    source = "template"

    try:
        from app.services.gemma_conversational_service import GemmaConversationalService
        service = GemmaConversationalService(db)
        llm_text = await asyncio.wait_for(
            run_in_threadpool(service.translate_dashboard_summary, stats),
            timeout=12,
        )
        if llm_text:
            summary_text = llm_text
            source = "llm"
    except asyncio.TimeoutError:
        logger.info("[plain-summary] LLM translation timed out, using template fallback")
    except Exception as e:
        logger.warning(f"[plain-summary] LLM translation failed, using template fallback: {e}")

    _PLAIN_SUMMARY_CACHE[cache_key] = (summary_text, time.time(), source)
    return {"summary": summary_text, "source": source}
