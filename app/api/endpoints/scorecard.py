"""
Scorecard & Model Comparison API Endpoints
USMA-47: Clinical Scorecard System
USMA-43: Model Comparison Dashboard
"""
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import Response
from sqlalchemy.orm import Session
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
import base64
import logging
import os
import tempfile

from app.core.database import get_db
from app.api.deps import get_current_active_user, require_researcher_or_admin
from app.models.user import User
from app.models.training_job import TrainingJob, JobType
from app.services.scorecard_service import ClinicalScorecardService
from app.services.minio_service import get_minio_service
from app.ml.scorecard.scorecard_generator import ScorecardGenerator

logger = logging.getLogger(__name__)
router = APIRouter()


# ============================================
# Pydantic Schemas
# ============================================

class ScorecardRequest(BaseModel):
    """Request for clinical scorecard generation"""
    model_name: str = Field(..., description="Model name")
    version: str = Field(default="v1", description="Model version")
    patient_data: Dict[str, Any] = Field(..., description="Patient features")
    include_feature_scores: bool = Field(default=True, description="Include feature-level scores")


class ScorecardResponse(BaseModel):
    """Clinical scorecard response"""
    model_name: str
    version: str
    predicted_class: str
    confidence: float
    risk_score: float
    risk_group: str
    risk_level: int
    risk_description: str
    clinical_recommendation: str
    probability_distribution: Dict[str, float]
    feature_scores: Optional[List[Dict]] = None
    top_contributing_features: Optional[List[Dict]] = None


class ModelComparisonRequest(BaseModel):
    """Request for model comparison"""
    model_names: List[str] = Field(..., description="List of model names to compare")
    version: str = Field(default="v1", description="Model version")
    metric: str = Field(default="test_auc", description="Metric to compare (test_auc, test_f1, etc.)")


class ModelComparisonResponse(BaseModel):
    """Model comparison results"""
    models: List[Dict[str, Any]]
    best_model: str
    comparison_metric: str
    ranking: List[str]


class ScorecardByJobRequest(BaseModel):
    """Request for scorecard using a training job ID"""
    job_id: str = Field(..., description="Training job ID (model_id from models/list)")
    patient_data: Dict[str, Any] = Field(..., description="Patient features")
    include_feature_scores: bool = Field(default=True, description="Include feature-level scores")


class DynamicScorecardRequest(BaseModel):
    """Request to generate a research-grade dynamic-binning scorecard"""
    model_id: str = Field(..., description="Training job ID (model_id from models/list)")
    binning_method: str = Field(default="rolling_mean", description="Dynamic binning strategy")
    num_bins: int = Field(default=4, description="Target number of bins per feature")
    min_bin_size: int = Field(default=5, ge=2, le=20, description="Minimum samples required per bin before it's flagged as low-confidence")
    use_youden_optimization: bool = Field(default=True, description="Deprecated - use threshold_strategy instead. Kept so older callers still work: True maps to 'youden', False to 'median'.")
    threshold_strategy: Optional[str] = Field(default=None, description="'youden', 'sensitivity_first', 'specificity_first', or 'manual'. Overrides use_youden_optimization when set.")
    min_sensitivity: float = Field(default=0.9, ge=0.5, le=0.99, description="Sensitivity floor used by 'sensitivity_first'")
    min_specificity: float = Field(default=0.9, ge=0.5, le=0.99, description="Specificity floor used by 'specificity_first'")
    manual_threshold: Optional[float] = Field(default=None, description="Score cutoff used by 'manual'")


class DynamicScorecardResponse(BaseModel):
    """Response from dynamic scorecard generation"""
    scorecard_id: str
    bin_tables: List[Dict[str, Any]]
    threshold: Optional[float] = None


class CalculateScoreRequest(BaseModel):
    """Request to score a single patient against a generated dynamic scorecard"""
    patient_data: Dict[str, Any] = Field(..., description="Patient features")


# ============================================
# Dynamic Scorecard Helpers (research-grade binning system)
# ============================================

def _resolve_model_id_to_minio(db: Session, model_id: str):
    """Resolve a training job id into its (job, minio_model_name, minio_version)."""
    job = db.query(TrainingJob).filter(TrainingJob.job_id == model_id).first()
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Training job not found: {model_id}")

    artifact_paths = job.artifact_paths or []
    if not artifact_paths:
        result_data = job.result or {}
        single_path = result_data.get("model_artifact_path", "")
        if single_path:
            artifact_paths = [single_path]

    if not artifact_paths:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No model artifacts found for job {model_id}. The model may not have been saved to MinIO."
        )

    parts = artifact_paths[0].split("/")
    if len(parts) < 2:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected artifact path format: {artifact_paths[0]}"
        )
    return job, parts[0], parts[1]


def _regenerate_dataset_for_job(db: Session, job: TrainingJob) -> Dict[str, Any]:
    """
    Deterministically regenerate the exact train/test split a BASE_MODEL/ENSEMBLE job
    was trained on, by re-running dataset generation with the same stored params
    (same random_state, so the split is reproducible). Train/test data isn't persisted
    anywhere else, so this is the only way to recover it for scorecard fitting.
    """
    if not job.dataset_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Training job {job.job_id} has no associated dataset_id"
        )
    dataset_job = db.query(TrainingJob).filter(TrainingJob.job_id == job.dataset_id).first()
    if not dataset_job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Dataset generation job not found: {job.dataset_id}"
        )
    from app.ml.training.dataset_generator import DatasetGenerator
    return DatasetGenerator(db).generate_training_dataset(**dataset_job.params)


def _reverse_lookup_job_by_model_version(db: Session, model_name: str, version: str) -> Optional[TrainingJob]:
    """Find the BASE_MODEL/ENSEMBLE job whose MinIO artifact matches (model_name, version)."""
    prefix = f"{model_name}/{version}/"
    jobs = db.query(TrainingJob).filter(
        TrainingJob.job_type.in_([JobType.BASE_MODEL, JobType.ENSEMBLE])
    ).all()
    for j in jobs:
        for p in (j.artifact_paths or []):
            if p.startswith(prefix):
                return j
    return None


def _encode_scorecard_id(model_name: str, version: str) -> str:
    """Base64-urlsafe-encode model_name|version to avoid separator collisions
    (model names contain hyphens/underscores, versions are timestamp strings)."""
    raw = f"{model_name}|{version}".encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _decode_scorecard_id(scorecard_id: str):
    try:
        raw = base64.urlsafe_b64decode(scorecard_id.encode("ascii")).decode("utf-8")
        model_name, version = raw.split("|", 1)
        return model_name, version
    except Exception:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid scorecard_id: {scorecard_id}")


def _group_bin_tables(
    flat_records: List[Dict],
    feature_name: Optional[str] = None,
    min_bin_size: Optional[int] = None
) -> List[Dict]:
    """
    Group the service's flat Feature/Bin/Score/Count/Percentage rows (one row per
    feature-bin) into the {feature, bins: [{range_label, score, count, proportion}]}
    shape ClinicalScorecardPage.jsx actually reads. Percentage is stored 0-100;
    the frontend multiplies proportion by 100, so it's rescaled to 0-1 here.

    The rolling-mean binning algorithm uses min_bin_size only to size its search
    window, not as a hard floor on the final bin population (same as the paper's
    algorithm) - so a bin can still end up with fewer samples than requested.
    When min_bin_size is known, flag any such bin as low_confidence so the
    frontend can surface the same caution the paper gives its own sparse C3 bin
    (Section 4.5) instead of presenting every bin's score as equally trustworthy.
    """
    grouped: Dict[str, List[Dict]] = {}
    order: List[str] = []
    for row in flat_records:
        feat = row.get("Feature")
        if feature_name and feat != feature_name:
            continue
        if feat not in grouped:
            grouped[feat] = []
            order.append(feat)
        count = row.get("Count")
        grouped[feat].append({
            "range_label": row.get("Bin"),
            "score": row.get("Score"),
            "count": count,
            "proportion": (row.get("Percentage") or 0.0) / 100.0,
            "low_confidence": bool(min_bin_size is not None and count is not None and count < min_bin_size)
        })
    return [{"feature": feat, "bins": grouped[feat]} for feat in order]


# ============================================
# Scorecard Endpoints (USMA-47)
# ============================================

@router.post("/scorecard", response_model=ScorecardResponse)
async def generate_clinical_scorecard(
    request: ScorecardRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """
    Generate clinical risk scorecard for a patient
    
    Converts ML prediction to transparent clinical risk score (0-100)
    with risk groups and clinical recommendations
    
    Example request:
    ```json
    {
        "model_name": "xgboost",
        "version": "v1",
        "patient_data": {
            "demographics_age": 35,
            "lab_results_ESR": 45,
            "disease_activity_SLEDAI_score": 8
        },
        "include_feature_scores": true
    }
    ```
    
    Response includes:
    - Risk Score (0-100)
    - Risk Group (Low/Moderate/High/Very High)
    - Clinical Recommendations
    - Feature contributions
    """
    try:
        scorecard_service = ClinicalScorecardService(db)
        
        result = scorecard_service.generate_scorecard(
            model_name=request.model_name,
            version=request.version,
            patient_data=request.patient_data,
            include_feature_scores=request.include_feature_scores
        )
        
        return ScorecardResponse(**result)
    
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model not found: {request.model_name}/{request.version}"
        )
    except Exception as e:
        logger.error(f"Scorecard generation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate scorecard: {str(e)}"
        )


@router.post("/scorecard/by-job", response_model=ScorecardResponse)
async def generate_scorecard_by_job(
    request: ScorecardByJobRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """
    Generate clinical scorecard using a training job ID.

    Looks up the artifact path from the training job record, then runs the scorecard.
    Use the `model_id` returned by GET /ml/models/list as the `job_id`.
    """
    try:
        job = db.query(TrainingJob).filter(TrainingJob.job_id == request.job_id).first()
        if not job:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Training job not found: {request.job_id}"
            )

        artifact_paths = job.artifact_paths or []
        if not artifact_paths:
            result_data = job.result or {}
            single_path = result_data.get("model_artifact_path", "")
            if single_path:
                artifact_paths = [single_path]

        if not artifact_paths:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No model artifacts found for job {request.job_id}. The model may not have been saved to MinIO."
            )

        first_path = artifact_paths[0]
        parts = first_path.split("/")
        if len(parts) < 2:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Unexpected artifact path format: {first_path}"
            )
        minio_model_name = parts[0]
        minio_version = parts[1]

        logger.info(f"Scorecard by-job: job={request.job_id}, minio_model={minio_model_name}, version={minio_version}")

        scorecard_service = ClinicalScorecardService(db)
        result = scorecard_service.generate_scorecard(
            model_name=minio_model_name,
            version=minio_version,
            patient_data=request.patient_data,
            include_feature_scores=request.include_feature_scores
        )
        return ScorecardResponse(**result)

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Scorecard by-job error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate scorecard: {str(e)}"
        )


@router.post("/scorecard/batch")
async def generate_batch_scorecards(
    model_name: str,
    version: str,
    patients_data: List[Dict[str, Any]],
    db: Session = Depends(get_db),
    current_user: User = Depends(require_researcher_or_admin)
):
    """
    Generate scorecards for multiple patients (batch processing)
    
    Useful for risk stratification of patient cohorts
    """
    try:
        scorecard_service = ClinicalScorecardService(db)
        
        scorecards = []
        for patient_data in patients_data:
            scorecard = scorecard_service.generate_scorecard(
                model_name=model_name,
                version=version,
                patient_data=patient_data,
                include_feature_scores=False  # Skip for batch to save time
            )
            scorecards.append(scorecard)
        
        # Calculate summary statistics
        risk_groups = {}
        for sc in scorecards:
            group = sc['risk_group']
            risk_groups[group] = risk_groups.get(group, 0) + 1
        
        # ========================================
        # SAVE SCORECARD BATCH TO MINIO
        # ========================================
        try:
            import pandas as pd
            from datetime import datetime
            import json
            
            # Convert scorecards to DataFrame
            df = pd.DataFrame(scorecards)
            
            # Generate CSV files
            artifacts = {}
            
            # 1. Main scorecard results
            csv_buffer = df.to_csv(index=False)
            artifacts['batch_scorecards.csv'] = csv_buffer.encode('utf-8')
            
            # 2. Risk group summary
            summary_df = pd.DataFrame({
                'risk_group': list(risk_groups.keys()),
                'count': list(risk_groups.values()),
                'percentage': [count/len(scorecards)*100 for count in risk_groups.values()]
            })
            artifacts['risk_group_summary.csv'] = summary_df.to_csv(index=False).encode('utf-8')
            
            # 3. Comprehensive JSON report
            comprehensive_report = {
                'model_name': model_name,
                'model_version': version,
                'total_patients': len(scorecards),
                'risk_group_distribution': risk_groups,
                'generated_at': datetime.now().isoformat(),
                'generated_by': current_user.username,
                'scorecards': scorecards
            }
            artifacts['comprehensive_report.json'] = json.dumps(comprehensive_report, indent=2).encode('utf-8')
            
            # Save to MinIO
            minio_service = get_minio_service()
            scorecard_id = f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            minio_paths = minio_service.save_scorecard_artifacts(
                scorecard_id=scorecard_id,
                artifacts=artifacts,
                metadata={
                    'model_name': model_name,
                    'model_version': version,
                    'total_patients': len(scorecards),
                    'risk_groups': risk_groups,
                    'generated_at': datetime.now().isoformat(),
                    'generated_by': current_user.username
                }
            )
            
            logger.info(f"✓ Saved {len(artifacts)} scorecard artifacts to MinIO")
            
            return {
                'scorecards': scorecards,
                'total_processed': len(scorecards),
                'risk_group_distribution': risk_groups,
                'minio_paths': minio_paths
            }
        
        except Exception as minio_error:
            logger.warning(f"⚠️  Failed to save scorecards to MinIO: {minio_error}")
            # Return results anyway
            return {
                'scorecards': scorecards,
                'total_processed': len(scorecards),
                'risk_group_distribution': risk_groups
            }
    
    except Exception as e:
        logger.error(f"Batch scorecard generation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch scorecard generation failed: {str(e)}"
        )


# ============================================
# Dynamic Scorecard Endpoints (research-grade dynamic binning system)
# ============================================

@router.post("/scorecard/generate", response_model=DynamicScorecardResponse)
async def generate_dynamic_scorecard_route(
    request: DynamicScorecardRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_researcher_or_admin)
):
    """
    Generate a research-grade white-box scorecard with dynamic binning for a
    trained model (base model or ensemble).

    Regenerates the model's exact train/test split deterministically (same
    random_state as training) since it isn't persisted anywhere, fits the
    dynamic-binning scorecard on it, and saves the result to MinIO under
    `{model_name}/{version}/scorecard.json` for the other /scorecard/{scorecard_id}
    routes to read.
    """
    try:
        job, model_name, version = _resolve_model_id_to_minio(db, request.model_id)
        dataset_result = _regenerate_dataset_for_job(db, job)

        threshold_strategy = request.threshold_strategy
        if threshold_strategy is None:
            threshold_strategy = 'youden' if request.use_youden_optimization else 'median'

        scorecard_service = ClinicalScorecardService(db)
        result = scorecard_service.generate_dynamic_scorecard(
            model_name=model_name,
            version=version,
            X_train=dataset_result["X_train"],
            y_train=dataset_result["y_train"],
            X_test=dataset_result.get("X_test"),
            y_test=dataset_result.get("y_test"),
            binning_method=request.binning_method,
            n_bins=request.num_bins,
            min_bin_size=request.min_bin_size,
            threshold_strategy=threshold_strategy,
            min_sensitivity=request.min_sensitivity,
            min_specificity=request.min_specificity,
            manual_threshold=request.manual_threshold
        )

        scorecard_id = _encode_scorecard_id(model_name, version)
        bin_tables = _group_bin_tables(result["bin_tables"], min_bin_size=request.min_bin_size)

        return DynamicScorecardResponse(
            scorecard_id=scorecard_id,
            bin_tables=bin_tables,
            threshold=result.get("optimal_threshold")
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Dynamic scorecard generation error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate dynamic scorecard: {str(e)}"
        )


@router.get("/scorecard/{scorecard_id}/bin-tables")
async def get_scorecard_bin_tables(
    scorecard_id: str,
    feature_name: Optional[str] = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """Get transparent bin-score tables for a generated dynamic scorecard."""
    try:
        model_name, version = _decode_scorecard_id(scorecard_id)
        scorecard_service = ClinicalScorecardService(db)
        scorecard_config = scorecard_service._load_scorecard_json(model_name, version)
        saved_min_bin_size = (scorecard_config.get("scorecard_config") or {}).get("min_bin_size")
        return _group_bin_tables(scorecard_config["bin_tables"], feature_name, min_bin_size=saved_min_bin_size)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error loading bin tables for {scorecard_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scorecard not found or unreadable: {scorecard_id}"
        )


@router.get("/scorecard/{scorecard_id}/risk-stratification")
async def get_scorecard_risk_stratification(
    scorecard_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """Get Youden-optimized threshold and risk stratification performance."""
    try:
        model_name, version = _decode_scorecard_id(scorecard_id)
        scorecard_service = ClinicalScorecardService(db)
        scorecard_config = scorecard_service._load_scorecard_json(model_name, version)

        threshold_metrics = (scorecard_config.get("train_performance") or {}).get("threshold_metrics") or {}

        return {
            "threshold": threshold_metrics.get("threshold", scorecard_config.get("optimal_threshold")),
            "threshold_strategy": threshold_metrics.get("strategy", (scorecard_config.get("scorecard_config") or {}).get("threshold_strategy")),
            "youden_index": threshold_metrics.get("youden_j"),
            "sensitivity": threshold_metrics.get("sensitivity"),
            "specificity": threshold_metrics.get("specificity"),
            "test_performance": scorecard_config.get("test_performance"),
            "class_binarization": scorecard_config.get("class_binarization")
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error loading risk stratification for {scorecard_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scorecard not found or unreadable: {scorecard_id}"
        )


@router.post("/scorecard/{scorecard_id}/calculate-score")
async def calculate_patient_score_route(
    scorecard_id: str,
    request: CalculateScoreRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """Score a single patient against a generated dynamic scorecard."""
    try:
        model_name, version = _decode_scorecard_id(scorecard_id)
        scorecard_service = ClinicalScorecardService(db)
        return scorecard_service.score_patient_dynamic(
            model_name=model_name,
            version=version,
            patient_data=request.patient_data,
            return_breakdown=True
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error calculating patient score for {scorecard_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to calculate patient score: {str(e)}"
        )


@router.get("/scorecard/{scorecard_id}/export")
async def export_scorecard_csv(
    scorecard_id: str,
    export_type: str = "comprehensive",
    db: Session = Depends(get_db),
    current_user: User = Depends(require_researcher_or_admin)
):
    """
    Export scorecard reports to CSV.

    export_type:
    - bin_tables: transparent bin-score tables for all features
    - threshold_report: Youden threshold, score stats, risk stratification performance
    - patient_scores: per-patient scores for the model's held-out test cohort
    - comprehensive: all of the above, concatenated into one file
    """
    try:
        model_name, version = _decode_scorecard_id(scorecard_id)
        scorecard_service = ClinicalScorecardService(db)
        scorecard_config = scorecard_service._load_scorecard_json(model_name, version)
        scorecard_gen = ScorecardGenerator.from_dict(scorecard_config["scorecard_config"])

        X_test = y_test = None
        if export_type in ("patient_scores", "comprehensive"):
            job = _reverse_lookup_job_by_model_version(db, model_name, version)
            if job is not None:
                try:
                    dataset_result = _regenerate_dataset_for_job(db, job)
                    X_test = dataset_result.get("X_test")
                    y_test = dataset_result.get("y_test")
                except HTTPException:
                    X_test = y_test = None

        with tempfile.TemporaryDirectory() as tmp_dir:
            if export_type == "bin_tables":
                path = scorecard_gen.export_bin_tables_to_csv(os.path.join(tmp_dir, "bin_tables.csv"))
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()

            elif export_type == "threshold_report":
                path = scorecard_gen.export_threshold_report_to_csv(
                    os.path.join(tmp_dir, "threshold_report.csv"), X_test=X_test, y_test=y_test
                )
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()

            elif export_type == "patient_scores":
                if X_test is None:
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="No test cohort available to export patient scores for this model"
                    )
                feature_names = list(scorecard_gen.bin_scores_.keys())
                path = scorecard_gen.export_patient_scores_to_csv(
                    X_test[feature_names], os.path.join(tmp_dir, "patient_scores.csv")
                )
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()

            else:  # comprehensive
                report_files = scorecard_gen.export_comprehensive_report(
                    output_dir=tmp_dir, model_name=model_name, version=version, X_test=X_test, y_test=y_test
                )
                sections = []
                for name, p in report_files.items():
                    with open(p, "r", encoding="utf-8") as f:
                        sections.append(f"=== {name} ===\n{f.read()}")
                content = "\n\n".join(sections)

        return Response(
            content=content,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="scorecard_{export_type}.csv"'}
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error exporting scorecard CSV for {scorecard_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to export scorecard: {str(e)}"
        )


# ============================================
# Model Comparison Endpoints (USMA-43)
# ============================================

@router.post("/compare", response_model=ModelComparisonResponse)
async def compare_models(
    request: ModelComparisonRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """
    Compare multiple trained models side-by-side
    
    Helps clinicians select the best model for their use case
    
    Example request:
    ```json
    {
        "model_names": ["xgboost", "lightgbm", "random_forest", "ensemble"],
        "version": "v1",
        "metric": "test_auc"
    }
    ```
    
    Returns ranked list with all metrics for comparison
    """
    try:
        minio = get_minio_service()
        
        models_data = []
        
        for model_name in request.model_names:
            try:
                # Load model metadata
                metadata = minio.load_metadata(model_name, request.version)
                
                # Extract relevant metrics
                model_info = {
                    'model_name': model_name,
                    'version': request.version,
                    'test_auc': metadata.get('test_auc', 0.0),
                    'test_precision': metadata.get('test_precision', 0.0),
                    'test_recall': metadata.get('test_recall', 0.0),
                    'test_f1': metadata.get('test_f1', 0.0),
                    'test_brier_score': metadata.get('test_brier_score', 1.0),
                    'cv_auc': metadata.get('cv_auc', 0.0),
                    'training_time_seconds': metadata.get('training_time_seconds', 0.0),
                    'n_features': len(metadata.get('feature_names', [])),
                    'n_folds': metadata.get('n_folds', 5)
                }
                
                models_data.append(model_info)
            
            except FileNotFoundError:
                logger.warning(f"Model not found: {model_name}/{request.version}")
                continue
        
        if not models_data:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No models found for comparison"
            )
        
        # Sort by requested metric (descending for most metrics, ascending for brier)
        reverse = request.metric != 'test_brier_score'
        models_data.sort(key=lambda x: x.get(request.metric, 0.0), reverse=reverse)
        
        # Identify best model
        best_model = models_data[0]['model_name']
        ranking = [m['model_name'] for m in models_data]
        
        return ModelComparisonResponse(
            models=models_data,
            best_model=best_model,
            comparison_metric=request.metric,
            ranking=ranking
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Model comparison error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model comparison failed: {str(e)}"
        )


@router.get("/compare/detailed/{model_name}")
async def get_detailed_model_metrics(
    model_name: str,
    version: str = "v1",
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """
    Get detailed metrics and information for a specific model
    
    Includes:
    - All performance metrics
    - Hyperparameters
    - Feature names
    - Training configuration
    - Calibration info (if available)
    """
    try:
        minio = get_minio_service()
        metadata = minio.load_metadata(model_name, version)
        
        if not metadata:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Model not found: {model_name}/{version}"
            )
        
        # Build detailed response
        detailed_info = {
            'model_name': model_name,
            'version': version,
            'metrics': {
                'cross_validation': {
                    'cv_auc': metadata.get('cv_auc', 0.0),
                    'oof_auc': metadata.get('oof_auc', 0.0),
                },
                'test_set': {
                    'test_auc': metadata.get('test_auc', 0.0),
                    'test_precision': metadata.get('test_precision', 0.0),
                    'test_recall': metadata.get('test_recall', 0.0),
                    'test_f1': metadata.get('test_f1', 0.0),
                    'test_brier_score': metadata.get('test_brier_score', 0.0)
                }
            },
            'configuration': {
                'n_folds': metadata.get('n_folds', 5),
                'n_features': len(metadata.get('feature_names', [])),
                'feature_names': metadata.get('feature_names', []),
                'class_mapping': metadata.get('class_mapping', {}),
                'requires_scaling': metadata.get('requires_scaling', False),
                'training_time_seconds': metadata.get('training_time_seconds', 0.0)
            },
            'hyperparameters': metadata.get('best_params', {}),
            'calibration': {
                'method': metadata.get('calibration_method', None),
                'thresholds': metadata.get('calibrated_thresholds', None)
            }
        }
        
        return detailed_info
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving model details: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve model details: {str(e)}"
        )


@router.get("/models/available")
async def list_available_models(
    version: str = "v1",
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    """
    List all available trained models in MinIO
    
    Returns list of models with basic information
    """
    try:
        minio = get_minio_service()
        
        # List all objects in ml-models bucket
        objects = minio.client.list_objects('ml-models', recursive=True)
        
        # Extract unique model names
        models = set()
        for obj in objects:
            # Object name format: model_name/version/...
            parts = obj.object_name.split('/')
            if len(parts) >= 2:
                models.add(parts[0])
        
        # Get basic info for each model
        models_info = []
        for model_name in sorted(models):
            try:
                metadata = minio.load_metadata(model_name, version)
                models_info.append({
                    'model_name': model_name,
                    'version': version,
                    'test_auc': metadata.get('test_auc', 0.0),
                    'cv_auc': metadata.get('cv_auc', 0.0),
                    'available': True
                })
            except:
                models_info.append({
                    'model_name': model_name,
                    'version': version,
                    'available': False
                })
        
        return {
            'total_models': len(models_info),
            'models': models_info
        }
    
    except Exception as e:
        logger.error(f"Error listing models: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to list models: {str(e)}"
        )
