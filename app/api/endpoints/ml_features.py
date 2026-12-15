"""
Feature Engineering API Endpoints
Apply feature engineering transformations to datasets
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
import logging
import pandas as pd
from datetime import datetime

from app.core.database import get_db
from app.api.deps import get_current_active_user, require_researcher_or_admin
from app.models.user import User
from app.schemas.feature_engineering import (
    FeatureEngineeringRequest,
    FeatureEngineeringResponse,
    FeatureInfo,
    FeatureEngineeringStatus
)
from app.services.ml_bridge_service import MLBridgeService
from app.ml.feature_engineering_pipeline import FeatureEngineeringPipeline
from app.services.pipeline_run_service import set_feature_selection_summary, set_feature_engineering_summary

logger = logging.getLogger(__name__)
router = APIRouter()

# Column name prefixes that are labels / internal metadata, never predictors.
_FEATURE_EXCLUDE_PREFIXES = ("labels_", "_labeling", "record_id", "patient_id", "id")
# Guard against one-hot explosion from free-text / ID-like categoricals.
_MAX_CATEGORICAL_LEVELS = 20


def _build_model_feature_matrix(df: "pd.DataFrame", target_column: str):
    """
    Build a model-ready feature matrix from a prepared dataframe.

    Numeric columns pass through 1:1; categorical (object/category) columns are
    one-hot encoded (drop_first=True) so clinically meaningful variables like
    sex or ethnicity actually participate in feature selection / correlation
    analysis instead of being silently dropped by a numeric-only filter. This
    mirrors the real training pipeline (FeatureEngineeringPipeline one-hot
    encodes the same way), so previews and training don't diverge.

    Returns (X_df, numeric_cols, encoded_categoricals, skipped_categoricals):
      - X_df: DataFrame of numeric + one-hot indicator columns (bool cast to float)
      - numeric_cols: original numeric predictor names
      - encoded_categoricals: original categorical names that were one-hot encoded
      - skipped_categoricals: [{column, reason}] left out (too high-cardinality / non-scalar)
    """
    def _is_excluded(col_name: str) -> bool:
        return col_name == target_column or any(col_name.startswith(p) for p in _FEATURE_EXCLUDE_PREFIXES)

    numeric_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not _is_excluded(c)
    ]
    categorical_candidates = [
        c for c in df.columns
        if not _is_excluded(c)
        and c not in numeric_cols
        and (df[c].dtype == object or isinstance(df[c].dtype, pd.CategoricalDtype))
    ]

    X_parts = [df[numeric_cols].copy()] if numeric_cols else []
    encoded_categoricals = []
    skipped_categoricals = []
    for c in categorical_candidates:
        col = df[c]
        try:
            n_levels = int(col.nunique(dropna=True))
        except TypeError:
            # unhashable values (lists/dicts) can't be a categorical feature
            skipped_categoricals.append({"column": c, "reason": "non-scalar values"})
            continue
        if n_levels < 2:
            continue  # constant -> carries no signal
        if n_levels > _MAX_CATEGORICAL_LEVELS:
            skipped_categoricals.append({"column": c, "reason": f"{n_levels} distinct values (> {_MAX_CATEGORICAL_LEVELS})"})
            continue
        dummies = pd.get_dummies(col, prefix=c, drop_first=True, dummy_na=False)
        if dummies.shape[1] == 0:
            continue
        X_parts.append(dummies.astype(float))
        encoded_categoricals.append(c)

    X_df = pd.concat(X_parts, axis=1) if X_parts else pd.DataFrame(index=df.index)
    return X_df, numeric_cols, encoded_categoricals, skipped_categoricals


@router.post("/engineer-features", response_model=FeatureEngineeringResponse)
async def engineer_features(
    request: FeatureEngineeringRequest,
    current_user: User = Depends(require_researcher_or_admin),
    db: Session = Depends(get_db)
):
    """
    Apply feature engineering transformations to a dataset
    
    Creates new features:
    - Biomarker ratios (CRP/ESR, NLR, PLR)
    - Temporal features (disease duration)
    - Derived features (inflammation score, organ involvement)
    - Categorical encoding (automatic)
    """
    try:
        logger.info(f"Feature engineering requested for batch {request.import_batch_id} by user {current_user.email}")
        
        # Load data through ML Bridge
        bridge = MLBridgeService(db)
        data_result = bridge.prepare_data_for_ml(
            import_batch_id=request.import_batch_id,
            target_column=request.target_column,
            validate=False,
            drop_unlabeled=False
        )
        
        if not data_result['success']:
            raise HTTPException(status_code=400, detail=f"Failed to load dataset: {data_result.get('error')}")
        
        df = data_result['df']
        original_columns = df.shape[1]
        logger.info(f"Loaded {len(df)} records with {original_columns} features")
        
        # DEBUG: Log available columns
        available_columns = list(df.columns)
        logger.info(f"Available columns ({len(available_columns)}): {', '.join(sorted(available_columns))}")
        
        # Initialize feature engineering pipeline
        pipeline = FeatureEngineeringPipeline(target_column=request.target_column)
        new_features: List[FeatureInfo] = []
        skipped_features = []
        
        # Add ratio features
        if request.enable_ratios:
            if request.crp_esr_ratio:
                if 'biomarkers_crp' in df.columns and 'biomarkers_esr' in df.columns:
                    pipeline.add_ratio_feature('crp_esr_ratio', 'biomarkers_crp', 'biomarkers_esr')
                    new_features.append(FeatureInfo(
                        name='crp_esr_ratio',
                        type='ratio',
                        description='C-Reactive Protein / Erythrocyte Sedimentation Rate',
                        source_columns=['biomarkers_crp', 'biomarkers_esr']
                    ))
                elif 'lab_results_crp' in df.columns and 'lab_results_esr' in df.columns:
                    pipeline.add_ratio_feature('crp_esr_ratio', 'lab_results_crp', 'lab_results_esr')
                    new_features.append(FeatureInfo(
                        name='crp_esr_ratio',
                        type='ratio',
                        description='C-Reactive Protein / Erythrocyte Sedimentation Rate',
                        source_columns=['lab_results_crp', 'lab_results_esr']
                    ))
                elif 'crp' in df.columns and 'esr' in df.columns:
                    pipeline.add_ratio_feature('crp_esr_ratio', 'crp', 'esr')
                    new_features.append(FeatureInfo(
                        name='crp_esr_ratio',
                        type='ratio',
                        description='C-Reactive Protein / Erythrocyte Sedimentation Rate',
                        source_columns=['crp', 'esr']
                    ))
                else:
                    skipped_features.append({
                        'name': 'crp_esr_ratio',
                        'reason': 'Missing columns: need CRP and ESR columns'
                    })
            
            if request.nlr_ratio:
                if 'hematology_neutrophils' in df.columns and 'hematology_lymphocytes' in df.columns:
                    pipeline.add_ratio_feature('nlr', 'hematology_neutrophils', 'hematology_lymphocytes')
                    new_features.append(FeatureInfo(
                        name='nlr',
                        type='ratio',
                        description='Neutrophil-Lymphocyte Ratio (NLR) - inflammation marker',
                        source_columns=['hematology_neutrophils', 'hematology_lymphocytes']
                    ))
                elif 'other_neu%' in df.columns and 'other_lym%' in df.columns:
                    pipeline.add_ratio_feature('nlr', 'other_neu%', 'other_lym%')
                    new_features.append(FeatureInfo(
                        name='nlr',
                        type='ratio',
                        description='Neutrophil-Lymphocyte Ratio (NLR) - inflammation marker',
                        source_columns=['other_neu%', 'other_lym%']
                    ))
                elif 'neutrophils' in df.columns and 'lymphocytes' in df.columns:
                    pipeline.add_ratio_feature('nlr', 'neutrophils', 'lymphocytes')
                    new_features.append(FeatureInfo(
                        name='nlr',
                        type='ratio',
                        description='Neutrophil-Lymphocyte Ratio (NLR) - inflammation marker',
                        source_columns=['neutrophils', 'lymphocytes']
                    ))
                else:
                    skipped_features.append({
                        'name': 'nlr',
                        'reason': 'Missing columns: need neutrophil and lymphocyte columns'
                    })
            
            if request.plr_ratio:
                if 'heother_plt' in df.columns and 'other_lym%' in df.columns:
                    pipeline.add_ratio_feature('plr', 'other_plt', 'other_lym%')
                    new_features.append(FeatureInfo(
                        name='plr',
                        type='ratio',
                        description='Platelet-Lymphocyte Ratio (PLR) - inflammatory state marker',
                        source_columns=['other_plt', 'other_lym%']
                    ))
                elif 'platelets' in df.columns and 'lymphocytes' in df.columns:
                    pipeline.add_ratio_feature('plr', 'platelets', 'lymphocytes')
                    new_features.append(FeatureInfo(
                        name='plr',
                        type='ratio',
                        description='Platelet-Lymphocyte Ratio (PLR) - inflammatory state marker',
                        source_columns=['platelets', 'lymphocytes']
                    ))
                elif 'platelet_count' in df.columns and 'lymphocytes' in df.columns:
                    pipeline.add_ratio_feature('plr', 'platelet_count', 'lymphocytes')
                    new_features.append(FeatureInfo(
                        name='plr',
                        type='ratio',
                        description='Platelet-Lymphocyte Ratio (PLR) - inflammatory state marker',
                        source_columns=['platelet_count', 'lymphocytes']
                    ))
                else:
                    skipped_features.append({
                        'name': 'plr',
                        'reason': 'Missing columns: need platelet and lymphocyte columns'
                    })
        
        # Add temporal features
        if request.enable_temporal:
            if request.disease_duration:
                if 'clinical_diagnosis_date' in df.columns:
                    pipeline.add_temporal_feature(
                        'disease_duration_years',
                        'clinical_diagnosis_date',
                        unit='years'
                    )
                    new_features.append(FeatureInfo(
                        name='disease_duration_years',
                        type='temporal',
                        description='Years since disease diagnosis',
                        source_columns=['clinical_diagnosis_date']
                    ))
                elif 'temporal_date_diagnosed' in df.columns:
                    pipeline.add_temporal_feature(
                        'disease_duration_years',
                        'temporal_date_diagnosed',
                        unit='years'
                    )
                    new_features.append(FeatureInfo(
                        name='disease_duration_years',
                        type='temporal',
                        description='Years since disease diagnosis',
                        source_columns=['temporal_date_diagnosed']
                    ))
                else:
                    skipped_features.append({
                        'name': 'disease_duration_years',
                        'reason': 'Missing columns: need diagnosis date column'
                    })
        
        # Add derived features
        if request.enable_derived:
            if request.inflammation_score:
                if 'biomarkers_crp' in df.columns and 'biomarkers_esr' in df.columns:
                    pipeline.add_derived_feature(
                        'inflammation_index',
                        ['biomarkers_crp', 'biomarkers_esr'],
                        'mean'
                    )
                    new_features.append(FeatureInfo(
                        name='inflammation_index',
                        type='derived',
                        description='Combined inflammation score (mean of CRP and ESR)',
                        source_columns=['biomarkers_crp', 'biomarkers_esr']
                    ))
                elif 'lab_results_crp' in df.columns and 'lab_results_esr' in df.columns:
                    pipeline.add_derived_feature(
                        'inflammation_index',
                        ['lab_results_crp', 'lab_results_esr'],
                        'mean'
                    )
                    new_features.append(FeatureInfo(
                        name='inflammation_index',
                        type='derived',
                        description='Combined inflammation score (mean of CRP and ESR)',
                        source_columns=['lab_results_crp', 'lab_results_esr']
                    ))
                else:
                    skipped_features.append({
                        'name': 'inflammation_index',
                        'reason': 'Missing columns: need CRP and ESR columns'
                    })
            
            if request.organ_involvement:
                organ_cols = [col for col in df.columns if 'clinical_' in col and 'involvement' in col]
                if len(organ_cols) > 0:
                    pipeline.add_derived_feature(
                        'organ_involvement_count',
                        organ_cols,
                        'sum'
                    )
                    new_features.append(FeatureInfo(
                        name='organ_involvement_count',
                        type='derived',
                        description='Number of affected organ systems',
                        source_columns=organ_cols
                    ))
        
        # Apply feature engineering
        df_engineered = pipeline.fit_transform(df)
        engineered_columns = df_engineered.shape[1]
        features_added = engineered_columns - original_columns
        
        logger.info(f"Feature engineering complete: {original_columns} → {engineered_columns} features (+{features_added})")
        if skipped_features:
            logger.warning(f"Skipped {len(skipped_features)} features due to missing columns: {skipped_features}")
        
        # Persist the user-configured FE specs to MinIO so the training pipeline
        # can re-apply the same transformations during dataset generation.
        try:
            import json as _json
            import io as _io
            import os as _os
            from app.services.minio_service import MinIOService as _MinIO
            _minio_svc = _MinIO(
                endpoint=_os.getenv("MINIO_ENDPOINT", "minio:9000"),
                access_key=_os.getenv("MINIO_ROOT_USER", "minio_admin"),
                secret_key=_os.getenv("MINIO_ROOT_PASSWORD", "MinIO_P@ssw0rd_2026"),
                secure=_os.getenv("MINIO_SECURE", "false").lower() == "true"
            )
            _fe_payload = {
                'feature_specs': pipeline.feature_specs,
                'applied_at': datetime.utcnow().isoformat(),
                'applied_feature_names': [f.name for f in new_features],
                'import_batch_id': request.import_batch_id,
            }
            _config_bytes = _json.dumps(_fe_payload).encode('utf-8')
            _obj_name = f"feature-engineering/{request.import_batch_id}/user_specs.json"
            _minio_svc.client.put_object(
                "ml-datasets",
                _obj_name,
                _io.BytesIO(_config_bytes),
                length=len(_config_bytes),
                content_type="application/json"
            )
            logger.info(f"Saved FE user specs to MinIO: {_obj_name}")
        except Exception as _fe_save_err:
            logger.warning(f"Could not save FE specs to MinIO (non-fatal): {_fe_save_err}")

        try:
            set_feature_engineering_summary(
                db, request.import_batch_id,
                {
                    "engineering_config": request.dict(exclude={"import_batch_id", "target_column"}),
                    "new_features": [f.name for f in new_features],
                    "features_added": features_added,
                },
                user_id=current_user.id,
            )
        except Exception as _fe_persist_err:
            logger.warning(f"Could not persist feature engineering summary (non-fatal): {_fe_persist_err}")

        return FeatureEngineeringResponse(
            success=True,
            message=f"Successfully engineered {features_added} new features",
            import_batch_id=request.import_batch_id,
            original_feature_count=original_columns,
            engineered_feature_count=engineered_columns,
            new_features=new_features,
            features_added=features_added,
            skipped_features=skipped_features,
            available_columns=sorted(available_columns)
        )
        
    except Exception as e:
        logger.error(f"Feature engineering failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Feature engineering failed: {str(e)}")


@router.get("/feature-status/{import_batch_id}", response_model=FeatureEngineeringStatus)
async def get_feature_engineering_status(
    import_batch_id: str,
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db)
):
    """
    Get feature engineering status for a dataset
    
    Returns information about whether features have been engineered
    and what features exist.
    """
    try:
        # Load data to check features
        bridge = MLBridgeService(db)
        data_result = bridge.prepare_data_for_ml(
            import_batch_id=import_batch_id,
            validate=False,
            drop_unlabeled=False
        )
        
        if not data_result['success']:
            raise HTTPException(status_code=404, detail="Dataset not found")
        
        df = data_result['df']
        
        # Check for engineered feature markers
        engineered_features = [
            col for col in df.columns 
            if any(marker in col for marker in ['_ratio', '_index', '_duration', '_count', 'nlr', 'plr'])
        ]
        
        return FeatureEngineeringStatus(
            import_batch_id=import_batch_id,
            is_engineered=len(engineered_features) > 0,
            features_count=df.shape[1],
            engineered_features=engineered_features
        )
        
    except Exception as e:
        logger.error(f"Failed to get feature status: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ────────────────────────────────────────────────────────────────────
# GET /feature-columns/{import_batch_id}
# Returns all numeric feature column names available for a batch.
# Used by the frontend clinician selection checklist.
# ────────────────────────────────────────────────────────────────────
@router.get("/feature-columns/{import_batch_id}")
async def get_feature_columns(
    import_batch_id: str,
    target_column: str = "labels_disease_classification",
    current_user: User = Depends(get_current_active_user),
    db: Session = Depends(get_db),
):
    """Return all available feature column names (excluding label/metadata columns)."""
    try:
        bridge = MLBridgeService(db)
        data_result = bridge.prepare_data_for_ml(
            import_batch_id=import_batch_id,
            target_column=target_column,
            validate=False,
            drop_unlabeled=False,
        )
        if not data_result["success"]:
            raise HTTPException(status_code=404, detail="Dataset not found or could not be loaded")

        df: pd.DataFrame = data_result["df"]

        # Exclude label columns, internal metadata, and string-only columns
        exclude_prefixes = ("labels_", "_labeling", "record_id", "patient_id", "id")
        feature_cols = [
            c for c in df.columns
            if not any(c.startswith(p) for p in exclude_prefixes)
            and c != target_column
        ]

        # Separate numeric from categorical
        numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
        categorical_cols = [c for c in feature_cols if c not in numeric_cols]

        return {
            "import_batch_id": import_batch_id,
            "total_features": len(feature_cols),
            "numeric_features": sorted(numeric_cols),
            "categorical_features": sorted(categorical_cols),
            "all_features": sorted(feature_cols),
            "n_rows": len(df),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"get_feature_columns failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ────────────────────────────────────────────────────────────────────
# POST /detect-correlations/{import_batch_id}
# Identifies feature pairs above a Pearson correlation threshold.
# Research basis: remove one from each highly-correlated pair before
# LASSO to reduce multicollinearity on small datasets.
# ────────────────────────────────────────────────────────────────────
@router.post("/detect-correlations/{import_batch_id}")
async def detect_correlated_features(
    import_batch_id: str,
    threshold: float = 0.85,
    target_column: str = "labels_disease_classification",
    current_user: User = Depends(require_researcher_or_admin),
    db: Session = Depends(get_db),
):
    """
    Compute Pearson correlation matrix and flag feature pairs
    whose |r| ≥ threshold.  For each correlated pair, one feature
    is recommended for removal (the one with lower variance).
    """
    import numpy as np

    if not (0.0 < threshold < 1.0):
        raise HTTPException(status_code=400, detail="threshold must be between 0 and 1")

    try:
        bridge = MLBridgeService(db)
        data_result = bridge.prepare_data_for_ml(
            import_batch_id=import_batch_id,
            target_column=target_column,
            validate=False,
            drop_unlabeled=False,
        )
        if not data_result["success"]:
            raise HTTPException(status_code=404, detail="Dataset not found")

        df: pd.DataFrame = data_result["df"]

        # Numeric columns plus one-hot-encoded categoricals (same matrix LASSO
        # sees), so a categorical level that is collinear with another predictor
        # is actually flagged instead of silently ignored.
        X_df, numeric_cols, encoded_categoricals, skipped_categoricals = _build_model_feature_matrix(df, target_column)
        feature_cols = list(X_df.columns)

        if len(feature_cols) < 2:
            return {
                "import_batch_id": import_batch_id,
                "threshold": threshold,
                "n_features_checked": len(feature_cols),
                "n_numeric_features": len(numeric_cols),
                "encoded_categoricals": encoded_categoricals,
                "skipped_categoricals": skipped_categoricals,
                "correlated_pairs": [],
                "features_to_remove": [],
                "features_to_keep": feature_cols,
            }

        corr_matrix = X_df.corr(method="pearson").abs()
        spearman_matrix = X_df.corr(method="spearman")

        # Collect pairs above threshold (upper triangle only, skip diagonal)
        correlated_pairs = []
        features_to_remove = set()
        for i in range(len(feature_cols)):
            for j in range(i + 1, len(feature_cols)):
                r = corr_matrix.iloc[i, j]
                if pd.isna(r) or r < threshold:
                    continue
                col_a = feature_cols[i]
                col_b = feature_cols[j]
                # Recommend removing the lower-variance feature
                var_a = float(X_df[col_a].var())
                var_b = float(X_df[col_b].var())
                remove = col_a if var_a <= var_b else col_b
                features_to_remove.add(remove)
                spearman_r = spearman_matrix.iloc[i, j]
                correlated_pairs.append({
                    "feature_a": col_a,
                    "feature_b": col_b,
                    "correlation": round(float(r), 4),
                    "spearman": round(float(spearman_r), 4) if pd.notna(spearman_r) else None,
                    "recommended_remove": remove,
                })

        # Sort by descending |r|
        correlated_pairs.sort(key=lambda x: x["correlation"], reverse=True)

        return {
            "import_batch_id": import_batch_id,
            "threshold": threshold,
            "n_features_checked": len(feature_cols),
            "n_numeric_features": len(numeric_cols),
            "encoded_categoricals": encoded_categoricals,
            "skipped_categoricals": skipped_categoricals,
            "correlated_pairs": correlated_pairs,
            "features_to_remove": sorted(features_to_remove),
            "features_to_keep": sorted(set(feature_cols) - features_to_remove),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"detect_correlated_features failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ────────────────────────────────────────────────────────────────────
# POST /lasso-feature-selection/{import_batch_id}
# LASSO (L1-penalised LogisticRegression) for classification tasks.
# Matches the research paper methodology: features whose coefficients
# are shrunk to zero are dropped; the rest are returned ranked by
# mean |coefficient| across classes.
# ────────────────────────────────────────────────────────────────────
@router.post("/lasso-feature-selection/{import_batch_id}")
async def run_lasso_feature_selection(
    import_batch_id: str,
    alpha: float = 0.00001,
    target_column: str = "labels_disease_classification",
    max_iter: int = 2000,
    use_cv: bool = False,
    tie_breaking: str = "min_cv_loss",
    compute_correlations: bool = False,
    correlation_threshold: float = 0.80,
    compute_stability: bool = False,
    n_resamples: int = 20,
    random_state: int = 42,
    analysis_type: str = "auto",
    current_user: User = Depends(require_researcher_or_admin),
    db: Session = Depends(get_db),
):
    """
    Run L1-regularized feature selection — a preview tool, not a train/test split.

    Two modes:
    - Manual (default, use_cv=False): fit once at the given `alpha`. For small
      datasets (n~100) the research framework recommends a very low alpha
      (0.00001–0.0001) so the L1 penalty is weak enough to keep most
      informative features rather than aggressively zeroing them out.
    - Cross-validated (use_cv=True): search a log-spaced alpha/C grid with
      stratified CV and pick a candidate per `tie_breaking`
      ('min_cv_loss' or 'one_standard_error').

    Delegates the actual fitting to DatasetGenerator._lasso_feature_selection -
    the same, leakage-safety-reviewed implementation the real training pipeline
    uses - so this preview and real training never silently diverge in how
    features get selected.

    Returns features ranked by |coefficient|, zero-coefficient features marked
    'removed', plus degenerate-case warnings, optional correlation pairs,
    optional selection-stability frequencies (via resampling), and a
    reproducibility block (params, seed, library versions, timestamp).

    analysis_type: 'auto' (default) lets the target's own values decide
    classification vs. regression; this endpoint is classification-only by
    design (the target is always label-encoded below), so 'regression' is
    rejected with a 400 - use the full training pipeline for a regression
    preview instead.
    """
    from app.ml.training.dataset_generator import DatasetGenerator
    from sklearn.preprocessing import LabelEncoder

    if alpha <= 0:
        raise HTTPException(status_code=400, detail="alpha must be > 0")
    if tie_breaking not in ("min_cv_loss", "one_standard_error"):
        raise HTTPException(status_code=400, detail="tie_breaking must be 'min_cv_loss' or 'one_standard_error'")
    if analysis_type not in ("auto", "classification", "regression"):
        raise HTTPException(status_code=400, detail="analysis_type must be 'auto', 'classification', or 'regression'")
    if analysis_type == "regression":
        # This preview endpoint always label-encodes y to class codes (see
        # below) - treating those codes as a regression target has no real
        # meaning. Regression previews aren't supported here by design.
        raise HTTPException(
            status_code=400,
            detail="This preview endpoint is for classification targets only; analysis_type='regression' is not supported here."
        )

    try:
        bridge = MLBridgeService(db)
        data_result = bridge.prepare_data_for_ml(
            import_batch_id=import_batch_id,
            target_column=target_column,
            validate=False,
            drop_unlabeled=True,  # LASSO needs labels
        )
        if not data_result["success"]:
            raise HTTPException(status_code=404, detail=f"Dataset not found: {data_result.get('error')}")

        df: pd.DataFrame = data_result["df"]

        # Target vector
        if target_column not in df.columns:
            raise HTTPException(status_code=400, detail=f"Target column '{target_column}' not found in dataset")

        y_raw = df[target_column].dropna()
        if len(y_raw) < 10:
            raise HTTPException(status_code=400, detail="Too few labelled records for LASSO (need ≥ 10)")

        df = df.loc[y_raw.index]

        # Feature matrix. Numeric columns enter directly; categorical columns
        # are one-hot encoded so clinically meaningful variables like sex or
        # ethnicity actually participate in LASSO instead of being silently
        # dropped by a numeric-only filter. Shared with detect-correlations so
        # both views of the same batch see the same predictors, and mirrors the
        # training pipeline's one-hot handling.
        X_df, numeric_cols, encoded_categoricals, skipped_categoricals = _build_model_feature_matrix(df, target_column)
        if X_df.shape[1] == 0:
            raise HTTPException(
                status_code=400,
                detail="No usable feature columns found (no numeric or low-cardinality categorical predictors)"
            )
        feature_cols = list(X_df.columns)

        # Encode labels (nominal classes -> integer codes, same convention the
        # training pipeline uses so _lasso_feature_selection's classification
        # auto-detection recognizes this as a classification target)
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y_raw.astype(str)), index=X_df.index)
        n_classes = len(le.classes_)

        gen = DatasetGenerator(db)
        _, _, selected_features, report = gen._lasso_feature_selection(
            X_df, y,
            X_test=None,
            alpha=alpha,
            random_state=random_state,
            manual_alpha=(None if use_cv else alpha),
            tie_breaking=tie_breaking,
            compute_correlations=compute_correlations,
            correlation_threshold=correlation_threshold,
            compute_stability=compute_stability,
            n_resamples=n_resamples,
            analysis_type=analysis_type,
            categorical_source_columns=(encoded_categoricals or None),
        )

        # Surface excluded categoricals as warnings so a silent drop is visible.
        for sk in skipped_categoricals:
            report["warnings"].append(
                f"Categorical column '{sk['column']}' was not encoded ({sk['reason']}) and is excluded from feature selection."
            )

        coefficients = report["coefficients"]
        results = [
            {
                "feature": col,
                "mean_abs_coef": round(abs(coefficients.get(col, 0.0)), 6),
                "selected": col in selected_features,
            }
            for col in feature_cols
        ]
        results.sort(key=lambda x: x["mean_abs_coef"], reverse=True)
        removed = [r["feature"] for r in results if not r["selected"]]

        if not selected_features:
            report["warnings"].append("0 features selected at this strength - try a lower alpha or enable cross-validated alpha search.")

        set_feature_selection_summary(
            db, import_batch_id,
            {
                "mode": report["mode"],
                "tie_breaking": report["tie_breaking"],
                "alpha_used": report["alpha_used"],
                "correlation_threshold": correlation_threshold if compute_correlations else None,
                "n_features_selected": len(selected_features),
                "n_features_input": len(feature_cols),
                # Names + grouping so the clinician Review page can show WHICH
                # features LASSO kept, not just how many. Capped to stay small.
                "selected_features": selected_features[:50],
                "encoded_categoricals": encoded_categoricals,
                "analysis_type": report["analysis_type"],
                "reproducibility": report["reproducibility"],
            },
            user_id=current_user.id
        )

        return {
            "import_batch_id": import_batch_id,
            "target_column": target_column,
            "alpha": alpha,
            "mode": report["mode"],
            "tie_breaking": report["tie_breaking"],
            "alpha_used": report["alpha_used"],
            "C_value": round(report["C_used"], 6) if report["C_used"] else None,
            "n_labeled_records": len(y),
            "n_classes": n_classes,
            "class_labels": list(le.classes_),
            "n_features_input": len(feature_cols),
            "n_features_selected": len(selected_features),
            "n_features_removed": len(removed),
            # Source-column accounting so the UI can reconcile raw columns ->
            # model features (numeric pass through 1:1, each categorical fans
            # out into one-or-more indicator columns).
            "n_source_columns": len(numeric_cols) + len(encoded_categoricals) + len(skipped_categoricals),
            "n_numeric_features": len(numeric_cols),
            "encoded_categoricals": encoded_categoricals,
            "skipped_categoricals": skipped_categoricals,
            "features": results,          # all features with scores
            "selected_features": selected_features,
            "removed_features": removed,
            # Dummy columns grouped back to their original variable (e.g.
            # demographics_sex_M -> demographics_sex) with a single selected flag.
            "coefficients_by_variable": report.get("coefficients_by_variable"),
            "stability_by_variable": report.get("stability_by_variable"),
            "warnings": report["warnings"],
            "correlation_pairs": report["correlation_pairs"],
            "stability": report["stability"],
            "analysis_type": report["analysis_type"],
            "is_classification": report["is_classification"],
            "reproducibility": report["reproducibility"],
        }
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        logger.error(f"lasso_feature_selection failed: {e}\n{tb}")
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}\n\nTraceback:\n{tb}")
