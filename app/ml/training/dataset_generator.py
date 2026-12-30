"""
Training Dataset Generator (Layer 6)
Generates training datasets with feature engineering from cleaned data
Uses FlexibleDatasetWide - NO HARDCODED SCHEMA
Includes ML data validation before training
Uses FeatureEngineeringPipeline for reproducible transformations
Uses MLBridgeService for data pipeline → ML pipeline transformation
"""
from app.core.config import settings as _cfg_settings
import pandas as pd
import numpy as np
import json
from sqlalchemy.orm import Session
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import logging
from sqlalchemy import text

from app.models.flexible_data import FlexibleDatasetWide, ImportPreviewStaging
from app.services.ml_data_validator import MLDataValidator
from app.ml.feature_engineering_pipeline import FeatureEngineeringPipeline
from app.services.ml_bridge_service import MLBridgeService
from app.services.data_provenance_service import DataProvenanceService
from app.ml.training.preprocessing_utils import DataPreprocessor, create_composite_pathological_features

logger = logging.getLogger(__name__)


class DatasetGenerator:
    """
    Generate ML training datasets from fact tables with feature engineering
    
    Features generated:
    - Demographics (age, gender, ethnicity)
    - Laboratory values (latest)
    - Laboratory trends (slopes, changes over time)
    - Medications (current, historical counts)
    - Temporal features (time since diagnosis, etc.)
    - Calculated ratios
    """
    
    def __init__(self, db: Session):
        self.db = db
        self.bridge_service = MLBridgeService(db)
        self.provenance_service = DataProvenanceService(db)
        # Populated by _extract_base_features() with the raw-column "leaf" names
        # (e.g. 'sledai') that auto/rule-based labeling used to derive a label -
        # generate_training_dataset() excludes any feature column matching one of
        # these, so a label never trivially leaks back in via the column it was computed from.
        self._label_source_leaves: set = set()
        
    def generate_training_dataset(
        self,
        batch_id: str,
        target_column: str = "labels_disease_classification",
        min_events_per_patient: int = 2,
        test_size: float = 0.2,
        random_state: int = 42,
        create_separate_feature_sets: bool = True,
        scaling_strategy: str = 'standard',
        use_lasso_feature_selection: bool = True,
        lasso_alpha: float = 0.01,
        lasso_manual_alpha: Optional[float] = None,
        lasso_tie_breaking: str = 'min_cv_loss',
        lasso_compute_correlations: bool = False,
        lasso_compute_stability: bool = False,
        lasso_n_resamples: int = 20,
        lasso_analysis_type: str = 'auto',
        skip_preprocessing: bool = False,
        # NEW RESEARCH-ALIGNED PREPROCESSING PARAMETERS
        apply_imputation: bool = True,
        imputation_numeric_strategy: str = 'median',
        imputation_categorical_strategy: str = 'most_frequent',
        apply_winsorization: bool = True,
        winsorize_limits: Tuple[float, float] = (0.01, 0.01),
        apply_composite_features: bool = True,
        composite_low_percentile: float = 10.0,
        composite_high_percentile: float = 70.0,
        use_sledai_binary: bool = False,
        sledai_threshold: float = 4.0,
        sledai_column: str = 'disease_activity_SLEDAI_score'
    ) -> Dict:
        """
        Generate complete training dataset with train/test split
        NO HARDCODED SCHEMA - dynamic target column from JSONB data
        
        FULLY CONFIGURABLE PREPROCESSING - researcher's playground!
        
        Args:
            target_column: Column name for target variable (e.g., 'labels_disease_classification')
            min_events_per_patient: Minimum data quality threshold
            test_size: Proportion for test set (default 0.2, study uses 0.35)
            random_state: Random seed for reproducibility
            create_separate_feature_sets: If True, creates both raw (for trees) and scaled (for linear)
            scaling_strategy: 'standard' (StandardScaler), 'minmax' (MinMaxScaler), or 'robust' (RobustScaler)
            use_lasso_feature_selection: If True, applies LASSO to remove redundant/noisy features
            lasso_alpha: Regularization strength for LASSO (lower = more features kept)
            lasso_analysis_type: 'auto' (default - infer classification vs. regression from the
                target), or an explicit 'classification' / 'regression' override
            skip_preprocessing: If True, skips ALL ML preprocessing (scaling, LASSO) - ADVANCED USERS ONLY
            
            # NEW RESEARCH-ALIGNED PREPROCESSING (All Optional & Configurable)
            apply_imputation: If True, impute missing values (study: median/mode)
            imputation_numeric_strategy: 'median', 'mean', 'most_frequent', 'constant'
            imputation_categorical_strategy: 'most_frequent', 'constant'
            apply_winsorization: If True, cap outliers at percentiles (study: 1%/99%)
            winsorize_limits: (lower, upper) as proportions, e.g., (0.01, 0.01) = 1%/99%
            apply_composite_features: If True, create pathological state features
            composite_low_percentile: Percentile for "low" blood counts (study: 10th)
            composite_high_percentile: Percentile for "high" liver enzymes (study: 70th)
            use_sledai_binary: If True, create binary target from SLEDAI score (study approach)
            sledai_threshold: SLEDAI cutoff for binary classification (study: 4.0)
            sledai_column: Column containing SLEDAI score
            
        Returns:
            Dictionary containing:
                - X_train, X_test: Raw feature matrices (for tree models)
                - X_train_scaled, X_test_scaled: Scaled features (for linear models)
                - y_train, y_test: Target vectors
                - feature_names: List of feature names
                - scaler: Fitted scaler object (for inference)
                - selected_features: List of features selected by LASSO (if enabled)
                - preprocessing_metadata: Details of all preprocessing steps applied
                - metadata: Dataset metadata
        """
        logger.info(f"Starting dataset generation for batch: {batch_id}")
        logger.info(f"  Target column: {target_column}")
        logger.info(f"  Separate feature sets: {create_separate_feature_sets}")
        logger.info(f"  Skip preprocessing: {skip_preprocessing}")
        
        if skip_preprocessing:
            logger.warning(
                "⚠️ skip_preprocessing=True - ML pipeline will NOT apply scaling/feature selection! "
                "Ensure Layer 5 already did ML-compatible preprocessing."
            )
        
        # Step 0: VALIDATE DATA FOR ML TRAINING (FLEXIBLE - warns but allows proceeding)
        logger.info("Validating data for ML training...")
        validator = MLDataValidator(self.db)
        validation_report = validator.validate_for_ml_training(
            target_column=target_column,
            min_samples=100
        )
        
        # Log validation results
        logger.info(f"Validation status: {validation_report['status']}")
        logger.info(f"Total records: {validation_report['total_records']}")
        logger.info(f"Labeled records: {validation_report['labeled_records']}")
        logger.info(f"Unlabeled records: {validation_report['unlabeled_records']}")
        
        # Show warnings (but continue)
        if validation_report['warnings']:
            for warning in validation_report['warnings']:
                logger.warning(f"⚠️  {warning}")
        
        # Show recommendations
        if validation_report['recommendations']:
            for rec in validation_report['recommendations']:
                logger.info(f"💡 Recommendation: {rec}")
        
        # CRITICAL ISSUES: Stop training
        if not validation_report['can_proceed']:
            critical_issues = [issue for issue in validation_report['issues'] if issue.get('severity') == 'critical']
            error_msg = "Cannot proceed with training:\n"
            for issue in critical_issues:
                error_msg += f"  - {issue['message']}\n"
                error_msg += f"    Recommendation: {issue['recommendation']}\n"
            raise ValueError(error_msg)
        
        logger.info("✅ Validation complete - proceeding with dataset generation")
        
        # Step 1: Extract base features from FlexibleDatasetWide
        df = self._extract_base_features(batch_id=batch_id)
        logger.info(f"Extracted base features: {df.shape}")
        
        # Step 2: Engineer features dynamically using FeatureEngineeringPipeline
        df, feature_pipeline = self._engineer_features_with_pipeline(
            df, target_column,
            apply_composite_features=apply_composite_features,
            composite_low_percentile=composite_low_percentile,
            composite_high_percentile=composite_high_percentile,
            batch_id=batch_id
        )
        logger.info(f"After feature engineering: {df.shape}")
        
        # Step 2.5: Apply research-aligned preprocessing (FULLY CONFIGURABLE)
        preprocessor = DataPreprocessor()
        preprocessing_metadata = {}
        
        if not skip_preprocessing:
            logger.info("=" * 80)
            logger.info("RESEARCH-ALIGNED PREPROCESSING PIPELINE")
            logger.info("=" * 80)
            
            # 2.5.1: Imputation (study: median for continuous, mode for categorical)
            if apply_imputation:
                logger.info("Step 2.5.1: Imputation (Missing Value Handling)")
                df, impute_meta = preprocessor.impute_missing_values(
                    df,
                    numeric_strategy=imputation_numeric_strategy,
                    categorical_strategy=imputation_categorical_strategy,
                    target_column=target_column
                )
                preprocessing_metadata['imputation'] = impute_meta
                logger.info(f"  ✅ Imputed {impute_meta['total_values_imputed']} missing values")
            else:
                logger.info("Step 2.5.1: Imputation SKIPPED (apply_imputation=False)")
            
            # 2.5.2: Winsorization (study: 1% and 99% quantiles)
            if apply_winsorization:
                logger.info(f"Step 2.5.2: Winsorization (Outlier Handling at {winsorize_limits[0]*100}%/{(1-winsorize_limits[1])*100}% percentiles)")
                df, winsorize_meta = preprocessor.winsorize_outliers(
                    df,
                    limits=winsorize_limits,
                    exclude_columns=[target_column]
                )
                preprocessing_metadata['winsorization'] = winsorize_meta
                logger.info(f"  ✅ Winsorized {len(winsorize_meta['columns_winsorized'])} columns")
            else:
                logger.info("Step 2.5.2: Winsorization SKIPPED (apply_winsorization=False)")
            
            logger.info("=" * 80)
        else:
            logger.info("⚠️ Research preprocessing SKIPPED (skip_preprocessing=True)")
        
        # Step 2.6: Create SLEDAI binary target if requested (study approach)
        if use_sledai_binary:
            if sledai_column in df.columns:
                logger.info(f"Creating SLEDAI binary target from '{sledai_column}' (threshold={sledai_threshold})")
                df, sledai_meta = preprocessor.create_binary_target(
                    df,
                    source_column=sledai_column,
                    threshold=sledai_threshold,
                    target_name='target_sledai_binary',
                    above_is_positive=True
                )
                # Replace target column with SLEDAI binary
                target_column = 'target_sledai_binary'
                preprocessing_metadata['sledai_binary'] = sledai_meta
                logger.info(f"  ✅ SLEDAI binary target created: {sledai_meta['class_distribution']}")
            else:
                logger.warning(f"SLEDAI column '{sledai_column}' not found, skipping binary target creation")
        
        # Step 3: Filter records with insufficient data
        df = self._filter_patients(df, min_events_per_patient)
        logger.info(f"After filtering: {df.shape}")
        
        # Step 4: Prepare target variable
        if target_column not in df.columns:
            # Auto-detect: try known label columns in priority order
            label_priority = ['labels_disease_classification', 'labels_disease_severity', 'labels_custom']
            auto_detected = None

            # Pass 1: exact column name with non-null values
            for candidate in label_priority:
                if candidate in df.columns:
                    non_null = df[candidate].notna().sum()
                    if non_null > 0:
                        auto_detected = candidate
                        logger.warning(
                            f"Target column '{target_column}' not found. "
                            f"Auto-switching to '{candidate}' which has {non_null} labeled records."
                        )
                        break

            # Pass 2: one-hot encoded variants (e.g. labels_disease_severity_Moderate)
            # These come from JSONB dicts like {"Moderate": 1, "Severe": 0} or from
            # preprocessing pipelines that one-hot-encode the label column.
            if not auto_detected:
                for candidate in label_priority:
                    onehot_cols = sorted([
                        col for col in df.columns if col.startswith(candidate + '_')
                    ])
                    if onehot_cols:
                        logger.warning(
                            f"Target column '{target_column}' not found as a flat column. "
                            f"Found one-hot encoded variant: {onehot_cols}. "
                            f"Reconstructing '{candidate}' label from argmax."
                        )
                        # Convert one-hot columns to numeric and take argmax per row
                        numeric_oh = df[onehot_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
                        argmax_indices = numeric_oh.values.argmax(axis=1)
                        class_names = [col[len(candidate) + 1:] for col in onehot_cols]
                        reconstructed = [class_names[i] for i in argmax_indices]
                        # Mark rows where ALL one-hot values are 0 as unlabeled (NaN)
                        all_zero = numeric_oh.max(axis=1) == 0
                        df[candidate] = reconstructed
                        df.loc[all_zero, candidate] = None
                        # Drop the one-hot columns so they don't become features
                        df = df.drop(columns=onehot_cols, errors='ignore')
                        auto_detected = candidate
                        break

            if auto_detected:
                target_column = auto_detected
            else:
                available_cols = [col for col in df.columns if 'label' in col.lower() or 'target' in col.lower()]
                raise ValueError(
                    f"Target column '{target_column}' not found in dataset. "
                    f"Available label columns: {available_cols}"
                )
        
        # CRITICAL: Drop unlabeled records (those with NaN/null target values)
        initial_count = len(df)
        df = df[df[target_column].notna()].copy()
        dropped_count = initial_count - len(df)
        
        if len(df) == 0:
            raise ValueError(
                f"No labeled records found! All {initial_count} records missing target column '{target_column}'. "
                "Please label some records before training."
            )
        
        logger.info(f"Dropped {dropped_count} unlabeled records. Training on {len(df)} labeled records.")
        
        # Remove identifier columns before creating feature matrix.
        # NOTE: also drop row-index / ordering columns (e.g. 'row_number_in_original',
        # often surfaced as 'other_row_number_in_original') — a row's position in the
        # source file is not a biomarker, and letting it become a feature is data
        # leakage that silently inflates every reported metric.
        # Patient/admission identifiers memorise the label the same way a row index
        # does (every id maps to one patient's outcome), so they must never be features.
        _ID_TOKENS = (
            'hospitalization_number', 'hospital_number', 'admission_number',
            'visit_number', 'patient_number', 'medical_record', 'mrn',
            # Direct PII — never a biomarker, and using it as a feature both leaks
            # (memorises the patient) and is a privacy violation.
            'contact_information', 'contact_info', 'phone', 'telephone',
            'email', 'address', 'patient_name', 'full_name',
        )
        def _is_index_col(name: str) -> bool:
            n = name.lower()
            return (
                'id' in n or 'record' in n or 'dataset_type' in n
                or 'row_number' in n or 'row_num' in n or 'rownum' in n
                or n in ('index', 'unnamed: 0', 'unnamed:0') or n.endswith('_index')
                or any(tok in n for tok in _ID_TOKENS)
            )
        id_cols = [col for col in df.columns if _is_index_col(col)]
        # Free-text clinical-diagnosis columns name the diagnosis/organs in words
        # (e.g. 'clinical_diagnosis_SLE; LN; ILD; Blood system') — they encode the
        # label rather than measure a biomarker, so for a biomarker-based model
        # (Zhu et al.) they are leakage. NOTE: scoped to 'clinical_diagnosis' so
        # legitimate temporal features like 'time_since_diagnosis' are kept.
        diagnosis_cols = [col for col in df.columns if 'clinical_diagnosis' in col.lower()]
        if diagnosis_cols:
            logger.warning(
                f"Excluding {len(diagnosis_cols)} clinical-diagnosis column(s) from "
                f"features (free-text diagnosis encodes the label, not a biomarker)."
            )
        # Also drop other label columns that are not the target (they're outputs, not features)
        other_label_cols = [col for col in df.columns if col.startswith('labels_') and col != target_column]
        # Also drop the raw column(s) the target label was derived from (e.g. 'other_sledai'
        # when the label was thresholded from 'sledai') - otherwise the model trivially
        # "predicts" the label by reading it straight back off this proxy column.
        leakage_source_cols = [
            col for col in df.columns
            if col != target_column and any(
                col.lower() == leaf or col.lower().endswith('_' + leaf)
                for leaf in self._label_source_leaves
            )
        ]
        if leakage_source_cols:
            logger.warning(
                f"Excluding {len(leakage_source_cols)} column(s) from features because the "
                f"target was derived from them (label leakage guard): {leakage_source_cols}"
            )
        columns_to_drop = list(set(id_cols + diagnosis_cols + other_label_cols + leakage_source_cols + [target_column]))

        X = df.drop(columns=columns_to_drop)
        y = df[target_column]
        original_feature_names = X.columns.tolist()
        
        # CRITICAL: Encode categorical target labels to numeric (for sklearn models)
        label_encoder = None
        class_mapping = None
        if y.dtype == 'object' or pd.api.types.is_categorical_dtype(y):
            logger.info(f"Target column contains categorical labels: {y.unique()}")
            logger.info("Encoding categorical labels to numeric values...")
            
            from sklearn.preprocessing import LabelEncoder
            label_encoder = LabelEncoder()
            y_encoded = label_encoder.fit_transform(y)
            
            # Create class mapping for interpretability
            class_mapping = {label: int(code) for code, label in enumerate(label_encoder.classes_)}
            logger.info(f"Label encoding mapping: {class_mapping}")
            
            # Replace y with encoded version
            y = pd.Series(y_encoded, index=y.index, name=target_column)
            logger.info(f"✅ Target labels encoded: {dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))}")
        
        # CRITICAL: Check for minimum number of classes
        unique_classes = y.nunique()
        class_counts = y.value_counts().to_dict()
        
        if unique_classes < 2:
            raise ValueError(
                f"Insufficient classes for classification training!\n"
                f"  - Found {unique_classes} unique class: {list(y.unique())}\n"
                f"  - Need at least 2 different classes for binary/multiclass classification\n"
                f"  - Class distribution: {class_counts}\n\n"
                f"💡 Solution: Add labels with different disease classifications.\n"
                f"   Go to Label Assignment UI and ensure you have multiple diagnoses (e.g., RA, SLE, Mixed)"
            )
        
        logger.info(f"✅ Class validation passed: {unique_classes} classes found - {class_counts}")
        
        logger.info(f"Feature matrix before split: {X.shape}")

        # Step 5: Train/test split FIRST (stratified). Everything after this
        # point - LASSO/L1 feature selection, imputation, scaling - must fit
        # only on X_train and merely transform X_test, or test-set values
        # leak into feature selection and distort the "held-out" evaluation.
        from sklearn.model_selection import train_test_split

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            stratify=y,
            random_state=random_state
        )

        # Step 6: L1 feature selection - fit on X_train only, transform-only on X_test
        selected_features = None
        feature_selection_report = None
        if skip_preprocessing:
            # Skip LASSO when skip_preprocessing=True
            selected_features = original_feature_names
            logger.info("L1 feature selection SKIPPED (skip_preprocessing=True)")
        elif use_lasso_feature_selection:
            X_train, X_test, selected_features, feature_selection_report = self._lasso_feature_selection(
                X_train, y_train,
                X_test=X_test,
                alpha=lasso_alpha,
                random_state=random_state,
                manual_alpha=lasso_manual_alpha,
                tie_breaking=lasso_tie_breaking,
                compute_correlations=lasso_compute_correlations,
                compute_stability=lasso_compute_stability,
                n_resamples=lasso_n_resamples,
                analysis_type=lasso_analysis_type,
                categorical_source_columns=(feature_pipeline.categorical_columns if feature_pipeline else None)
            )
            logger.info(f"After L1 selection: train={X_train.shape}, test={X_test.shape} ({len(selected_features)} features kept)")
        else:
            selected_features = original_feature_names
            logger.info("L1 feature selection skipped (use_lasso_feature_selection=False)")

        feature_names = X_train.columns.tolist()

        logger.info(f"Feature matrix: train={X_train.shape}, test={X_test.shape}")

        # Step 7: Create scaled versions for linear models (CONFIGURABLE)
        scaler = None
        X_train_scaled = None
        X_test_scaled = None
        
        if skip_preprocessing:
            # Skip scaling when skip_preprocessing=True
            logger.info("Scaling SKIPPED (skip_preprocessing=True)")
            X_train_scaled = X_train
            X_test_scaled = X_test
        elif create_separate_feature_sets:
            logger.info(f"Creating scaled feature set using {scaling_strategy} scaling...")
            
            # Select scaler based on strategy
            from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
            
            if scaling_strategy == 'standard':
                scaler = StandardScaler()
                logger.info("  Using StandardScaler (mean=0, std=1)")
            elif scaling_strategy == 'minmax':
                scaler = MinMaxScaler()
                logger.info("  Using MinMaxScaler (range [0, 1])")
            elif scaling_strategy == 'robust':
                scaler = RobustScaler()
                logger.info("  Using RobustScaler (robust to outliers)")
            else:
                raise ValueError(f"Unknown scaling_strategy: {scaling_strategy}")
            
            # Fit scaler on training data ONLY (prevent data leakage)
            X_train_scaled = pd.DataFrame(
                scaler.fit_transform(X_train),
                columns=feature_names,
                index=X_train.index
            )
            
            # Transform test data with fitted scaler
            X_test_scaled = pd.DataFrame(
                scaler.transform(X_test),
                columns=feature_names,
                index=X_test.index
            )
            
            logger.info(f"  Scaled features created: {X_train_scaled.shape}")
        
        # Step 8: Compile metadata
        metadata = {
            "generated_at": datetime.utcnow().isoformat(),
            "batch_id": batch_id,
            "total_samples": len(df),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "n_features": len(feature_names),
            "n_features_original": len(original_feature_names),
            "target_column": target_column,
            "class_distribution": y.value_counts().to_dict(),
            "train_class_distribution": y_train.value_counts().to_dict(),
            "test_class_distribution": y_test.value_counts().to_dict(),
            "feature_names": feature_names,
            "original_feature_names": original_feature_names,
            "selected_features": selected_features,
            "lasso_applied": use_lasso_feature_selection,
            "lasso_alpha": lasso_alpha if use_lasso_feature_selection else None,
            "features_removed_by_lasso": len(original_feature_names) - len(feature_names) if use_lasso_feature_selection else 0,
            "feature_selection_report": feature_selection_report,
            "random_state": random_state,
            "scaling_strategy": scaling_strategy if create_separate_feature_sets else None,
            "has_scaled_features": create_separate_feature_sets,
            "feature_pipeline_config": feature_pipeline.get_config(),  # Save pipeline config
            "label_encoder_classes": label_encoder.classes_.tolist() if label_encoder is not None else None,
            "class_mapping": class_mapping,  # e.g., {"Mild": 0, "Moderate": 1, "Severe": 2}
            # NEW: Research-aligned preprocessing metadata
            "preprocessing_applied": not skip_preprocessing,
            "imputation_applied": apply_imputation and not skip_preprocessing,
            "winsorization_applied": apply_winsorization and not skip_preprocessing,
            "composite_features_applied": apply_composite_features,
            "sledai_binary_used": use_sledai_binary,
            "preprocessing_metadata": preprocessing_metadata,  # Detailed preprocessing stats
            "preprocessing_config": {
                "imputation_numeric_strategy": imputation_numeric_strategy if apply_imputation else None,
                "imputation_categorical_strategy": imputation_categorical_strategy if apply_imputation else None,
                "winsorize_limits": winsorize_limits if apply_winsorization else None,
                "composite_low_percentile": composite_low_percentile if apply_composite_features else None,
                "composite_high_percentile": composite_high_percentile if apply_composite_features else None,
                "sledai_threshold": sledai_threshold if use_sledai_binary else None
            }
        }
        
        logger.info(f"Dataset generation complete: {metadata['train_samples']} train, {metadata['test_samples']} test")
        
        result = {
            # Raw features (for tree models: XGBoost, RF, CatBoost, etc.)
            "X_train": X_train,
            "X_test": X_test,
            
            # Target variables
            "y_train": y_train,
            "y_test": y_test,
            
            # Feature information
            "feature_names": feature_names,
            
            # Feature engineering pipeline (for inference)
            "feature_pipeline": feature_pipeline,
            "label_encoder": label_encoder,  # For decoding predictions back to original labels
            "metadata": metadata
        }
        
        # Add scaled features if requested (for linear models: LR, SVM, MLP, etc.)
        if create_separate_feature_sets:
            result.update({
                "X_train_scaled": X_train_scaled,
                "X_test_scaled": X_test_scaled,
                "scaler": scaler
            })
            logger.info("✅ Returning both raw and scaled feature sets")
        else:
            logger.info("✅ Returning raw features only")
        
        return result
    
    def _ensure_dict(self, data) -> dict:
        """Ensure data is a dict. Handles None, string JSON, and existing dicts."""
        if data is None:
            return {}
        if isinstance(data, str):
            try:
                parsed = json.loads(data)
                return parsed if isinstance(parsed, dict) else {}
            except:
                return {}
        if isinstance(data, dict):
            return data
        return {}
    
    def _extract_base_features(self, batch_id: str) -> pd.DataFrame:
        """
        Extract base features from FlexibleDatasetWide or ImportPreviewStaging for a specific batch
        NO HARDCODED SCHEMA - dynamically extracts all fields from JSONB
        Supports both saved data and staging data
        """
        logger.info(f"Extracting features for batch: {batch_id}...")
        
        # Query records from flexible dataset filtered by import_batch_id
        import uuid as uuid_lib
        
        # Validate and parse batch_id as UUID
        try:
            batch_uuid = uuid_lib.UUID(batch_id)
        except (ValueError, AttributeError) as e:
            # If batch_id is not a valid UUID, provide helpful error message
            logger.error(f"Invalid batch_id format: '{batch_id}'. Must be a valid UUID.")
            logger.info("Attempting to find available batch IDs in database...")
            
            # Show available batch IDs to help user
            available_batches = self.db.query(FlexibleDatasetWide.import_batch_id).distinct().limit(10).all()
            if available_batches:
                available_batch_ids = [str(b[0]) for b in available_batches]
                logger.info(f"Available batch IDs (first 10): {available_batch_ids}")
                raise ValueError(
                    f"Invalid batch_id '{batch_id}'. Must be a valid UUID format. "
                    f"Available batch IDs in database: {', '.join(available_batch_ids[:5])}"
                )
            else:
                raise ValueError(
                    f"Invalid batch_id '{batch_id}'. Must be a valid UUID format. "
                    f"No data found in FlexibleDatasetWide table. Please upload data first using the Data Import API."
                )
        
        # First try saved data (FlexibleDatasetWide)
        records = self.db.query(FlexibleDatasetWide).filter(FlexibleDatasetWide.import_batch_id == batch_uuid).all()
        use_staging = False
        
        # If no saved data, check staging (ImportPreviewStaging)
        if not records:
            logger.info("No saved data found, checking staging...")
            records = self.db.query(ImportPreviewStaging).filter(
                ImportPreviewStaging.session_id == batch_uuid,
                ImportPreviewStaging.is_deleted == False
            ).all()
            use_staging = True
            if records:
                logger.info(f"Using staging data: {len(records)} records")
        
        if not records:
            raise ValueError("No data found in database. Please upload data first.")
        
        logger.info(f"Found {len(records)} records in database (staging={use_staging})")
        
        # Extract JSONB data into flat structure
        rows = []
        for record in records:
            # Flatten nested JSONB structure
            if use_staging:
                flat_row = {
                    'record_id': record.staging_id,
                    'dataset_type': record.dataset_type
                }
                raw_data = record.row_data
            else:
                flat_row = {
                    'record_id': record.record_id,
                    'dataset_type': record.dataset_type
                }
                raw_data = record.data
            
            # Ensure data is a dict (handle None, string JSON)
            data_dict = self._ensure_dict(raw_data)
            
            # Recursively flatten JSONB data
            if data_dict:
                flat_row.update(self._flatten_jsonb(data_dict))
            
            rows.append(flat_row)
        
        df = pd.DataFrame(rows)
        logger.info(f"Extracted dataframe shape: {df.shape}")
        
        # Before dropping labeling metadata, record which raw column(s) each label was
        # DERIVED FROM (e.g. a 'labels_disease_classification' built by thresholding
        # 'sledai'). That raw column must not also be used as a feature, or the model
        # trivially "predicts" the label by reading it straight back off this proxy.
        # The metadata columns themselves (and their *_source_column/auto_label_source
        # values) are plain strings naming a JSONB leaf key, never the real feature data.
        source_cols = [
            col for col in df.columns
            if col.endswith('_labeling_metadata_source_column') or
            col.endswith('_labeling_metadata_auto_label_source')
        ]
        for col in source_cols:
            for raw_value in df[col].dropna().unique():
                raw_value = str(raw_value).strip()
                if raw_value:
                    self._label_source_leaves.add(raw_value.split('.')[-1].lower())
        if self._label_source_leaves:
            logger.info(f"Label-source leaf names to exclude from features: {sorted(self._label_source_leaves)}")

        # Drop internal metadata columns (start with '_') — these are never features.
        # Keeps labels_disease_severity, labels_disease_classification, labels_custom etc.
        metadata_cols = [col for col in df.columns if col.startswith('_')]
        if metadata_cols:
            logger.info(f"Dropping {len(metadata_cols)} internal metadata columns (e.g. {metadata_cols[:3]})")
            df = df.drop(columns=metadata_cols, errors='ignore')
        
        # DEBUG: Log ALL columns to diagnose label issues
        all_columns = df.columns.tolist()
        logger.info(f"Total columns after metadata drop: {len(all_columns)}")
        
        # Look for label-related columns specifically
        label_columns = [col for col in all_columns if 'label' in col.lower()]
        logger.info(f"Label-related columns: {label_columns}")
        
        return df
    
    def _flatten_jsonb(self, data: dict, parent_key: str = '', sep: str = '_') -> dict:
        """
        Flatten nested JSONB structure
        Example: {'demographics': {'age': 34}} -> {'demographics_age': 34}
        """
        items = []
        for k, v in data.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            
            if isinstance(v, dict):
                items.extend(self._flatten_jsonb(v, new_key, sep=sep).items())
            elif isinstance(v, list):
                # Convert lists to string representation
                items.append((new_key, str(v)))
            else:
                items.append((new_key, v))
        
        return dict(items)
    
    def _engineer_features_with_pipeline(
        self, 
        df: pd.DataFrame, 
        target_column: str,
        apply_composite_features: bool = True,
        composite_low_percentile: float = 10.0,
        composite_high_percentile: float = 70.0,
        batch_id: Optional[str] = None
    ) -> Tuple[pd.DataFrame, FeatureEngineeringPipeline]:
        """
        Engineer features using FeatureEngineeringPipeline
        This pipeline can be saved and reused during inference
        
        Args:
            df: Base features DataFrame
            target_column: Target column to preserve from encoding
            apply_composite_features: If True, create composite pathological features
            composite_low_percentile: Percentile for "low" blood counts
            composite_high_percentile: Percentile for "high" liver enzymes
        
        Returns:
            Tuple of (transformed DataFrame, fitted pipeline)
        """
        logger.info(f"Engineering features with FeatureEngineeringPipeline from {len(df.columns)} base columns...")
        
        # Create pipeline with target column protection
        pipeline = FeatureEngineeringPipeline(target_column=target_column)
        
        # === ADD RATIO FEATURES ===
        # CRP/ESR ratio (inflammation marker)
        crp_cols = [col for col in df.columns if 'crp' in col.lower()]
        esr_cols = [col for col in df.columns if 'esr' in col.lower()]
        if crp_cols and esr_cols:
            pipeline.add_ratio_feature('CRP_ESR_ratio', crp_cols[0], esr_cols[0])
        
        # Complement ratio (C3/C4)
        c3_cols = [col for col in df.columns if 'c3' in col.lower() and 'c4' not in col.lower()]
        c4_cols = [col for col in df.columns if 'c4' in col.lower()]
        if c3_cols and c4_cols:
            pipeline.add_ratio_feature('complement_ratio', c3_cols[0], c4_cols[0])
        
        # === ADD TEMPORAL FEATURES ===
        # Disease duration (if diagnosis date exists)
        diagnosis_cols = [col for col in df.columns if 'diagnosis_date' in col.lower() or 'date_of_diagnosis' in col.lower()]
        if diagnosis_cols:
            pipeline.add_temporal_feature('disease_duration_days', diagnosis_cols[0], unit='days')
        
        # Days since last flare
        flare_cols = [col for col in df.columns if 'flare' in col.lower() and 'date' in col.lower()]
        if flare_cols:
            pipeline.add_temporal_feature('days_since_last_flare', flare_cols[0], unit='days')
        
        # === ADD COMPOSITE PATHOLOGICAL FEATURES (Research Study Alignment) ===
        if apply_composite_features:
            logger.info(f"Adding composite pathological features (low={composite_low_percentile}%, high={composite_high_percentile}%)")
            
            # Auto-detect blood count columns
            wbc_cols = [col for col in df.columns if 'wbc' in col.lower() and 'white' not in col.lower()]
            hgb_cols = [col for col in df.columns if 'hgb' in col.lower() or 'hemoglobin' in col.lower()]
            plt_cols = [col for col in df.columns if 'plt' in col.lower() or 'platelet' in col.lower()]
            alt_cols = [col for col in df.columns if col.lower().endswith('alt') or ('alt' in col.lower() and 'liver' in col.lower())]
            ast_cols = [col for col in df.columns if col.lower().endswith('ast') or ('ast' in col.lower() and 'liver' in col.lower())]
            
            # Pancytopenia: ALL blood counts low (10th percentile)
            if wbc_cols and hgb_cols and plt_cols:
                pipeline.add_composite_pathological_feature(
                    'pancytopenia',
                    source_columns=[wbc_cols[0], hgb_cols[0], plt_cols[0]],
                    percentile=composite_low_percentile,
                    logic='all',
                    above_threshold=False
                )
            
            # Cytopenia: ANY blood count low (10th percentile)
            if wbc_cols and hgb_cols and plt_cols:
                pipeline.add_composite_pathological_feature(
                    'cytopenia',
                    source_columns=[wbc_cols[0], hgb_cols[0], plt_cols[0]],
                    percentile=composite_low_percentile,
                    logic='any',
                    above_threshold=False
                )
            
            # Liver Damage: ANY liver enzyme high (70th percentile)
            if alt_cols and ast_cols:
                pipeline.add_composite_pathological_feature(
                    'liver_damage',
                    source_columns=[alt_cols[0], ast_cols[0]],
                    percentile=composite_high_percentile,
                    logic='any',
                    above_threshold=True
                )
            
            # High Inflammation: CRP/ESR ratio above 75th percentile
            if crp_cols and esr_cols:
                pipeline.add_percentile_cutoff_feature(
                    'high_inflammation',
                    source_column='CRP_ESR_ratio',  # Will be created by pipeline
                    percentile=75.0,
                    above_is_positive=True
                )
            
            # Low Complement: C3/C4 ratio below 25th percentile
            if c3_cols and c4_cols:
                pipeline.add_percentile_cutoff_feature(
                    'low_complement',
                    source_column='complement_ratio',  # Will be created by pipeline
                    percentile=25.0,
                    above_is_positive=False
                )
        
        # === LOAD USER-CONFIGURED FE SPECS FROM MINIO ===
        # If the user ran the Feature Engineering workflow before training,
        # their custom specs (NLR, PLR, inflammation_score, etc.) were saved
        # to MinIO. Re-apply them here so training uses the same features.
        if batch_id:
            try:
                import json as _json
                import os as _os
                from app.services.minio_service import MinIOService as _MinIO
                _minio = _MinIO(
                    endpoint=_os.getenv("MINIO_ENDPOINT", "minio:9000"),
                    access_key=_cfg_settings.MINIO_ACCESS_KEY,
                    secret_key=_cfg_settings.MINIO_SECRET_KEY,
                    secure=_os.getenv("MINIO_SECURE", "false").lower() == "true"
                )
                _obj = f"feature-engineering/{batch_id}/user_specs.json"
                _resp = _minio.client.get_object("ml-datasets", _obj)
                _user_cfg = _json.loads(_resp.read())
                _resp.close()
                _resp.release_conn()

                # Names already added by auto-detection
                _existing_names = {s['name'] for s in pipeline.feature_specs}
                _added = 0
                for spec in _user_cfg.get('feature_specs', []):
                    if spec.get('name') in _existing_names:
                        continue  # skip duplicates
                    stype = spec.get('type')
                    if stype == 'ratio' and spec.get('numerator') in df.columns and spec.get('denominator') in df.columns:
                        pipeline.add_ratio_feature(spec['name'], spec['numerator'], spec['denominator'], spec.get('epsilon', 1e-6))
                        _added += 1
                    elif stype == 'temporal' and spec.get('date_column') in df.columns:
                        pipeline.add_temporal_feature(spec['name'], spec['date_column'], spec.get('reference_date'), spec.get('unit', 'days'))
                        _added += 1
                    elif stype == 'derived':
                        src = [c for c in spec.get('source_columns', []) if c in df.columns]
                        if src:
                            pipeline.feature_specs.append({**spec, 'source_columns': src})
                            _added += 1

                if _added:
                    logger.info(f"Re-applied {_added} user-configured FE spec(s) from MinIO for batch {batch_id}")
            except Exception as _ue:
                # Non-fatal: no user specs saved, or first-time training before FE was run
                logger.debug(f"No user FE specs found in MinIO for batch {batch_id}: {_ue}")

        # Fit and transform
        df_transformed = pipeline.fit_transform(df)
        
        # Add age_at_diagnosis if possible (after disease_duration_days exists)
        age_cols = [col for col in df.columns if 'age' in col.lower()]
        if age_cols and 'disease_duration_days' in df_transformed.columns:
            try:
                df_transformed['age_at_diagnosis'] = df_transformed[age_cols[0]] - (df_transformed['disease_duration_days'] / 365.25)
                logger.info(f"  ✓ Created age_at_diagnosis")
            except Exception as e:
                logger.warning(f"  ✗ Could not create age_at_diagnosis: {e}")
        
        logger.info(f"Feature engineering complete: {df_transformed.shape}")
        
        return df_transformed, pipeline
    
    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer additional features dynamically based on available columns
        NO HARDCODED ASSUMPTIONS - but adds clinical logic when relevant columns exist
        
        Feature types added:
        1. Longitudinal: disease duration, visit frequency
        2. Ratio: CRP/ESR, complement ratios, ANA changes
        3. Temporal: days since last events, visit intervals
        """
        logger.info(f"Engineering features from {len(df.columns)} base columns...")
        
        # Step 1: Add advanced clinical features (if relevant columns exist)
        df = self._engineer_advanced_features(df)
        
        # Step 2: Identify numeric and categorical columns automatically
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Remove identifiers from feature engineering
        id_cols = [col for col in df.columns if 'id' in col.lower() or 'record' in col.lower()]
        categorical_cols = [col for col in categorical_cols if col not in id_cols]
        
        logger.info(f"Found {len(numeric_cols)} numeric columns, {len(categorical_cols)} categorical columns")
        
        # Step 3: Encode categorical features (if any exist)
        if categorical_cols:
            # Keep first N-1 categories to avoid multicollinearity
            df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
            logger.info(f"One-hot encoded {len(categorical_cols)} categorical columns")
        
        logger.info(f"Final feature matrix shape: {df.shape}")
        
        return df
    
    def _engineer_advanced_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create derived clinical features when relevant columns are available
        All features are OPTIONAL - only created if source columns exist
        
        Feature categories:
        - Longitudinal: disease_duration_days, visit_frequency
        - Ratio: CRP_ESR_ratio, complement_ratio, ANA_titer_change
        - Temporal: days_since_last_flare, visit_interval_mean
        """
        logger.info("Engineering advanced clinical features...")
        features_added = 0
        
        # === LONGITUDINAL FEATURES ===
        # Disease duration (if diagnosis date exists)
        diagnosis_cols = [col for col in df.columns if 'diagnosis_date' in col.lower() or 'date_of_diagnosis' in col.lower()]
        if diagnosis_cols:
            for col in diagnosis_cols:
                try:
                    df[col] = pd.to_datetime(df[col], errors='coerce')
                    df['disease_duration_days'] = (pd.Timestamp.now() - df[col]).dt.days
                    features_added += 1
                    logger.info(f"  ✓ Created disease_duration_days from {col}")
                    break  # Use first valid diagnosis date
                except Exception as e:
                    logger.warning(f"  ✗ Could not create disease_duration_days: {e}")
        
        # === RATIO FEATURES ===
        # CRP/ESR ratio (inflammation marker)
        crp_cols = [col for col in df.columns if 'crp' in col.lower()]
        esr_cols = [col for col in df.columns if 'esr' in col.lower()]
        if crp_cols and esr_cols:
            try:
                df['CRP_ESR_ratio'] = df[crp_cols[0]] / (df[esr_cols[0]] + 1e-6)
                features_added += 1
                logger.info(f"  ✓ Created CRP_ESR_ratio from {crp_cols[0]}/{esr_cols[0]}")
            except Exception as e:
                logger.warning(f"  ✗ Could not create CRP_ESR_ratio: {e}")
        
        # Complement ratio (C3/C4)
        c3_cols = [col for col in df.columns if 'c3' in col.lower() and 'c4' not in col.lower()]
        c4_cols = [col for col in df.columns if 'c4' in col.lower()]
        if c3_cols and c4_cols:
            try:
                df['complement_ratio'] = df[c3_cols[0]] / (df[c4_cols[0]] + 1e-6)
                features_added += 1
                logger.info(f"  ✓ Created complement_ratio from {c3_cols[0]}/{c4_cols[0]}")
            except Exception as e:
                logger.warning(f"  ✗ Could not create complement_ratio: {e}")
        
        # === TEMPORAL FEATURES ===
        # Days since last flare
        flare_cols = [col for col in df.columns if 'flare' in col.lower() and 'date' in col.lower()]
        if flare_cols:
            for col in flare_cols:
                try:
                    df[col] = pd.to_datetime(df[col], errors='coerce')
                    df['days_since_last_flare'] = (pd.Timestamp.now() - df[col]).dt.days
                    features_added += 1
                    logger.info(f"  ✓ Created days_since_last_flare from {col}")
                    break
                except Exception as e:
                    logger.warning(f"  ✗ Could not create days_since_last_flare: {e}")
        
        # Visit interval (time between medical visits)
        visit_cols = [col for col in df.columns if 'visit' in col.lower() and 'date' in col.lower()]
        if len(visit_cols) >= 2:
            try:
                for col in visit_cols[:2]:
                    df[col] = pd.to_datetime(df[col], errors='coerce')
                df['visit_interval_days'] = (df[visit_cols[0]] - df[visit_cols[1]]).dt.days.abs()
                features_added += 1
                logger.info(f"  ✓ Created visit_interval_days from {visit_cols[0]}, {visit_cols[1]}")
            except Exception as e:
                logger.warning(f"  ✗ Could not create visit_interval_days: {e}")
        
        # Age at diagnosis (if both age and diagnosis date exist)
        age_cols = [col for col in df.columns if 'age' in col.lower()]
        if age_cols and diagnosis_cols:
            try:
                # Age at diagnosis = Current age - disease duration / 365
                if 'disease_duration_days' in df.columns:
                    df['age_at_diagnosis'] = df[age_cols[0]] - (df['disease_duration_days'] / 365.25)
                    features_added += 1
                    logger.info(f"  ✓ Created age_at_diagnosis")
            except Exception as e:
                logger.warning(f"  ✗ Could not create age_at_diagnosis: {e}")
        
        logger.info(f"Advanced feature engineering complete: {features_added} features added")
        
        return df
    
    def _filter_patients(self, df: pd.DataFrame, min_events: int) -> pd.DataFrame:
        """
        Filter records with insufficient data
        Removes rows with too many missing values
        """
        logger.info(f"Filtering records with min_events threshold: {min_events}")
        
        # Calculate % of missing values per row
        missing_pct = df.isnull().sum(axis=1) / len(df.columns)
        
        # Keep rows with < 50% missing values
        df_filtered = df[missing_pct < 0.5].copy()
        
        logger.info(f"Kept {len(df_filtered)}/{len(df)} records after filtering")
        
        return df_filtered
    
    # Below this, a coefficient is treated as "not selected" - a numerical-
    # stability convention (L1 rarely drives a kept coefficient to exactly
    # zero), not a significance threshold.
    _L1_SELECTION_TOLERANCE = 1e-5

    def _lasso_feature_selection(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: Optional[pd.DataFrame] = None,
        alpha: float = 0.01,
        random_state: int = 42,
        manual_alpha: Optional[float] = None,
        tie_breaking: str = 'min_cv_loss',
        compute_correlations: bool = False,
        correlation_threshold: float = 0.80,
        compute_stability: bool = False,
        n_resamples: int = 20,
        analysis_type: str = 'auto',
        categorical_source_columns: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], List[str], Dict]:
        """
        Apply L1-regularized feature selection to remove redundant/noisy features.

        Fits everything - the imputer, the scaler, and the L1 model itself -
        on X_train only. X_test (if given) is only ever transformed with the
        already-fitted imputer/scaler and sliced to the chosen columns, never
        used to fit anything; fitting on data that includes the test set
        would leak test-set information into which features get selected and
        how they're scaled.

        Classification targets (the common case here - disease labels) use
        L1-regularized logistic regression, not Lasso regression on a
        label-encoded target: class codes (0/1/2/...) are nominal IDs, not a
        continuous quantity, so regressing against them treats one class as
        literally "more" than another in a way that has no real meaning.
        Lasso regression is used only when the target is genuinely continuous.

        Args:
            X_train: Training feature matrix (selection is fit on this only)
            y_train: Training target (already label-encoded upstream if it was categorical)
            X_test: Optional held-out feature matrix, transformed (never fit) to match
            alpha: Regularization strength used for the continuous/Lasso path
                   (ignored for the classification path, which cross-validates its own grid)
            random_state: Random seed
            manual_alpha: If given, skip the CV search entirely and fit once at this
                strength (interpreted as alpha for the continuous path, or as C=1/alpha
                for the classification path) - this is the "advanced user" escape hatch
                from the default cross-validated alpha.
            tie_breaking: 'min_cv_loss' (default - pick the candidate with the best mean
                CV score, same as sklearn's own LogisticRegressionCV/LassoCV refit) or
                'one_standard_error' (pick the most-regularized candidate whose mean CV
                score is still within one standard error of the best - a more parsimonious,
                less overfitting-prone choice). Ignored when manual_alpha is set.
            compute_correlations: If True, also return Pearson/Spearman correlation pairs
                among training features with |r| >= correlation_threshold.
            correlation_threshold: Threshold for flagging a correlated pair.
            compute_stability: If True, also return per-feature selection frequency across
                n_resamples bootstrap resamples of the training data.
            n_resamples: Number of resamples for the stability check (10-100 typical).
            analysis_type: 'auto' (default - infer classification vs. regression from the
                target, same heuristic as before), or an explicit 'classification' /
                'regression' override for a target the heuristic would otherwise misread
                (e.g. a continuous score measured only in a few whole-number units).
            categorical_source_columns: Original column names that were one-hot encoded
                upstream (e.g. ['ethnicity', 'sex']), if known. When given, the report's
                coefficients/stability are additionally grouped back to these original
                variables (a variable counts as selected if any of its encoded columns
                is) alongside the existing per-encoded-column detail.

        Returns:
            (X_train filtered to selected features, X_test filtered to the same
            features or None, list of selected feature names, a report dict with
            warnings/coefficients/correlation_pairs/stability/reproducibility info)
        """
        logger.info(f"Applying L1 feature selection (alpha={alpha})...")

        import warnings as _warnings
        from sklearn.preprocessing import StandardScaler
        from sklearn.impute import SimpleImputer
        from sklearn.exceptions import ConvergenceWarning

        report_warnings: List[str] = []

        if analysis_type not in ('auto', 'classification', 'regression'):
            report_warnings.append(
                f"Unrecognized analysis_type '{analysis_type}' - falling back to 'auto'."
            )
            analysis_type = 'auto'

        # Numeric columns, plus already one-hot-encoded categorical columns -
        # those come back from FeatureEngineeringPipeline as boolean dummy
        # columns (e.g. 'ethnicity_Chinese'), which `np.number` alone does not
        # match. Without 'bool' here, every categorical predictor is silently
        # dropped from feature selection despite already being numeric-ready.
        numeric_cols = X_train.select_dtypes(include=[np.number, 'bool']).columns.tolist()
        X_train_numeric = X_train[numeric_cols].copy()
        bool_cols = X_train_numeric.select_dtypes(include='bool').columns
        if len(bool_cols) > 0:
            X_train_numeric[bool_cols] = X_train_numeric[bool_cols].astype(float)

        # Drop columns that are entirely NaN in training data (can't be imputed)
        all_nan_cols = X_train_numeric.columns[X_train_numeric.isna().all()].tolist()
        if all_nan_cols:
            msg = f"Dropping {len(all_nan_cols)} all-NaN columns: {all_nan_cols[:5]}..."
            logger.warning(f"  {msg}")
            report_warnings.append(msg)
            X_train_numeric = X_train_numeric.drop(columns=all_nan_cols)
            numeric_cols = X_train_numeric.columns.tolist()

        # Constant columns contribute nothing to L1 selection (zero variance -> zero
        # coefficient) and are worth flagging rather than silently ignoring.
        constant_cols = [c for c in numeric_cols if X_train_numeric[c].nunique(dropna=True) <= 1]
        if constant_cols:
            msg = f"{len(constant_cols)} constant column(s) carry no signal and will never be selected: {constant_cols[:5]}..."
            logger.warning(f"  {msg}")
            report_warnings.append(msg)

        # Impute + scale - fit on X_train only
        imputer = SimpleImputer(strategy='mean')
        X_train_imputed = pd.DataFrame(
            imputer.fit_transform(X_train_numeric),
            columns=numeric_cols,
            index=X_train_numeric.index
        )
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_imputed)

        logger.info(f"  Imputed/scaled {len(numeric_cols)} numeric features (fit on training set only)")

        # Target was already label-encoded upstream if it was categorical. By
        # default ('auto'), a small number of distinct whole-number values
        # means classification; anything else is treated as a genuinely
        # continuous target. A caller can override this heuristic explicitly
        # via analysis_type for an edge case it gets wrong (e.g. a continuous
        # clinical score measured only in a few whole-number units).
        y_clean = y_train.dropna()
        n_unique = y_clean.nunique()
        if analysis_type == 'classification':
            is_classification = True
            if n_unique > 20:
                report_warnings.append(
                    f"analysis_type='classification' was forced, but the target has {n_unique} "
                    f"distinct values - double-check this isn't actually a continuous measurement."
                )
        elif analysis_type == 'regression':
            is_classification = False
        else:
            is_classification = n_unique <= 20 and np.allclose(y_clean % 1, 0)

        if is_classification and n_unique < 2:
            msg = "Target has fewer than 2 classes in the training split - L1 selection is impossible; keeping all numeric features."
            logger.warning(f"  ⚠️ {msg}")
            report_warnings.append(msg)
            selected_features = numeric_cols
            coefficients = {f: 0.0 for f in selected_features}
            report = self._build_l1_report(
                report_warnings, coefficients, mode='skipped', tie_breaking=tie_breaking,
                alpha_used=None, c_used=None, is_classification=is_classification,
                random_state=random_state, correlation_pairs=None, stability=None,
                coefficients_by_variable=self._group_categorical_results(
                    coefficients, categorical_source_columns, selected_columns=set(selected_features)
                ),
                stability_by_variable=None, analysis_type=analysis_type
            )
            return self._slice_l1_output(X_train_imputed, X_test, numeric_cols, imputer, selected_features) + (report,)

        # Fast, unchanged path: default CV behaviour (same code that was verified
        # against production data) when no advanced option is requested. Advanced
        # options (manual alpha, one-SE tie-breaking) route through a manual CV
        # loop below instead, so the default training-time behaviour never changes.
        use_default_cv_path = manual_alpha is None and tie_breaking == 'min_cv_loss'

        candidates = 1.0 / np.logspace(-5, -1, 30) if is_classification else np.logspace(-5, -1, 30)
        chosen_param = None
        n_candidates_evaluated = None
        caught_convergence_warnings: List[str] = []

        if is_classification:
            from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
            from sklearn.model_selection import StratifiedKFold

            smallest_class = int(y_train.value_counts().min())
            if smallest_class < 2:
                msg = f"Smallest class has only {smallest_class} sample(s) in the training split - cross-validated folds can't be stratified reliably; using 2 folds."
                logger.warning(f"  ⚠️ {msg}")
                report_warnings.append(msg)
            n_splits = max(2, min(5, smallest_class))
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

            if manual_alpha is not None:
                chosen_param = 1.0 / manual_alpha
                logger.info(f"  Target is categorical ({n_unique} classes) - using manual C={chosen_param:.6f} (alpha={manual_alpha})")
                with _warnings.catch_warnings(record=True) as caught:
                    _warnings.simplefilter("always", ConvergenceWarning)
                    model = LogisticRegression(penalty='l1', solver='saga', C=chosen_param, max_iter=5000, random_state=random_state)
                    model.fit(X_train_scaled, y_train)
                    caught_convergence_warnings = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
                coefs = model.coef_
                best_strength_log = f"Manual C: {chosen_param:.6f}"
            elif use_default_cv_path:
                logger.info(f"  Target is categorical ({n_unique} classes) - using L1 logistic regression with {n_splits}-fold stratified CV")
                with _warnings.catch_warnings(record=True) as caught:
                    _warnings.simplefilter("always", ConvergenceWarning)
                    model = LogisticRegressionCV(
                        Cs=candidates, cv=cv, penalty='l1', solver='saga', max_iter=5000, random_state=random_state
                    )
                    model.fit(X_train_scaled, y_train)
                    caught_convergence_warnings = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
                coefs = model.coef_
                chosen_param = float(np.ravel(model.C_)[0])
                best_strength_log = f"Best C: {model.C_}"
            else:
                logger.info(
                    f"  Target is categorical ({n_unique} classes) - manual CV search "
                    f"with {n_splits}-fold stratified CV, tie-breaking={tie_breaking}"
                )
                chosen_param, score_table = self._manual_cv_search(
                    X_train_scaled, y_train, candidates, is_classification=True, cv=cv, tie_breaking=tie_breaking
                )
                n_candidates_evaluated = len(score_table)
                with _warnings.catch_warnings(record=True) as caught:
                    _warnings.simplefilter("always", ConvergenceWarning)
                    model = LogisticRegression(penalty='l1', solver='saga', C=chosen_param, max_iter=5000, random_state=random_state)
                    model.fit(X_train_scaled, y_train)
                    caught_convergence_warnings = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
                coefs = model.coef_
                best_strength_log = f"Chosen C ({tie_breaking}): {chosen_param:.6f}"

            # Multiclass fits one coefficient row per class - a feature counts
            # as selected if ANY class's coefficient uses it.
            feature_importances = np.max(np.abs(coefs), axis=0) if coefs.ndim > 1 else np.abs(coefs[0])
            signed_coefs = coefs[0] if coefs.ndim == 1 or coefs.shape[0] == 1 else np.max(coefs, axis=0)
            alpha_used, c_used = (1.0 / chosen_param if chosen_param else None), chosen_param
        else:
            from sklearn.linear_model import Lasso, LassoCV
            logger.info("  Target is continuous - using Lasso regression")

            if manual_alpha is not None:
                chosen_param = manual_alpha
                logger.info(f"  Using manual alpha={chosen_param}")
                with _warnings.catch_warnings(record=True) as caught:
                    _warnings.simplefilter("always", ConvergenceWarning)
                    model = Lasso(alpha=chosen_param, random_state=random_state, max_iter=5000)
                    model.fit(X_train_scaled, y_train)
                    caught_convergence_warnings = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
                best_strength_log = f"Manual alpha: {chosen_param}"
            elif use_default_cv_path:
                # Search a wide log-spaced grid rather than 3 points around the fixed
                # `alpha` default - for small clinical cohorts (~100 samples) the right
                # strength is usually far below 0.01, and a narrow grid centered on too
                # high a guess silently over-prunes to 1-2 features.
                with _warnings.catch_warnings(record=True) as caught:
                    _warnings.simplefilter("always", ConvergenceWarning)
                    model = LassoCV(alphas=candidates, cv=5, random_state=random_state, max_iter=5000)
                    model.fit(X_train_scaled, y_train)
                    caught_convergence_warnings = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
                chosen_param = float(model.alpha_)
                best_strength_log = f"Best alpha: {model.alpha_:.6f}"
            else:
                from sklearn.model_selection import KFold
                cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
                logger.info(f"  Manual CV search over alpha grid, tie-breaking={tie_breaking}")
                chosen_param, score_table = self._manual_cv_search(
                    X_train_scaled, y_train, candidates, is_classification=False, cv=cv, tie_breaking=tie_breaking
                )
                n_candidates_evaluated = len(score_table)
                with _warnings.catch_warnings(record=True) as caught:
                    _warnings.simplefilter("always", ConvergenceWarning)
                    model = Lasso(alpha=chosen_param, random_state=random_state, max_iter=5000)
                    model.fit(X_train_scaled, y_train)
                    caught_convergence_warnings = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
                best_strength_log = f"Chosen alpha ({tie_breaking}): {chosen_param:.6f}"

            feature_importances = np.abs(model.coef_)
            signed_coefs = model.coef_
            alpha_used, c_used = chosen_param, None

        if caught_convergence_warnings:
            msg = f"Solver did not fully converge ({len(caught_convergence_warnings)} warning(s)) - results may be unstable. Consider a higher manual alpha or more iterations."
            logger.warning(f"  ⚠️ {msg}")
            report_warnings.append(msg)

        selected_mask = feature_importances > self._L1_SELECTION_TOLERANCE
        selected_features = X_train_imputed.columns[selected_mask].tolist()
        coefficients = {col: float(signed_coefs[i]) for i, col in enumerate(X_train_imputed.columns)}

        if len(selected_features) == 0:
            msg = f"L1 selection kept 0 features (strength too high). Keeping all numeric features."
            logger.warning(f"  ⚠️ {msg}")
            report_warnings.append(msg)
            selected_features = X_train_imputed.columns.tolist()
        else:
            n_removed = len(X_train_imputed.columns) - len(selected_features)
            logger.info(f"  Selected {len(selected_features)}/{len(X_train_imputed.columns)} features (removed {n_removed})")
            logger.info(f"  {best_strength_log}")

            top_idx = np.argsort(feature_importances[selected_mask])[-10:][::-1]
            top_features = [selected_features[i] for i in top_idx]
            logger.info("  Top features by L1 importance:")
            for i, feat in enumerate(top_features, 1):
                imp = feature_importances[selected_mask][top_idx[i - 1]]
                logger.info(f"    {i}. {feat}: {imp:.4f}")

        correlation_pairs = None
        if compute_correlations:
            correlation_pairs = self._compute_correlation_pairs(X_train_imputed, correlation_threshold)

        stability = None
        if compute_stability:
            stability = self._run_selection_stability(
                X_train_imputed, y_train, is_classification, chosen_param, n_resamples, random_state
            )

        # Group one-hot-encoded dummy columns back to their original
        # categorical variable for interpretable reporting (e.g. is
        # "ethnicity" selected, not just "ethnicity_Chinese"), alongside the
        # existing per-encoded-column detail above.
        coefficients_by_variable = self._group_categorical_results(
            coefficients, categorical_source_columns, selected_columns=set(selected_features)
        )
        stability_by_variable = (
            self._group_categorical_results(stability, categorical_source_columns)
            if stability else None
        )

        report = self._build_l1_report(
            report_warnings, coefficients, mode=('manual' if manual_alpha is not None else 'cv'),
            tie_breaking=tie_breaking, alpha_used=alpha_used, c_used=c_used,
            is_classification=is_classification, random_state=random_state,
            correlation_pairs=correlation_pairs, stability=stability,
            n_candidates_evaluated=n_candidates_evaluated,
            coefficients_by_variable=coefficients_by_variable,
            stability_by_variable=stability_by_variable,
            analysis_type=analysis_type
        )

        return self._slice_l1_output(X_train_imputed, X_test, numeric_cols, imputer, selected_features) + (report,)

    def _slice_l1_output(self, X_train_imputed, X_test, numeric_cols, imputer, selected_features):
        X_train_out = X_train_imputed[selected_features].copy()

        X_test_out = None
        if X_test is not None:
            X_test_numeric = X_test[numeric_cols].copy()
            X_test_imputed = pd.DataFrame(
                imputer.transform(X_test_numeric),
                columns=numeric_cols,
                index=X_test_numeric.index
            )
            X_test_out = X_test_imputed[selected_features].copy()

        return (X_train_out, X_test_out, selected_features)

    def _build_l1_report(
        self, warnings_list, coefficients, mode, tie_breaking, alpha_used, c_used,
        is_classification, random_state, correlation_pairs, stability, n_candidates_evaluated=None,
        coefficients_by_variable=None, stability_by_variable=None, analysis_type='auto'
    ) -> Dict:
        import sklearn
        return {
            'warnings': warnings_list,
            'coefficients': coefficients,
            'coefficients_by_variable': coefficients_by_variable,
            'mode': mode,
            'tie_breaking': tie_breaking,
            'alpha_used': alpha_used,
            'C_used': c_used,
            'is_classification': is_classification,
            'analysis_type': analysis_type,
            'correlation_pairs': correlation_pairs,
            'stability': stability,
            'stability_by_variable': stability_by_variable,
            'reproducibility': {
                'random_state': random_state,
                'selection_tolerance': self._L1_SELECTION_TOLERANCE,
                'sklearn_version': sklearn.__version__,
                'numpy_version': np.__version__,
                'pandas_version': pd.__version__,
                'n_candidates_evaluated': n_candidates_evaluated,
                'generated_at': datetime.utcnow().isoformat()
            }
        }

    def _group_categorical_results(
        self,
        per_column_values: Dict[str, float],
        categorical_source_columns: Optional[List[str]],
        selected_columns: Optional[set] = None,
    ) -> Optional[Dict[str, Dict]]:
        """
        Groups one-hot-encoded dummy columns (e.g. 'ethnicity_Chinese',
        'ethnicity_Malay') back to their original categorical variable
        ('ethnicity') for interpretable reporting - ordinary LASSO has no
        way to select or drop all of a variable's levels together, so without
        this grouping "is ethnicity selected?" has no single answer.

        Any column not matching a '{original}_<value>' prefix from
        categorical_source_columns passes through unchanged under its own
        name, so the grouped view still covers every feature. Returns None
        when no categorical source columns were supplied - nothing to group.
        """
        if not categorical_source_columns:
            return None

        groups: Dict[str, Dict] = {}
        grouped_dummy_cols: set = set()

        for orig_col in categorical_source_columns:
            prefix = f"{orig_col}_"
            matches = [c for c in per_column_values if c.startswith(prefix)]
            if not matches:
                continue
            values = [per_column_values[c] for c in matches]
            entry = {
                'encoded_columns': matches,
                'max_abs_value': float(max(abs(v) for v in values)),
            }
            if selected_columns is not None:
                entry['selected'] = any(c in selected_columns for c in matches)
            groups[orig_col] = entry
            grouped_dummy_cols.update(matches)

        for col, val in per_column_values.items():
            if col in grouped_dummy_cols:
                continue
            entry = {'encoded_columns': [col], 'max_abs_value': float(abs(val))}
            if selected_columns is not None:
                entry['selected'] = col in selected_columns
            groups[col] = entry

        return groups

    def _compute_correlation_pairs(self, X: pd.DataFrame, threshold: float = 0.80, max_pairs: int = 50) -> List[Dict]:
        """Pearson + Spearman correlation among training features, flagging |pearson| >= threshold."""
        if X.shape[1] < 2:
            return []
        pearson = X.corr(method='pearson')
        spearman = X.corr(method='spearman')
        cols = pearson.columns.tolist()
        pairs = []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                p = pearson.iloc[i, j]
                if pd.notna(p) and abs(p) >= threshold:
                    pairs.append({
                        'feature_a': cols[i],
                        'feature_b': cols[j],
                        'pearson': float(p),
                        'spearman': float(spearman.iloc[i, j]) if pd.notna(spearman.iloc[i, j]) else None
                    })
        pairs.sort(key=lambda r: abs(r['pearson']), reverse=True)
        return pairs[:max_pairs]

    def _manual_cv_search(self, X_scaled, y, candidates, is_classification: bool, cv, tie_breaking: str):
        """
        Manual CV loop so we can apply a one-standard-error tie-breaking rule
        sklearn's own LogisticRegressionCV/LassoCV don't expose uniformly.
        Returns (chosen_candidate, score_table) where score_table has one
        {'candidate', 'mean_score', 'se_score'} entry per evaluated candidate.
        """
        from sklearn.linear_model import LogisticRegression, Lasso
        from sklearn.metrics import roc_auc_score, r2_score

        score_table = []
        split_arg = (X_scaled, y) if is_classification else (X_scaled,)
        for cand in candidates:
            fold_scores = []
            for train_idx, val_idx in cv.split(*split_arg):
                X_tr, X_val = X_scaled[train_idx], X_scaled[val_idx]
                y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
                try:
                    if is_classification:
                        if y_tr.nunique() < 2:
                            continue
                        m = LogisticRegression(penalty='l1', solver='saga', C=cand, max_iter=2000, random_state=0)
                        m.fit(X_tr, y_tr)
                        proba = m.predict_proba(X_val)
                        if len(np.unique(y_val)) < 2:
                            score = m.score(X_val, y_val)
                        elif proba.shape[1] == 2:
                            score = roc_auc_score(y_val, proba[:, 1])
                        else:
                            score = roc_auc_score(y_val, proba, multi_class='ovr', labels=m.classes_)
                    else:
                        m = Lasso(alpha=cand, max_iter=2000, random_state=0)
                        m.fit(X_tr, y_tr)
                        score = r2_score(y_val, m.predict(X_val))
                    fold_scores.append(score)
                except Exception:
                    continue
            if fold_scores:
                score_table.append({
                    'candidate': float(cand),
                    'mean_score': float(np.mean(fold_scores)),
                    'se_score': float(np.std(fold_scores, ddof=1) / np.sqrt(len(fold_scores))) if len(fold_scores) > 1 else 0.0
                })

        if not score_table:
            return float(candidates[len(candidates) // 2]), score_table

        best = max(score_table, key=lambda r: r['mean_score'])
        if tie_breaking == 'one_standard_error':
            threshold = best['mean_score'] - best['se_score']
            eligible = [r for r in score_table if r['mean_score'] >= threshold]
            # More regularization = smaller C (classification) or larger alpha (continuous).
            chosen = min(eligible, key=lambda r: r['candidate']) if is_classification else max(eligible, key=lambda r: r['candidate'])
            return chosen['candidate'], score_table

        return best['candidate'], score_table

    def _run_selection_stability(self, X_train_imputed, y_train, is_classification, chosen_param, n_resamples, random_state) -> Dict[str, float]:
        """
        Repeatedly refit on bootstrap resamples of the (already imputed) training
        data at the already-chosen alpha/C, and report how often each feature's
        coefficient clears the selection tolerance - a quick, interpretable proxy
        for how sensitive the selection is to exactly which patients are in the
        training set.
        """
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression, Lasso
        from sklearn.utils import resample

        n_resamples = max(10, min(100, n_resamples))
        counts = {col: 0 for col in X_train_imputed.columns}
        n_ok = 0
        rng = np.random.RandomState(random_state)

        for i in range(n_resamples):
            seed = int(rng.randint(0, 1_000_000))
            try:
                if is_classification:
                    X_res, y_res = resample(X_train_imputed, y_train, stratify=y_train, random_state=seed)
                else:
                    X_res, y_res = resample(X_train_imputed, y_train, random_state=seed)
                if is_classification and y_res.nunique() < 2:
                    continue
                scaler = StandardScaler()
                X_res_scaled = scaler.fit_transform(X_res)
                if is_classification:
                    c_val = chosen_param if chosen_param else 1.0
                    m = LogisticRegression(penalty='l1', solver='saga', C=c_val, max_iter=2000, random_state=seed)
                    m.fit(X_res_scaled, y_res)
                    coefs = m.coef_
                    importances = np.max(np.abs(coefs), axis=0) if coefs.ndim > 1 else np.abs(coefs[0])
                else:
                    a_val = chosen_param if chosen_param else 0.01
                    m = Lasso(alpha=a_val, max_iter=2000, random_state=seed)
                    m.fit(X_res_scaled, y_res)
                    importances = np.abs(m.coef_)
                for j, col in enumerate(X_train_imputed.columns):
                    if importances[j] > self._L1_SELECTION_TOLERANCE:
                        counts[col] += 1
                n_ok += 1
            except Exception:
                continue

        if n_ok == 0:
            return {}
        frequencies = {col: round(count / n_ok, 3) for col, count in counts.items()}
        return dict(sorted(frequencies.items(), key=lambda kv: kv[1], reverse=True))
