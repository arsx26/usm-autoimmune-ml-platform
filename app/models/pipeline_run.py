"""
Pipeline Run Model - Versioning / Lineage

Ties together, under one row keyed by the dataset's batch id, everything
that was done to produce a trained model: which preprocessing steps ran,
what labeling method was used, what LASSO/feature-engineering thresholds
were chosen, and which training job the run ended in. `batch_id` is the
same UUID used as `session_id` during preview/staging and as
`FlexibleDatasetWide.import_batch_id` once promoted, so no new id needs to
be threaded through the frontend.
"""
from sqlalchemy import Column, String, DateTime, ForeignKey
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from app.core.database import Base


class PipelineRun(Base):
    """One row per dataset batch, accumulating what each pipeline stage did to it."""
    __tablename__ = "pipeline_runs"

    batch_id = Column(String(36), primary_key=True)

    dataset_label = Column(String(200), nullable=True)

    preprocessing_steps = Column(JSONB, nullable=False, default=list)
    labeling_summary = Column(JSONB, nullable=True)

    # ML-prep wizard state (backlog #5): lets the wizard restore a researcher's
    # choices on reload, or show them correctly when another researcher views
    # this batch via Team continuation, instead of resetting to defaults.
    target_config = Column(JSONB, nullable=True)
    feature_engineering_summary = Column(JSONB, nullable=True)
    validation_summary = Column(JSONB, nullable=True)

    feature_selection_job_id = Column(String(36), ForeignKey("training_jobs.job_id"), nullable=True)
    feature_selection_summary = Column(JSONB, nullable=True)

    training_job_id = Column(String(36), ForeignKey("training_jobs.job_id"), nullable=True)

    # Cross-researcher continuation: set when this batch was created by forking
    # another researcher's batch. Points at that source PipelineRun's batch_id.
    forked_from_batch_id = Column(String(36), ForeignKey("pipeline_runs.batch_id"), nullable=True)

    created_by_id = Column(ForeignKey("users.id"), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    created_by = relationship("User", foreign_keys=[created_by_id])

    def __repr__(self):
        return f"<PipelineRun {self.batch_id}>"
