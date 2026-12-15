"""
Review Sign-off Model - Clinical Review Workflow

A clinician's overall verdict ("looks clinically reasonable" / "has
concerns") on a reviewable artifact, separate from individual comments.
Reuses the same artifact_type/artifact_id addressing as `Comment`
(app/models/comment.py), extended with "pipeline_run" alongside the
existing labeling_ruleset/preprocessing_run/trained_model/scorecard types.
"""
from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Index, UniqueConstraint
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from app.core.database import Base


class ReviewSignOff(Base):
    """A clinician's sign-off status on one reviewable artifact."""
    __tablename__ = "review_signoffs"

    id = Column(Integer, primary_key=True, index=True)

    artifact_type = Column(String(50), nullable=False)
    artifact_id = Column(String(100), nullable=False)

    status = Column(String(20), nullable=False)  # reasonable | concerns
    note = Column(Text, nullable=True)

    signed_by_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    signed_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    signed_by = relationship("User", foreign_keys=[signed_by_id])

    __table_args__ = (
        Index("ix_review_signoffs_artifact", "artifact_type", "artifact_id"),
        UniqueConstraint("artifact_type", "artifact_id", name="uq_review_signoffs_artifact"),
    )

    def __repr__(self):
        return f"<ReviewSignOff {self.artifact_type}:{self.artifact_id} {self.status}>"
