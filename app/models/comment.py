"""
Comment Model - Clinical Review Workflow

A lightweight, generic comment thread attachable to any reviewable artifact
(a labeling rule set, a preprocessing run, a trained model, a scorecard).
Clinicians use it to flag concerns; the technical team reads and resolves.
"""
from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Index
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from app.core.database import Base


class Comment(Base):
    """A single comment on a reviewable artifact."""
    __tablename__ = "comments"

    id = Column(Integer, primary_key=True, index=True)

    artifact_type = Column(String(50), nullable=False)
    artifact_id = Column(String(100), nullable=False)

    body = Column(Text, nullable=False)
    status = Column(String(20), default="open", nullable=False)  # open | resolved

    author_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    author_role = Column(String(50), nullable=False)

    resolved_by_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    resolved_at = Column(DateTime(timezone=True), nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    author = relationship("User", foreign_keys=[author_id])
    resolved_by = relationship("User", foreign_keys=[resolved_by_id])

    __table_args__ = (
        Index("ix_comments_artifact", "artifact_type", "artifact_id"),
    )

    def __repr__(self):
        return f"<Comment {self.id} on {self.artifact_type}:{self.artifact_id}>"
