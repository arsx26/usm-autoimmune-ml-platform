"""
Clinical Review Comments API

A generic comment thread attachable to any reviewable artifact:
a labeling rule set, a preprocessing run, a trained model, or a scorecard.
Clinicians flag concerns; the technical team reads and resolves them.
"""
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session
from typing import List, Optional
from pydantic import BaseModel, Field, field_validator
from datetime import datetime
import logging

from app.core.database import get_db
from app.api.deps import get_current_active_user, UserRole
from app.models.user import User
from app.models.comment import Comment

logger = logging.getLogger(__name__)
router = APIRouter()

VALID_ARTIFACT_TYPES = {
    "labeling_ruleset",
    "preprocessing_run",
    "trained_model",
    "scorecard",
    "pipeline_run",
}

# Roles allowed to resolve/reopen a comment ("tech-side only" per SME feedback)
TECH_ROLES = {UserRole.ADMIN, UserRole.RESEARCHER, UserRole.VIEWER}


class CommentCreate(BaseModel):
    artifact_type: str
    artifact_id: str
    body: str = Field(..., min_length=1, max_length=4000)

    @field_validator("body")
    @classmethod
    def body_not_blank(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("Comment body cannot be blank")
        return stripped


class CommentOut(BaseModel):
    id: int
    artifact_type: str
    artifact_id: str
    body: str
    status: str
    author_id: int
    author_name: str
    author_role: str
    resolved_by_name: Optional[str] = None
    resolved_at: Optional[datetime] = None
    created_at: datetime
    can_resolve: bool = False


def _display_name(user: Optional[User]) -> str:
    if not user:
        return "Unknown user"
    return user.full_name or user.username


def _to_out(comment: Comment, current_user: Optional[User] = None) -> CommentOut:
    return CommentOut(
        id=comment.id,
        artifact_type=comment.artifact_type,
        artifact_id=comment.artifact_id,
        body=comment.body,
        status=comment.status,
        author_id=comment.author_id,
        author_name=_display_name(comment.author),
        author_role=comment.author_role,
        resolved_by_name=_display_name(comment.resolved_by) if comment.resolved_by_id else None,
        resolved_at=comment.resolved_at,
        created_at=comment.created_at,
        can_resolve=bool(
            comment.status == "open"
            and current_user is not None
            and current_user.role in TECH_ROLES
        ),
    )


@router.post("", response_model=CommentOut, status_code=status.HTTP_201_CREATED)
async def create_comment(
    payload: CommentCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Post a new comment on an artifact. Any authenticated user may post —
    the author's role is stamped on the comment so the thread shows who said what."""
    if payload.artifact_type not in VALID_ARTIFACT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"artifact_type must be one of: {', '.join(sorted(VALID_ARTIFACT_TYPES))}",
        )

    comment = Comment(
        artifact_type=payload.artifact_type,
        artifact_id=str(payload.artifact_id),
        body=payload.body.strip(),
        author_id=current_user.id,
        author_role=current_user.role,
    )
    db.add(comment)
    db.commit()
    db.refresh(comment)

    return _to_out(comment, current_user)


@router.get("", response_model=List[CommentOut])
async def list_comments(
    artifact_type: str = Query(...),
    artifact_id: str = Query(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """List all comments on an artifact, oldest first (thread order)."""
    rows = (
        db.query(Comment)
        .filter(
            Comment.artifact_type == artifact_type,
            Comment.artifact_id == str(artifact_id),
        )
        .order_by(Comment.created_at.asc())
        .all()
    )
    return [_to_out(c, current_user) for c in rows]


@router.patch("/{comment_id}/resolve", response_model=CommentOut)
async def resolve_comment(
    comment_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Mark a comment resolved. Tech-side only — clinicians raise concerns,
    the technical team closes them out once addressed."""
    if current_user.role not in TECH_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the technical team can resolve comments",
        )

    comment = db.query(Comment).filter(Comment.id == comment_id).first()
    if not comment:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Comment not found")

    comment.status = "resolved"
    comment.resolved_by_id = current_user.id
    comment.resolved_at = datetime.utcnow()
    db.commit()
    db.refresh(comment)

    return _to_out(comment, current_user)


@router.patch("/{comment_id}/reopen", response_model=CommentOut)
async def reopen_comment(
    comment_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user),
):
    """Reopen a previously resolved comment (tech-side only)."""
    if current_user.role not in TECH_ROLES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the technical team can reopen comments",
        )

    comment = db.query(Comment).filter(Comment.id == comment_id).first()
    if not comment:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Comment not found")

    comment.status = "open"
    comment.resolved_by_id = None
    comment.resolved_at = None
    db.commit()
    db.refresh(comment)

    return _to_out(comment, current_user)
