"""
Batch content fingerprinting for train/serve-skew detection.

Phase 1 ("Detect") of the batch-freezing safeguard under a FREEZE-ON-TRAIN
policy: once any model trains on a batch, that batch is expected to stay
immutable. This module captures a deterministic content fingerprint of a
batch's source rows at generation time, so later drift (rows added, edited,
or removed) can be detected and surfaced. It does NOT prevent edits -- that
is Phase 2 ("Prevent").

No DB migration: the baseline fingerprint + row count live inside the existing
dataset-generation job's result JSONB (see run_dataset_generation).

The fingerprint mirrors exactly how DatasetGenerator loads a batch:
FlexibleDatasetWide rows by import_batch_id, falling back to non-deleted
ImportPreviewStaging rows -- so a drift verdict reflects what training saw.
"""
import hashlib
import json
import logging
import uuid as uuid_lib
from datetime import datetime, timezone
from typing import Optional

from app.models.flexible_data import FlexibleDatasetWide, ImportPreviewStaging

logger = logging.getLogger(__name__)


def _batch_uuid(batch_id) -> Optional[uuid_lib.UUID]:
    try:
        return uuid_lib.UUID(str(batch_id))
    except (ValueError, AttributeError, TypeError):
        logger.warning("batch fingerprint: invalid batch_id %r", batch_id)
        return None


def _canonical(record_id, data) -> str:
    """Stable per-row string: record id + canonical (sorted-key) JSON of data."""
    try:
        payload = json.dumps(data, sort_keys=True, default=str, separators=(",", ":"))
    except (TypeError, ValueError):
        payload = str(data)
    return f"{record_id}\x1f{payload}"


def count_batch_rows(db, batch_id: str) -> Optional[int]:
    """Cheap COUNT of a batch's source rows (one indexed query). None if unreadable."""
    bu = _batch_uuid(batch_id)
    if bu is None:
        return None
    n = (
        db.query(FlexibleDatasetWide.id)
        .filter(FlexibleDatasetWide.import_batch_id == bu)
        .count()
    )
    if n == 0:
        n = (
            db.query(ImportPreviewStaging.staging_id)
            .filter(
                ImportPreviewStaging.session_id == bu,
                ImportPreviewStaging.is_deleted == False,  # noqa: E712
            )
            .count()
        )
    return n


def compute_batch_fingerprint(db, batch_id: str) -> Optional[dict]:
    """
    Deterministic SHA256 content fingerprint of a batch's source rows.

    Returns {fingerprint, row_count, source, computed_at} or None if the
    batch_id is unusable / has no rows. Order-independent (rows are sorted),
    so it is stable across DB row ordering.
    """
    bu = _batch_uuid(batch_id)
    if bu is None:
        return None

    rows = (
        db.query(FlexibleDatasetWide.record_id, FlexibleDatasetWide.data)
        .filter(FlexibleDatasetWide.import_batch_id == bu)
        .all()
    )
    source = "flexible_dataset_wide"
    if not rows:
        rows = (
            db.query(ImportPreviewStaging.row_number, ImportPreviewStaging.row_data)
            .filter(
                ImportPreviewStaging.session_id == bu,
                ImportPreviewStaging.is_deleted == False,  # noqa: E712
            )
            .all()
        )
        source = "import_preview_staging"
    if not rows:
        return None

    lines = sorted(_canonical(r[0], r[1]) for r in rows)
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return {
        "fingerprint": h.hexdigest(),
        "row_count": len(rows),
        "source": source,
        "computed_at": datetime.now(timezone.utc).isoformat(),
    }


def check_batch_drift(db, baseline: Optional[dict], batch_id: str) -> dict:
    """
    Compare a batch's current content against a stored baseline fingerprint.

    baseline: dict previously produced by compute_batch_fingerprint and stored
    in the dataset job result (augmented with 'captured_at_train': bool), or
    None if never captured.

    Fast path: if the row count already differs from the baseline, the batch
    has drifted and no hashing is needed. Only when counts match is the full
    fingerprint recomputed (to catch in-place edits that preserve row count).

    Returns {status, ...detail}. status:
      - "verified":   baseline captured at train time, current matches
      - "monitoring": baseline captured post-hoc (backfill), current matches
      - "drifted":    baseline exists but current content differs
      - "unverified": no baseline stored, or batch unreadable
    """
    if not baseline or not baseline.get("fingerprint"):
        return {"status": "unverified", "reason": "no baseline captured"}

    captured_at_train = baseline.get("captured_at_train", True)
    baseline_rows = baseline.get("row_count")

    current_count = count_batch_rows(db, batch_id)
    if current_count is None:
        return {"status": "unverified", "reason": "batch not readable"}

    # Fast path: row-count change => definite drift, skip hashing.
    if baseline_rows is not None and current_count != baseline_rows:
        return {
            "status": "drifted",
            "change": "rows_added" if current_count > baseline_rows else "rows_removed",
            "trained_rows": baseline_rows,
            "current_rows": current_count,
        }

    current = compute_batch_fingerprint(db, batch_id)
    if not current:
        return {"status": "unverified", "reason": "batch not readable"}

    if current["fingerprint"] == baseline["fingerprint"]:
        return {
            "status": "verified" if captured_at_train else "monitoring",
            "current_rows": current["row_count"],
        }
    return {
        "status": "drifted",
        "change": "rows_edited",
        "trained_rows": baseline_rows,
        "current_rows": current["row_count"],
    }
