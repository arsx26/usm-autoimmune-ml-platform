"""
Integrity protection for pickled/joblib artifacts stored in MinIO.

pickle/joblib deserialization executes arbitrary code, so we never load bytes
from object storage unless they carry a valid HMAC-SHA256 tag created by this
application. Someone who can write to MinIO but does not know the signing key
cannot forge an artifact that will load.

Wire format:  MAGIC (7 bytes) | HMAC-SHA256 (32 bytes) | payload

Signing key: ARTIFACT_SIGNING_KEY if set, otherwise derived from JWT_SECRET_KEY.

Legacy (unsigned) artifacts written before this change are accepted only while
ALLOW_UNSIGNED_ARTIFACTS is true (default, with a loud warning). Run
scripts/resign_artifacts.py once, then set ALLOW_UNSIGNED_ARTIFACTS=false.
"""
import hashlib
import hmac
import io
import logging
import os
import pickle

from app.core.config import settings

logger = logging.getLogger(__name__)

MAGIC = b"USMSIG1"
_TAG_LEN = 32


def _key() -> bytes:
    raw = os.getenv("ARTIFACT_SIGNING_KEY") or settings.JWT_SECRET_KEY
    return hashlib.sha256(b"usm-artifact-signing:" + raw.encode()).digest()


def _allow_unsigned() -> bool:
    return os.getenv("ALLOW_UNSIGNED_ARTIFACTS", "true").lower() == "true"


def sign(payload: bytes) -> bytes:
    """Prefix payload with magic + HMAC tag."""
    tag = hmac.new(_key(), payload, hashlib.sha256).digest()
    return MAGIC + tag + payload


def verify(blob: bytes, source: str = "artifact") -> bytes:
    """Return the verified payload, or raise ValueError."""
    if blob.startswith(MAGIC):
        tag = blob[len(MAGIC):len(MAGIC) + _TAG_LEN]
        payload = blob[len(MAGIC) + _TAG_LEN:]
        expected = hmac.new(_key(), payload, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, expected):
            raise ValueError(f"Integrity check failed for {source}: bad signature")
        return payload
    if _allow_unsigned():
        logger.warning(
            "Loading UNSIGNED artifact %s (ALLOW_UNSIGNED_ARTIFACTS=true). "
            "Re-sign legacy artifacts and disable this.", source
        )
        return blob
    raise ValueError(f"Refusing to load unsigned artifact: {source}")


def signed_pickle_dumps(obj) -> bytes:
    return sign(pickle.dumps(obj))


def signed_pickle_loads(blob: bytes, source: str = "artifact"):
    return pickle.loads(verify(blob, source))  # nosec - integrity verified above


def signed_joblib_dump(obj) -> bytes:
    import joblib
    buf = io.BytesIO()
    joblib.dump(obj, buf)
    return sign(buf.getvalue())


def signed_joblib_loads(blob: bytes, source: str = "artifact"):
    import joblib
    return joblib.load(io.BytesIO(verify(blob, source)))  # nosec - verified above
