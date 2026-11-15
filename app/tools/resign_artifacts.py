"""
One-off: sign legacy (unsigned) pickle/joblib artifacts already in MinIO.

Signing blesses whatever is currently in the bucket - only run it if you trust
the existing objects. Run inside the API container:

    python -m app.tools.resign_artifacts            # dry run
    python -m app.tools.resign_artifacts --apply

Then set ALLOW_UNSIGNED_ARTIFACTS=false in .env and restart the API.
"""
import io
import sys

from app.core.artifact_security import MAGIC, sign
from app.services.minio_service import get_minio_service

apply = "--apply" in sys.argv
svc = get_minio_service()
signed = skipped = 0
for bucket in (svc.models_bucket, "ml-datasets"):
    if not svc.client.bucket_exists(bucket):
        continue
    for obj in svc.client.list_objects(bucket, recursive=True):
        if not obj.object_name.endswith(".pkl"):
            continue
        resp = svc.client.get_object(bucket, obj.object_name)
        data = resp.read()
        resp.close()
        resp.release_conn()
        if data.startswith(MAGIC):
            skipped += 1
            continue
        print(("signing " if apply else "would sign ") + f"{bucket}/{obj.object_name}")
        if apply:
            blob = sign(data)
            svc.client.put_object(bucket, obj.object_name, io.BytesIO(blob), length=len(blob),
                                  content_type="application/octet-stream")
        signed += 1
print(f"done: {signed} {'signed' if apply else 'to sign'}, {skipped} already signed")
