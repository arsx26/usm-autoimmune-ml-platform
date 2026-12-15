import sys, json
sys.path.insert(0, "/")
from app.core.database import SessionLocal
from app.models.training_job import TrainingJob
from app.models.user import User
from sqlalchemy import func

db = SessionLocal()

print("=== Users ===")
for u in db.query(User).all():
    print(u.id, u.username, u.full_name, "superuser=", getattr(u, "is_superuser", None))

print()
print("=== Completed base_model/ensemble jobs by owner ===")
rows = (
    db.query(TrainingJob.user_id, TrainingJob.job_type, TrainingJob.status, func.count(TrainingJob.job_id))
    .filter(TrainingJob.job_type.in_(["BASE_MODEL", "ENSEMBLE"]))
    .group_by(TrainingJob.user_id, TrainingJob.job_type, TrainingJob.status)
    .all()
)
for r in rows:
    print(r)
print("DONE_OK")
