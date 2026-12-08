from dataclasses import dataclass
from sqlalchemy import create_engine, Column, String, Boolean, Integer, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker
from app.models.settings import Settings
from typing import Optional, List, Mapping
import os

Base = declarative_base()


@dataclass(frozen=True, slots=True)
class JobSummary:
    # Immutable snapshot for UI reads; keeps view code decoupled from ORM/session objects.
    id: str
    name: str
    job_type: str | None
    input_type: str | None
    input_path: str | None
    added_time: str | None
    status: str | None
    start_time: str | None
    end_time: str | None
    error_message: str | None
    json_path: str | None
    main_language: str | None
    double_pages: bool | None
    selected_rotation: int | None
    model_id: str | None = None
    device: str | None = None

class Job(Base):
    # Persistent ORM entity used for writes and full record lifecycle.
    __tablename__ = 'jobs'
    id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    job_type = Column(String) # printed or handwritten
    input_type = Column(String) # single_image, pdf, folder
    input_path = Column(String)
    added_time = Column(String)
    status = Column(String) # pending, running, complete, cancelled, error
    start_time = Column(String, nullable=True)
    end_time = Column(String, nullable=True)
    error_message = Column(String, nullable=True)
    json_path = Column(String, nullable=True)
    main_language = Column(String, nullable=True) # German, English, Dutch, Unset
    double_pages = Column(Boolean, nullable=True, default=False) # whether input is double pages
    selected_rotation = Column(Integer, nullable=True, default=0) # degrees: 0, 90, 180, 270
    model_id = Column(String, nullable=True) # kosmos-2.5, churro3b, trocr
    device = Column(String, nullable=True) # cuda or cpu


def _to_job_summary(job: Job) -> JobSummary:
    # Convert ORM rows to frozen DTOs before handing data to the UI layer.
    return JobSummary(
        id=job.id,
        name=job.name,
        job_type=job.job_type,
        input_type=job.input_type,
        input_path=job.input_path,
        added_time=job.added_time,
        status=job.status,
        start_time=job.start_time,
        end_time=job.end_time,
        error_message=job.error_message,
        json_path=job.json_path,
        main_language=job.main_language,
        double_pages=job.double_pages,
        selected_rotation=job.selected_rotation,
        model_id=getattr(job, "model_id", None),
        device=getattr(job, "device", None),
    )

class JobDB:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or Settings()
        db_path = os.path.join(self.settings.working_directory, 'jobs.db')
        self.engine = create_engine(f'sqlite:///{db_path}', echo=False, future=True)
        Base.metadata.create_all(self.engine)
        self._ensure_schema_columns()
        self.Session = sessionmaker(bind=self.engine, future=True)

    def _ensure_schema_columns(self) -> None:
        """Add nullable columns introduced after initial table creation without losing data."""
        columns = {col["name"] for col in inspect(self.engine).get_columns("jobs")}
        migrations = (
            ("model_id", "ALTER TABLE jobs ADD COLUMN model_id VARCHAR"),
            ("device", "ALTER TABLE jobs ADD COLUMN device VARCHAR"),
        )
        missing = [sql for name, sql in migrations if name not in columns]
        if missing:
            with self.engine.begin() as conn:
                for sql in missing:
                    conn.execute(text(sql))

    def add_job(self, job: Job) -> None:
        with self.Session() as session:
            session.add(job)
            session.commit()

    def update_job(self, job_id: str, updates: Mapping[str, object]) -> None:
        with self.Session() as session:
            job = session.get(Job, job_id)
            if job:
                for k, v in updates.items():
                    setattr(job, k, v)
                session.commit()

    def get_job(self, job_id: str) -> Optional[Job]:
        with self.Session() as session:
            return session.get(Job, job_id)

    def list_jobs(self, limit: Optional[int] = None, offset: int = 0) -> List[Job]:
        with self.Session() as session:
            # return jobs ordered by added time desc, then by name for consistent ordering
            query = session.query(Job).order_by(Job.added_time.desc(), Job.name.asc())
            if limit is not None:
                query = query.limit(limit).offset(offset)
            return query.all()

    def list_job_summaries(self, limit: Optional[int] = None, offset: int = 0) -> List[JobSummary]:
        with self.Session() as session:
            query = session.query(Job).order_by(Job.added_time.desc(), Job.name.asc())
            if limit is not None:
                query = query.limit(limit).offset(offset)
            return [_to_job_summary(job) for job in query.all()]

    def count_jobs(self) -> int:
        with self.Session() as session:
            return session.query(Job).count()

    def count_running_jobs(self) -> int:
        with self.Session() as session:
            return session.query(Job).filter(Job.status == "running").count()

    def delete_job(self, job_id: str) -> None:
        with self.Session() as session:
            job = session.get(Job, job_id)
            if job:
                session.delete(job)
                session.commit()

    def clear_all_jobs(self) -> None:
        """for the job db seeding script (debugging)"""
        with self.Session() as session:
            session.query(Job).delete()
            session.commit()
