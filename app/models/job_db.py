from sqlalchemy import create_engine, Column, String, Boolean, Integer
from sqlalchemy.orm import declarative_base, sessionmaker
from app.models.settings import Settings
from typing import Optional, List, Mapping
import os

Base = declarative_base()

class Job(Base):
    __tablename__ = 'jobs'
    id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    job_type = Column(String) # printed or handwritten
    input_type = Column(String) # single_image, pdf, folder
    input_path = Column(String)
    added_time = Column(String)
    status = Column(String)
    start_time = Column(String, nullable=True)
    end_time = Column(String, nullable=True)
    error_message = Column(String, nullable=True)
    json_path = Column(String, nullable=True)
    main_language = Column(String, nullable=True) # German, English, Dutch, Unset
    double_pages = Column(Boolean, nullable=True, default=False) # whether input is double pages
    selected_rotation = Column(Integer, nullable=True, default=0) # degrees: 0, 90, 180, 270

class JobDB:
    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or Settings()
        db_path = os.path.join(self.settings.working_directory, 'jobs.db')
        self.engine = create_engine(f'sqlite:///{db_path}', echo=False, future=True)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine, future=True)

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

    def count_jobs(self) -> int:
        with self.Session() as session:
            return session.query(Job).count()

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
