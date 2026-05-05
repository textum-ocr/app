from datetime import datetime

from PySide6.QtCore import QAbstractListModel, QModelIndex, Qt

from app.models.job_db import JobSummary


class JobListModel(QAbstractListModel):
    def __init__(self, parent=None) -> None:
        """Initialize the in-memory list model for job summaries."""
        super().__init__(parent)
        self._jobs: list[JobSummary] = []

    def rowCount(self, parent=QModelIndex()) -> int:
        """Return the number of rows exposed by the model."""
        if parent.isValid():
            return 0
        return len(self._jobs)

    def data(self, index: QModelIndex, role=Qt.DisplayRole):
        """Return display, payload, or accessibility data for a row."""
        if not index.isValid():
            return None

        job = self._jobs[index.row()]

        if role == Qt.DisplayRole:
            return job.name or "Unnamed Job"

        if role == Qt.UserRole:
            return job

        if role == Qt.AccessibleTextRole:
            return self._build_accessible_label(job)

        return None

    def set_jobs(self, jobs: list[JobSummary]) -> None:
        """Replace the current job list and notify attached views."""
        self.beginResetModel()
        self._jobs = list(jobs)
        self.endResetModel()

    @classmethod
    def _build_accessible_label(cls, job: JobSummary) -> str:
        """Build a readable accessibility label for screen readers."""
        return (
            f"{job.name or 'Unnamed Job'}, status {job.status or 'N/A'}, "
            f"job type {job.job_type or 'N/A'}, input type {job.input_type or 'N/A'}, "
            f"added {cls._format_time(job.added_time)}"
        )

    @staticmethod
    def _format_time(timestamp: str | None) -> str:
        """Format an ISO timestamp for presentation with fallback."""
        if not timestamp:
            return "N/A"

        try:
            return datetime.fromisoformat(timestamp).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            return timestamp