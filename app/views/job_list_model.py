from datetime import datetime

from PySide6.QtCore import QAbstractListModel, QModelIndex, Qt

from app.models.job_db import JobSummary


class JobListModel(QAbstractListModel):
    CPU_FALLBACK_ROLE = Qt.UserRole + 1

    def __init__(self, parent=None) -> None:
        """Initialize the in-memory list model for job summaries."""
        super().__init__(parent)
        self._jobs: list[JobSummary] = []
        self._cpu_fallback_notices = {}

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
            notice = self._cpu_notice_text(job)
            return self._build_accessible_label(job) + (f", {notice}" if notice else "")

        if role in (self.CPU_FALLBACK_ROLE, Qt.ToolTipRole):
            return self._cpu_notice_text(job)

        return None

    def set_jobs(self, jobs: list[JobSummary]) -> None:
        """Replace the current job list and notify attached views."""
        self.beginResetModel()
        self._jobs = list(jobs)
        self.endResetModel()

    def set_cpu_fallback_notices(self, job_id, notices):
        notices = tuple(notices)
        if notices == self._cpu_fallback_notices.get(job_id, ()):
            return
        if notices:
            self._cpu_fallback_notices[job_id] = notices
        else:
            self._cpu_fallback_notices.pop(job_id, None)
        for row, job in enumerate(self._jobs):
            if job.id == job_id:
                index = self.index(row)
                self.dataChanged.emit(index, index, [self.CPU_FALLBACK_ROLE,
                                                     Qt.ToolTipRole, Qt.AccessibleTextRole])
                break

    def _cpu_notice_text(self, job):
        if job.status != "running":
            return ""
        notices = self._cpu_fallback_notices.get(job.id, ())
        return "CPU: " + "; ".join(f"{model} — {reason}" for model, reason in notices) if notices else ""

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
