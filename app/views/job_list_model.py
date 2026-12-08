from datetime import datetime

from PySide6.QtCore import QAbstractListModel, QModelIndex, Qt

from app.models.job_db import JobSummary
from pathlib import Path
from app.utils.ocr_integrity import read_integrity, result_signature


class JobListModel(QAbstractListModel):
    CPU_FALLBACK_ROLE = Qt.UserRole + 1
    COMPLETENESS_ROLE = Qt.UserRole + 2

    def __init__(self, parent=None) -> None:
        """Initialize the in-memory list model for job summaries."""
        super().__init__(parent)
        self._jobs: list[JobSummary] = []
        self._cpu_fallback_notices = {}
        self._integrity_cache = {}
        self._completeness_notices = {}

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
            notice = "; ".join(filter(None, (self._cpu_notice_text(job), self._completeness_notices.get(job.id, ""))))
            return self._build_accessible_label(job) + (f", {notice}" if notice else "")

        if role == self.CPU_FALLBACK_ROLE:
            return self._cpu_notice_text(job)
        if role == self.COMPLETENESS_ROLE:
            return self._completeness_notices.get(job.id, "")
        if role == Qt.ToolTipRole:
            return "; ".join(filter(None, (self._cpu_notice_text(job), self._completeness_notices.get(job.id, ""))))

        return None

    def set_jobs(self, jobs: list[JobSummary]) -> None:
        """Replace the current job list and notify attached views."""
        self.beginResetModel()
        self._jobs = list(jobs)
        self._completeness_notices = {job.id: self._integrity_notice(job) for job in self._jobs}
        if len(self._integrity_cache) > 256:
            self._integrity_cache.clear()
        self.endResetModel()

    def _integrity_notice(self, job):
        if job.status != "complete" or not job.json_path:
            return ""
        path = Path(job.json_path)
        sidecar = path.with_suffix(".integrity.json")
        try:
            signature = (result_signature(path), result_signature(sidecar))
        except OSError:
            return "Integrity unavailable" if sidecar.exists() else ""
        cached = self._integrity_cache.get(str(path))
        if cached and cached[0] == signature:
            return cached[1]
        # Metadata-only UI refresh: producer-bound inode/size/mtime/ctime detect
        # replacement/edits without hashing large result files on the UI thread.
        # The shared reader defaults to full SHA validation for audits/scripts.
        summary = read_integrity(path, verify_digest=False)
        if summary is None:
            notice = "Integrity unavailable (stale or invalid)"
        else:
            notice = f"Page Stats: {summary['counts']['skipped_pages']} skipped / {summary['result_pages']} total"
            if (summary["pages_match_expected"] is False or summary["flags"].get("duplicate_page_ids")
                or summary["flags"].get("fewer_generated_than_input")):
                notice += " — completeness mismatch"
            elif summary["pages_match_expected"] is None:
                notice += " — expected count unknown"
            if summary["flags"].get("any_md_fallback") or summary["flags"].get("any_md_truncated"):
                notice += " — summary/partial output"
        self._integrity_cache[str(path)] = (signature, notice)
        return notice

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
        model_part = f", model {job.model_id}" if getattr(job, "model_id", None) else ""
        return (
            f"{job.name or 'Unnamed Job'}, status {job.status or 'N/A'}, "
            f"job type {job.job_type or 'N/A'}, input type {job.input_type or 'N/A'}"
            f"{model_part}, added {cls._format_time(job.added_time)}"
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
