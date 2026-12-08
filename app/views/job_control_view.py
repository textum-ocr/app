from datetime import datetime
import importlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace
import uuid

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QAbstractItemView, QFileDialog, QHBoxLayout, QListView, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel,
    CardWidget,
    FluentIcon,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    MessageBox,
    MessageBoxBase,
    PushButton,
    SubtitleLabel,
)

from app.controller.export import export_pages_data, load_and_parse_json_export_data
from app.controller.job import _job_output_paths
from app.models.job_db import Job, JobDB, JobSummary
from app.models.settings import Settings
from app.utils.gpu_resource_manager import CPU_RETRY_REASON, NO_CUDA_REASON
from app.views.card_style import create_card_description, place_primary_button_right
from app.views.export_dialog import show_format_dialog
from app.views.job_card_delegate import JobCardDelegate
from app.views.job_list_model import JobListModel
from app.views.job_list_view import JobListView
from app.views.review import JobReviewWindow


# Try native trash integrations first, and only hard-delete as a last resort.
# send2trash maps to platform trash APIs; gio is a Linux fallback.
def move_to_trash(path: str) -> None:
    """Move a file or directory to trash, with safe fallbacks."""
    try:
        spec = importlib.util.find_spec("send2trash")
        if spec is not None:
            send2trash = importlib.import_module("send2trash").send2trash
            send2trash(path)
            return
    except Exception:
        pass
    try:
        subprocess.run(["gio", "trash", path], check=False)
        return
    except Exception:
        pass
    try:
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
    except Exception:
        pass


class JobRefreshWorker(QThread):
    loaded = Signal(int, object, int, int)
    failed = Signal(int, str)

    def __init__(self, working_directory: str, limit: int, request_id: int, parent=None) -> None:
        """Initialize a background refresh request."""
        super().__init__(parent)
        self.working_directory = working_directory
        self.limit = limit
        self.request_id = request_id

    def run(self) -> None:
        """Load job summaries and emit results from the worker thread."""
        try:
            # JobDB expects an object with .working_directory; use a tiny thread-local shim
            # instead of sharing the full Settings instance across threads.
            settings = SimpleNamespace(working_directory=self.working_directory)
            job_db = JobDB(settings)
            jobs = job_db.list_job_summaries(limit=self.limit)
            total_jobs = job_db.count_jobs()
            running_jobs = job_db.count_running_jobs()
            self.loaded.emit(self.request_id, jobs, total_jobs, running_jobs)
        except Exception as exc:
            self.failed.emit(self.request_id, str(exc))


class RenameJobDialog(MessageBoxBase):
    """Fluent modal dialog for renaming a completed job."""

    def __init__(self, initial_name: str | None = None, parent=None) -> None:
        host = parent.window() if parent is not None else None
        super().__init__(host)
        self.job_name = ""

        self.widget.setMinimumWidth(440)
        self.widget.setMaximumWidth(520)

        self.title_label = SubtitleLabel("Rename Job", self.widget)
        self.subtitle_label = create_card_description(
            "Enter a new name for this job.",
            self.widget,
        )
        self.name_edit = LineEdit(self.widget)
        self.name_edit.setClearButtonEnabled(True)
        placeholder = f"Job {datetime.now().strftime('%d.%m.%Y %H:%M:%S')}"
        self.name_edit.setPlaceholderText(placeholder)
        if initial_name:
            self.name_edit.setText(initial_name)
            self.name_edit.selectAll()
        self.name_edit.returnPressed.connect(self.yesButton.click)

        self.viewLayout.addWidget(self.title_label)
        self.viewLayout.addWidget(self.subtitle_label)
        self.viewLayout.addSpacing(4)
        self.viewLayout.addWidget(self.name_edit)

        self.cancelButton.setText("Cancel")
        self.cancelButton.setCursor(Qt.CursorShape.PointingHandCursor)
        self.yesButton.setText("Use this Name")
        self.yesButton.setCursor(Qt.CursorShape.PointingHandCursor)

        place_primary_button_right(self)

        self.name_edit.setFocus()

    def validate(self) -> bool:
        self.job_name = self.name_edit.text()
        return True


class JobControlView(QWidget):
    def __init__(self, job_controller=None) -> None:
        """Initialize the job control panel and its state."""
        super().__init__()
        self.setObjectName("jobControl")
        self.setStyleSheet("#jobControl { background-color: transparent; }")

        self.settings = Settings()
        self.job_db = JobDB(self.settings)
        self.job_controller = job_controller
        self.logger = logging.getLogger("JobControlView")
        self._review_windows = []
        self._review_windows_by_job_id = {}
        self._last_refresh_time = 0.0
        self._jobs_per_page = 100
        self._displayed_job_count = self._jobs_per_page
        self._has_more_jobs = False
        self._is_loading_more = False
        self._needs_active_refresh = False
        self._has_loaded_once = False
        self._cached_total_jobs = 0
        self._cached_visible_job_count = 0
        self._cached_running_job_count = 0
        self._refresh_request_id = 0
        self._queued_refresh = False
        self._queued_reset_pagination = False
        self._active_refresh_worker: JobRefreshWorker | None = None
        self._is_closing = False
        self._cpu_fallback_notices = {}

        self.refresh_interval = 15
        self.refresh_seconds_left = self.refresh_interval
        self._pending_scroll_restore_value: int | None = None

        self._build_ui()
        self._configure_timers()
        self._connect_controller_signals()

    def _connect_controller_signals(self) -> None:
        """Subscribe to controller events that require a visible list refresh."""
        if self.job_controller is None:
            return

        refresh_signal = getattr(self.job_controller, "refresh_requested", None)
        if refresh_signal is not None:
            refresh_signal.connect(self._on_controller_refresh_requested)
        self.job_controller.cpu_fallback_changed.connect(self._on_cpu_fallback_changed)
        self.job_controller.cuda_fault_changed.connect(self._on_cuda_fault_changed)
        self.job_controller.bulk_restart_active_changed.connect(self._on_bulk_restart_active_changed)
        self.job_controller.bulk_restart_finished.connect(self._on_bulk_restart_finished)
        self._on_bulk_restart_active_changed(self.job_controller.bulk_restart_active())
        if self.job_controller.cuda_fault_reason() is not None:
            self._on_cuda_fault_changed(self.job_controller.cuda_fault_reason())
        for job_id, notices in self.job_controller.cpu_fallback_notices().items():
            self._on_cpu_fallback_changed(job_id, notices)

    def _on_cuda_fault_changed(self, reason):
        self.cuda_restart_note_label.setText(
            f"CUDA disabled after a context fault. New jobs use CPU. Restart Textum to re-enable GPU.\n{reason}")
        self.cuda_restart_note_label.show()

    def _on_cpu_fallback_changed(self, job_id, notices):
        previous = self._cpu_fallback_notices.get(job_id, ())
        first_fallback = (any(reason != NO_CUDA_REASON for _, reason in notices)
                          and all(reason == NO_CUDA_REASON for _, reason in previous))
        if notices:
            self._cpu_fallback_notices[job_id] = tuple(notices)
        else:
            self._cpu_fallback_notices.pop(job_id, None)
        scroll = self._current_scroll_value()
        self.job_model.set_cpu_fallback_notices(job_id, notices)
        for row in range(self.job_model.rowCount()):
            index = self.job_model.index(row)
            if index.data(Qt.UserRole).id == job_id:
                self.job_delegate.sizeHintChanged.emit(index)
                break
        count = len(self._cpu_fallback_notices)
        reasons = {reason for active in self._cpu_fallback_notices.values() for _, reason in active}
        jobs = "job" if count == 1 else "jobs"
        if reasons == {NO_CUDA_REASON}:
            message = f"Processing {count} running {jobs} on CPU. CUDA is unavailable."
        elif reasons:
            message = f"CPU processing in {count} running {jobs}. See the job cards for details."
            if CPU_RETRY_REASON in reasons:
                message += " OCR switched to CPU after a CUDA error."
        else:
            message = ""
        self.cpu_fallback_note_label.setText(message)
        self.cpu_fallback_note_label.setVisible(bool(count))
        self.jobs_list.verticalScrollBar().setValue(scroll)
        self._pending_scroll_restore_value = scroll
        self._restore_scroll_value_later()
        if first_fallback:
            content = ("OCR switched to CPU after a CUDA error."
                       if any(reason == CPU_RETRY_REASON for _, reason in notices)
                       else "This job is using CPU for some models. See the job card for details.")
            InfoBar.info(title="CPU processing", content=content,
                         position=InfoBarPosition.TOP, parent=self, duration=5000)

    def _build_ui(self) -> None:
        """Construct the jobs panel, list, and header controls."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.jobs_panel = CardWidget(self)
        panel_layout = QVBoxLayout(self.jobs_panel)
        panel_layout.setSpacing(12)

        header_layout = QHBoxLayout()
        header_layout.setSpacing(12)
        self.jobs_count_label = BodyLabel("Job cards will load when this view is shown.", self.jobs_panel)
        header_layout.addWidget(self.jobs_count_label, 1)

        self.restart_all_btn = PushButton(FluentIcon.SYNC, "Restart cancelled / failed jobs", self.jobs_panel)
        self.restart_all_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.restart_all_btn.setToolTip("Requeue all cancelled and failed jobs. Previous generated results and edits are permanently discarded.")
        self.restart_all_btn.clicked.connect(self.restart_all_cancelled_jobs)
        header_layout.addWidget(self.restart_all_btn)

        self.load_more_btn = PushButton(FluentIcon.ADD, "Load More Jobs", self.jobs_panel)
        self.load_more_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.load_more_btn.clicked.connect(self.load_more_jobs)
        self.load_more_btn.hide()
        header_layout.addWidget(self.load_more_btn)

        self.refresh_btn = PushButton("Refresh", self.jobs_panel)
        self.refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refresh_btn.clicked.connect(self.refresh_jobs_and_reset_timer)
        self.refresh_btn.setMinimumWidth(self._refresh_button_width())
        header_layout.addWidget(self.refresh_btn)
        panel_layout.addLayout(header_layout)
        self.cpu_fallback_note_label = BodyLabel("", self.jobs_panel)
        self.cpu_fallback_note_label.setWordWrap(True)
        self.cpu_fallback_note_label.hide()
        panel_layout.addWidget(self.cpu_fallback_note_label)
        self.cuda_restart_note_label = BodyLabel("", self.jobs_panel)
        self.cuda_restart_note_label.setWordWrap(True)
        self.cuda_restart_note_label.hide()
        panel_layout.addWidget(self.cuda_restart_note_label)

        self.jobs_list = JobListView(self.jobs_panel)
        self.jobs_list.setViewMode(QListView.ViewMode.ListMode)
        self.jobs_list.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.jobs_list.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.jobs_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.jobs_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.jobs_list.setMouseTracking(True)
        self.jobs_list.viewport().setMouseTracking(True)
        self.jobs_list.setSpacing(2)
        self.jobs_list.setMinimumHeight(420)
        self.jobs_list.setUniformItemSizes(False)

        self.job_model = JobListModel(self.jobs_list)
        self.jobs_list.setModel(self.job_model)

        self.job_delegate = JobCardDelegate(self.jobs_list)
        self.job_delegate.actionTriggered.connect(self._handle_card_action)
        self.jobs_list.setItemDelegate(self.job_delegate)

        panel_layout.addWidget(self.jobs_list, 1)

        self.empty_state_label = BodyLabel(
            "No jobs have been created yet. To create a new job, go to the Home tab.",
            self.jobs_panel,
        )
        self.empty_state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_state_label.setWordWrap(True)
        self.empty_state_label.hide()
        panel_layout.addWidget(self.empty_state_label, 1)

        layout.addWidget(self.jobs_panel)

    def _configure_timers(self) -> None:
        """Set up refresh and animation timers used by the view."""
        self.refresh_timer = QTimer(self)
        self.refresh_timer.timeout.connect(self._on_refresh_timer)

        self.refresh_countdown_timer = QTimer(self)
        self.refresh_countdown_timer.timeout.connect(self._on_refresh_countdown_timer)

        self.running_animation_timer = QTimer(self)
        self.running_animation_timer.timeout.connect(self._animate_running_cards)
        self.running_animation_timer.setInterval(90)

    def showEvent(self, event) -> None:
        """Trigger initial or deferred refresh when the view is shown."""
        super().showEvent(event)
        if not self._has_loaded_once:
            self._has_loaded_once = True
            self._set_loading_state("Loading job cards...")
            QTimer.singleShot(0, lambda: self.refresh_jobs(reset_pagination=True))
        elif self._should_refresh_on_show():
            QTimer.singleShot(0, self.refresh_jobs)
        self._update_refresh_timer()

    def refresh_jobs_and_reset_timer(self) -> None:
        """Refresh jobs now and reset countdown state."""
        self.refresh_jobs()
        self.refresh_seconds_left = self.refresh_interval
        self.update_refresh_button_text()
        self._update_refresh_timer()

    def update_refresh_button_text(self) -> None:
        """Restore refresh button text and status line content."""
        self.refresh_btn.setText("Refresh")
        self._update_jobs_status_text(self._cached_visible_job_count, self._cached_total_jobs)

    def _on_refresh_countdown_timer(self) -> None:
        """Update the visible auto-refresh countdown while active."""
        if not self._needs_active_refresh:
            return

        if self.refresh_seconds_left > 0:
            self.refresh_seconds_left -= 1
        self._update_jobs_status_text(self._cached_visible_job_count, self._cached_total_jobs)

    def _on_refresh_timer(self) -> None:
        """Run periodic job refresh and restart countdown state."""
        self.refresh_jobs()
        self.refresh_seconds_left = self.refresh_interval
        self.update_refresh_button_text()
        self._update_refresh_timer()

    def _should_refresh_on_show(self) -> bool:
        """Decide whether a refresh is needed when the tab becomes visible."""
        if self._last_refresh_time == 0:
            return True

        time_since_refresh = time.time() - self._last_refresh_time
        if time_since_refresh > 2:
            return True

        return self._cached_running_job_count > 0

    def _update_refresh_timer(self) -> None:
        """Start or stop polling timers based on running job state."""
        has_running_jobs = self._cached_running_job_count > 0

        # Keep polling/animation timers active only while jobs are running.
        if has_running_jobs:
            self._needs_active_refresh = True
            if not self.refresh_timer.isActive():
                self.refresh_timer.start(self.refresh_interval * 1000)
            if not self.refresh_countdown_timer.isActive():
                self.refresh_countdown_timer.start(1000)
            if not self.running_animation_timer.isActive():
                self.running_animation_timer.start()
            self.refresh_seconds_left = self.refresh_interval
            self.update_refresh_button_text()
            return

        self._needs_active_refresh = False
        if self.refresh_timer.isActive():
            self.refresh_timer.stop()
        if self.refresh_countdown_timer.isActive():
            self.refresh_countdown_timer.stop()
        if self.running_animation_timer.isActive():
            self.running_animation_timer.stop()
        self.update_refresh_button_text()

    def _animate_running_cards(self) -> None:
        """Advance spinner animation and repaint visible cards."""
        if self._cached_running_job_count <= 0:
            return

        self.job_delegate.advance_running_animation()
        self.jobs_list.viewport().update()

    def _on_controller_refresh_requested(self) -> None:
        """Force a fresh jobs snapshot after controller-side state changes."""
        self.force_immediate_refresh()

    def force_immediate_refresh(self, reset_pagination: bool = False) -> None:
        """Request an immediate refresh, optionally resetting pagination."""
        self.refresh_jobs(reset_pagination=reset_pagination)

    def refresh_jobs(self, reset_pagination: bool = False) -> None:
        """Queue a jobs refresh and update pagination if requested."""
        if reset_pagination:
            self._displayed_job_count = self._jobs_per_page
        self._queue_refresh(reset_pagination=reset_pagination)

    def _queue_refresh(self, reset_pagination: bool) -> None:
        """Start or coalesce a background refresh worker request."""
        if self._is_closing:
            return

        # Monotonic request ids let us ignore stale worker results that finish later.
        self._refresh_request_id += 1
        request_id = self._refresh_request_id

        if self._active_refresh_worker is not None and self._active_refresh_worker.isRunning():
            # Coalesce bursts into one follow-up refresh after the active worker finishes.
            self._queued_refresh = True
            self._queued_reset_pagination = self._queued_reset_pagination or reset_pagination
            return

        if self.job_model.rowCount() == 0:
            self._set_loading_state("Loading job cards...")
        self._active_refresh_worker = JobRefreshWorker(
            self.settings.working_directory,
            self._displayed_job_count,
            request_id,
            self,
        )
        self._active_refresh_worker.loaded.connect(self._on_jobs_loaded)
        self._active_refresh_worker.failed.connect(self._on_jobs_load_failed)
        self._active_refresh_worker.finished.connect(self._on_refresh_worker_finished)
        self._active_refresh_worker.start()

    def _on_jobs_loaded(self, request_id: int, jobs, total_jobs: int, running_jobs: int) -> None:
        """Apply worker results if they match the latest request id."""
        if self._is_closing:
            return

        if request_id != self._refresh_request_id:
            return

        self._cached_total_jobs = total_jobs
        self._cached_running_job_count = running_jobs
        self._last_refresh_time = time.time()
        self._apply_jobs_snapshot(jobs, total_jobs)
        self._update_refresh_timer()

    def _on_jobs_load_failed(self, request_id: int, error: str) -> None:
        """Handle refresh failure and surface an error message."""
        if self._is_closing:
            return

        if request_id != self._refresh_request_id:
            return

        self._is_loading_more = False
        self.jobs_count_label.setText("Failed to load job cards")
        self.load_more_btn.setVisible(self._has_more_jobs)
        self.load_more_btn.setEnabled(self._has_more_jobs)
        self.load_more_btn.setText("Load More Jobs")
        InfoBar.error(
            title="Jobs Refresh Failed",
            content=error,
            position=InfoBarPosition.TOP,
            parent=self,
            duration=5000,
        )

    def _on_refresh_worker_finished(self) -> None:
        """Finalize worker state and run any queued refresh."""
        self._active_refresh_worker = None
        if self._is_closing:
            return

        if self._queued_refresh:
            queued_reset = self._queued_reset_pagination
            self._queued_refresh = False
            self._queued_reset_pagination = False
            if queued_reset:
                self._displayed_job_count = self._jobs_per_page
            self._queue_refresh(reset_pagination=False)

    def _apply_jobs_snapshot(self, jobs: list[JobSummary], total_jobs: int) -> None:
        """Update model data, empty state, and pagination controls."""
        self._pending_scroll_restore_value = self._current_scroll_value()
        self._is_loading_more = False
        self._has_more_jobs = total_jobs > len(jobs)
        self._cached_visible_job_count = len(jobs)

        self.job_model.set_jobs(jobs)
        self._update_jobs_status_text(len(jobs), total_jobs)

        if total_jobs == 0:
            self.jobs_count_label.clear()
            self.jobs_list.hide()
            self.empty_state_label.show()
            self.load_more_btn.hide()
            self.refresh_btn.hide()
            return

        self.jobs_list.show()
        self.empty_state_label.hide()
        self.refresh_btn.show()
        self.load_more_btn.setVisible(self._has_more_jobs)
        self.load_more_btn.setEnabled(self._has_more_jobs)
        self.load_more_btn.setText("Load More Jobs")

        self._restore_scroll_value_later()

    def _set_loading_state(self, message: str) -> None:
        """Show loading text while preserving the jobs panel layout."""
        self.jobs_count_label.setText(message)
        self.jobs_list.show()
        self.empty_state_label.hide()
        self.refresh_btn.show()
        if self.job_model.rowCount() == 0:
            self.load_more_btn.hide()

    def _update_jobs_status_text(self, visible_jobs: int, total_jobs: int) -> None:
        """Render the jobs status line including running/countdown info."""
        if total_jobs <= 0:
            return

        running_jobs = self._cached_running_job_count
        status = f" Showing {visible_jobs} of {total_jobs} jobs"
        if running_jobs > 0:
            status += f" • {running_jobs} running • auto-refreshing in {self.refresh_seconds_left}s"
        self.jobs_count_label.setText(status)

    def _refresh_button_width(self) -> int:
        """Compute a fixed width that fits the refresh button label."""
        metrics = QFontMetrics(self.refresh_btn.font())
        return metrics.horizontalAdvance("Refresh") + 28

    def _current_scroll_value(self) -> int:
        """Return the current vertical scroll position of the jobs list."""
        scroll_bar = self.jobs_list.verticalScrollBar()
        if scroll_bar is None:
            return 0
        return scroll_bar.value()

    def _restore_scroll_value_later(self) -> None:
        """Restore list scroll position on the next event-loop turn."""
        value = self._pending_scroll_restore_value
        if value is None:
            return
        self._pending_scroll_restore_value = None
        # Defer until the next event-loop turn so model reset/layout updates have settled.
        QTimer.singleShot(0, lambda: self._restore_scroll_value(value))

    def _restore_scroll_value(self, value: int) -> None:
        """Apply a bounded vertical scroll value to the list."""
        scroll_bar = self.jobs_list.verticalScrollBar()
        if scroll_bar is not None:
            scroll_bar.setValue(min(value, scroll_bar.maximum()))

    def _handle_card_action(self, action_name: str, job_id: str) -> None:
        """Dispatch card button actions to their handlers."""
        if action_name == "start":
            self.start_job(job_id)
            return
        if action_name == "stop":
            self.stop_job(job_id)
            return
        if action_name == "restart":
            self.restart_job(job_id)
            return
        if action_name == "review":
            job = self.job_db.get_job(job_id)
            if job is not None:
                self.open_review_for_job(job)
            return
        if action_name == "rename":
            self.rename_job(job_id)
            return
        if action_name == "export":
            self.export_job(job_id)
            return
        if action_name == "delete":
            self.delete_job(job_id)

    def closeEvent(self, event) -> None:
        """Stop timers/workers and mark the view as closing."""
        self._is_closing = True
        self._queued_refresh = False
        self._queued_reset_pagination = False
        self._shutdown_refresh_worker()
        self.refresh_timer.stop()
        self.refresh_countdown_timer.stop()
        self.running_animation_timer.stop()
        super().closeEvent(event)

    def _shutdown_refresh_worker(self) -> None:
        """Stop and clear the active refresh worker if present."""
        worker = self._active_refresh_worker
        if worker is None:
            return

        if worker.isRunning():
            worker.quit()
            worker.wait(5000)

        self._active_refresh_worker = None

    def open_review_for_job(self, job) -> None:
        """Open or focus the review window for a completed job output."""
        json_path = getattr(job, "json_path", None)
        if not json_path or not os.path.exists(json_path):
            InfoBar.error(title="Open Review Failed", content="JSON file not found for this job.", position=InfoBarPosition.TOP, parent=self.parent(), duration=5000)
            return
        job_id = getattr(job, "id", None)
        if job_id is None:
            InfoBar.error(title="Open Review Failed", content="Invalid job: missing job id.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return

        self._cleanup_invalid_review_windows()

        # Reuse existing review windows per job id, but defensively handle deleted Qt objects.
        existing = self._review_windows_by_job_id.get(job_id)
        if existing is not None:
            try:
                if not existing.isVisible():
                    self._remove_review_window(job_id)
                else:
                    if hasattr(existing, "isMinimized") and existing.isMinimized():
                        existing.showNormal()
                    existing.raise_()
                    existing.activateWindow()
                    InfoBar.info(title="Already Open", content="A review window for this job is already open.", position=InfoBarPosition.TOP, parent=self, duration=5000)
                    return
            except (RuntimeError, AttributeError):
                self._remove_review_window(job_id)
            except Exception:
                try:
                    existing.raise_()
                    existing.activateWindow()
                    InfoBar.info(title="Already Open", content="A review window for this job is already open.", position=InfoBarPosition.TOP, parent=self, duration=5000)
                    return
                except Exception:
                    self._remove_review_window(job_id)

        review_window = JobReviewWindow(json_path, image_path=getattr(job, "input_path", None),
                                       job_name=getattr(job, "name", None),
                                       main_language=getattr(job, "main_language", None) or "Unset",
                                       job_type=getattr(job, "job_type", None))
        review_window.cuda_fault_changed.connect(lambda _reason: self.job_controller._publish_cuda_fault())
        self._review_windows_by_job_id[job_id] = review_window
        self._review_windows.append(review_window)
        review_window.destroyed.connect(lambda: self._remove_review_window(job_id))
        review_window.show()

    def _remove_review_window(self, job_id: str) -> None:
        """Remove a review window reference from internal caches."""
        window = self._review_windows_by_job_id.pop(job_id, None)
        if window is not None and window in self._review_windows:
            self._review_windows.remove(window)

    def has_review_ocr(self):
        self._cleanup_invalid_review_windows()
        return any(window.is_reprocessing() for window in self._review_windows)

    def active_review_models(self) -> set[str]:
        """Return model IDs currently used by active page-reprocess workers in review windows."""
        self._cleanup_invalid_review_windows()
        models: set[str] = set()
        for window in self._review_windows:
            if hasattr(window, "active_reprocess_models"):
                models |= set(window.active_reprocess_models())
        return models

    def close_review_windows(self):
        self._cleanup_invalid_review_windows()
        for window in list(self._review_windows):
            active = window.is_reprocessing()
            if active:
                window.setEnabled(False)
            if active or window.isVisible():
                window.close()

    def _cleanup_invalid_review_windows(self) -> None:
        """Drop stale review window references to deleted Qt objects."""
        invalid_job_ids = []

        for job_id, window in self._review_windows_by_job_id.items():
            try:
                _ = window.isVisible()
            except (RuntimeError, AttributeError):
                invalid_job_ids.append(job_id)

        for job_id in invalid_job_ids:
            self._remove_review_window(job_id)

        self._review_windows = [w for w in self._review_windows if w is not None]
        try:
            self._review_windows = [w for w in self._review_windows if w.isVisible()]
        except (RuntimeError, AttributeError):
            self._review_windows = list(self._review_windows_by_job_id.values())

    def _prompt_job_name(self, initial_name: str | None = None) -> str | None:
        """Show a Fluent dialog to collect or edit a job name."""
        dlg = RenameJobDialog(initial_name=initial_name, parent=self)
        if dlg.exec():
            return dlg.job_name
        return None

    def rename_job(self, job_id: str) -> None:
        """Rename a completed job and refresh the list."""
        job = self.job_db.get_job(job_id)
        if not job:
            InfoBar.error(title="Job Not Found", content=f"Job id={job_id} not found.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        if getattr(job, "status", None) != "complete":
            InfoBar.info(title="Unavailable", content="You can only rename completed jobs.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        new_name = self._prompt_job_name(getattr(job, "name", None))
        if new_name is None:
            return
        new_name = new_name.strip()
        if not new_name:
            try:
                new_name = f"Job {datetime.now().strftime('%d.%m.%Y %H:%M:%S')}"
            except Exception:
                new_name = "Job Name [renaming failed]"
        try:
            self.job_db.update_job(job_id, {"name": new_name})
            self.force_immediate_refresh()
            InfoBar.success(title="Renamed", content="Job name updated.", position=InfoBarPosition.TOP, parent=self, duration=5000)
        except Exception as e:
            InfoBar.error(title="Rename Failed", content=str(e), position=InfoBarPosition.TOP, parent=self, duration=5000)

    def add_job(self, job_type: str, input_type: str, input_path: str, name: str | None = None, main_language: str = "Unset", double_pages: bool = False, selected_rotation: int = 0, model_id: str | None = None) -> str:
        """Create a new pending job record and return its id."""
        job_id = str(uuid.uuid4())
        default_name = f"Job {datetime.now().strftime('%d.%m.%Y %H:%M:%S')}"
        job_name = name.strip() if isinstance(name, str) else None
        if not job_name:
            job_name = default_name
        resolved_model = model_id
        if resolved_model is None:
            try:
                self.settings.reload()
            except Exception:
                pass
            if hasattr(self.settings, "get_selected_model"):
                resolved_model = self.settings.get_selected_model(job_type)
        job = Job(
            id=job_id,
            name=job_name,
            job_type=job_type,
            input_type=input_type,
            input_path=input_path,
            added_time=datetime.now().isoformat(),
            status="pending",
            start_time=None,
            end_time=None,
            error_message=None,
            json_path=None,
            main_language=main_language,
            double_pages=double_pages,
            selected_rotation=int(selected_rotation),
            model_id=resolved_model,
        )
        self.job_db.add_job(job)
        self.force_immediate_refresh(reset_pagination=True)
        return job_id

    def start_job(self, job_id: str) -> None:
        """Start a pending job and notify the user of the outcome."""
        job = self.job_db.get_job(job_id)
        if not job:
            InfoBar.error(title="Job Not Found", content=f"Job id={job_id} not found.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        try:
            self.settings.reload()
        except Exception:
            pass
        started = self.job_controller.start_job(job_id)
        self.force_immediate_refresh()
        if started:
            InfoBar.success(title="Job Started", content=f"Job '{job.name}' started.", position=InfoBarPosition.TOP, parent=self, duration=5000)
        else:
            failure = getattr(self.job_controller, "last_start_failure_reason", None)
            if failure and failure[0] == "gpu_concurrency_limit":
                InfoBar.info(
                    title="GPU Busy",
                    content=failure[1],
                    position=InfoBarPosition.TOP,
                    duration=5000,
                    parent=self,
                )
                return
            if failure and failure[0] != "concurrency_limit":
                InfoBar.warning(title=failure[0], content=failure[1], position=InfoBarPosition.TOP, duration=7000, parent=self)
                return
            try:
                self.settings.reload()
            except Exception:
                pass
            InfoBar.info(title="Maximum number of concurrent jobs reached", content=f"You can run up to {self.settings.max_concurrent_jobs} jobs at once.", position=InfoBarPosition.TOP, duration=5000, parent=self)

    def stop_job(self, job_id: str) -> None:
        """Request cancellation of a running job."""
        job = self.job_db.get_job(job_id)
        if not job:
            InfoBar.error(title="Job Not Found", content=f"Job id={job_id} not found.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        self.job_controller.stop_job(job_id)
        self.force_immediate_refresh()
        InfoBar.info(title="Requested Job Cancellation", content=f"Job '{job.name}' will be cancelled soon.", position=InfoBarPosition.TOP, parent=self, duration=5000)

    def restart_job(self, job_id: str) -> None:
        """Reset a failed/cancelled job and attempt to start it again."""
        job = self.job_db.get_job(job_id)
        if not job:
            InfoBar.error(title="Job Not Found", content=f"Job id={job_id} not found.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        if getattr(job, "status", None) not in {"cancelled", "error"}:
            InfoBar.info(title="Unavailable", content="Only cancelled or failed jobs can be restarted.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return

        accepted = self.job_controller.restart_job(job_id)
        self.force_immediate_refresh()
        if not accepted:
            current = self.job_db.get_job(job_id)
            error = ("Wait until the previous worker has exited before restarting."
                     if job_id in self.job_controller.workers else getattr(current, "error_message", None))
            InfoBar.error(title="Restart Unavailable", content=error or "Wait until the previous worker has exited before restarting.", position=InfoBarPosition.TOP, parent=self, duration=5000)
        elif self.job_db.get_job(job_id).status == "running":
            InfoBar.success(title="Job Restarted", content=f"Job '{job.name}' restarted. Previous generated results and edits were discarded.", position=InfoBarPosition.TOP, parent=self, duration=5000)
        else:
            failure = getattr(self.job_controller, "last_start_failure_reason", None)
            if failure and failure[0] not in {"concurrency_limit", "gpu_concurrency_limit"}:
                InfoBar.warning(title=failure[0], content=failure[1], position=InfoBarPosition.TOP, duration=7000, parent=self)
            else:
                InfoBar.info(title="Job Pending", content="Previous generated results and edits were discarded. Start the job when a slot is available, or enable automatic starting.", position=InfoBarPosition.TOP, duration=5000, parent=self)

    def restart_all_cancelled_jobs(self) -> None:
        """Richard's bulk action includes failed jobs, not just visible rows."""
        self._pending_scroll_restore_value = self._current_scroll_value()
        self.job_controller.restart_failed_and_cancelled_jobs()

    def _on_bulk_restart_active_changed(self, active):
        self.restart_all_btn.setEnabled(not active)

    def _on_bulk_restart_finished(self, summary):
        self.force_immediate_refresh()  # No pagination reset or old widget rebuild.
        if not summary["total"]:
            InfoBar.info(title="No restartable jobs", content="There are no cancelled or failed jobs to restart.", position=InfoBarPosition.TOP, parent=self, duration=4000)
            return
        content = (
            f"Requeued {summary['requeued']} job(s); started {summary['started']} immediately, "
            f"{summary['pending']} queued. Previous generated results and edits for requeued jobs were discarded. "
            f"{summary['blocked']} still have exiting workers; {summary['skipped']} changed or disappeared; "
            f"{summary['failed']} failed to restart. Check job errors; retry blocked jobs after their workers exit. "
            "Queued jobs follow the existing automatic-start setting, or can be started manually."
        )
        notice = InfoBar.warning if summary["failed"] or summary["blocked"] or summary["skipped"] else InfoBar.success
        notice(title="Bulk restart finished", content=content, position=InfoBarPosition.TOP, parent=self, duration=7000)

    def _confirm_delete(self, job) -> bool:
        """Ask the user to confirm job deletion."""
        box = MessageBox(
            "Confirm Deletion",
            f"Delete job with name '{job.name}' ?\nThis will move its result file, integrity metadata and processed images to the system trash.",
            self.window(),
        )
        try:
            box.yesButton.setText("Delete")
            box.cancelButton.setText("Cancel")
            place_primary_button_right(box)
        except Exception:
            pass
        return box.exec()

    def delete_job(self, job_id: str) -> None:
        """Delete a non-running job and trash related output files."""
        job = self.job_db.get_job(job_id)
        if not job:
            InfoBar.error(title="Job Not Found", content=f"Job id={job_id} not found.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        if job.status == "running" or job_id in self.job_controller.workers:
            InfoBar.error(title="Cannot Delete Active Job", content="Stop the job and wait for its worker to exit before deleting.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        if not self._confirm_delete(job):
            return
        # The confirmation dialog runs an event loop, so the scheduler may
        # have started this job while the dialog was open.
        job = self.job_db.get_job(job_id)
        if job is None or job.status == "running" or job_id in self.job_controller.workers:
            InfoBar.error(title="Job Unavailable", content="The job is active or was removed while the dialog was open.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        if getattr(job, "json_path", None):
            try:
                if os.path.exists(job.json_path):
                    move_to_trash(job.json_path)
            except Exception as e:
                InfoBar.warning(title="File Trash Error", content=f"Could not move result file to trash: {e}", position=InfoBarPosition.TOP, parent=self, duration=5000)
        try:
            _, sidecar, _ = _job_output_paths(self.settings.working_directory, job_id, job.input_path)
            if sidecar.exists():
                move_to_trash(str(sidecar))
        except Exception as e:
            InfoBar.warning(title="Integrity File Trash Error", content=f"Could not move integrity metadata to trash: {e}", position=InfoBarPosition.TOP, parent=self, duration=5000)
        try:
            images_dir = os.path.join(self.settings.working_directory, "processed_images", job_id)
            if os.path.exists(images_dir):
                move_to_trash(images_dir)
        except Exception as e:
            InfoBar.warning(title="Folder Trash Error", content=f"Could not move processed images to trash: {e}", position=InfoBarPosition.TOP, parent=self, duration=5000)
        self.job_db.delete_job(job_id)
        self.force_immediate_refresh()
        InfoBar.success(title="Job Deleted", content=f"Job '{job.name}' deleted.", position=InfoBarPosition.TOP, parent=self, duration=5000)

    def load_more_jobs(self) -> None:
        """Increase page size and request the next batch of jobs."""
        if self._is_loading_more or not self._has_more_jobs:
            return

        self._is_loading_more = True
        self.load_more_btn.setEnabled(False)
        self.load_more_btn.setText("Loading...")

        total_jobs = self._cached_total_jobs
        self._displayed_job_count = min(total_jobs, self._displayed_job_count + self._jobs_per_page)
        self.refresh_jobs()

    def export_job(self, job_id: str) -> None:
        """Export all pages from a completed job to a user-selected file."""
        job = self.job_db.get_job(job_id)
        if not job:
            InfoBar.error(title="Export Failed", content=f"Job id={job_id} not found.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        json_path = getattr(job, "json_path", None)
        if not json_path or not os.path.exists(json_path):
            InfoBar.error(title="Export Failed", content="JSON file not found for this job.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        format_result = show_format_dialog(self)
        if not format_result:
            return
        fmt, include_markers = format_result
        base_dir = str(Path.home())
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        suggested = os.path.join(base_dir, f"export_{timestamp}.{fmt}")
        path, _ = QFileDialog.getSaveFileName(self, "Export all pages", suggested, "All Files (*)")
        if not path:
            return
        pages_lines = load_and_parse_json_export_data(json_path)
        if pages_lines is None:
            InfoBar.error(title="Export failed", content="Could not load or parse JSON data", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        success, message = export_pages_data(pages_lines, path, fmt, include_markers)
        if success:
            InfoBar.success(title="Export complete", content=message, position=InfoBarPosition.TOP, parent=self, duration=5000)
        else:
            InfoBar.error(title="Export failed", content=message, position=InfoBarPosition.TOP, parent=self, duration=5000)
