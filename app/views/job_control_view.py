from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QFileDialog, QDialog, QSizePolicy
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QIcon
from qfluentwidgets import (
    FluentIcon,
    PushButton,
    InfoBar,
    InfoBarPosition,
    CardWidget,
    ScrollArea,
    IndeterminateProgressBar,
    PrimaryPushButton,
    MessageBox,
    LineEdit,
    StrongBodyLabel,
    BodyLabel,
)
from app.models.job_db import Job, JobDB
from app.models.settings import Settings
import uuid
from datetime import datetime
import logging
import time
from app.views.review import JobReviewWindow
from app.utils.resource_path import get_resource_path
import os
from pathlib import Path
from app.views.export_dialog import show_format_dialog
from app.controller.export import load_and_parse_json_export_data, export_pages_data
import shutil
import subprocess
import importlib

# prefer system trash via send2trash; fallback to gio trash; finally hard delete as last resort
def move_to_trash(path: str) -> None:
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

class JobCardWidget(CardWidget):
    def __init__(self, job, parent=None) -> None:
        super().__init__(parent)
        self.job = job
        self.setStyleSheet("background-color: transparent;")
        
        # allow card to expand based on content instead of fixed height
        self.setMinimumHeight(180)
        self.setMinimumWidth(400)
        # Main layout for card content
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(0)  # No extra space between columns

        # Info section
        info_layout = QVBoxLayout()
        info_layout.setSpacing(2)
        # name first if available
        job_name = getattr(job, 'name', "Could not load job name")
        name_label = StrongBodyLabel(f"Name: {job_name}", self)
        name_label.setToolTip(f"internal job id: {job.id}")
        name_label.setStyleSheet("QToolTip { background-color: #fffde7; color: black; border: 1px solid #ccc; }")
        info_layout.addWidget(name_label)
        info_layout.addWidget(BodyLabel(f"Job Type: {getattr(job, 'job_type', 'N/A') or 'N/A'}"))
        info_layout.addWidget(BodyLabel(f"Input type: {getattr(job, 'input_type', 'N/A') or 'N/A'}"))
        input_path = getattr(job, 'input_path', 'N/A') or 'N/A'
        input_path_label = BodyLabel(f"Input path: {input_path}")
        input_path_label.setWordWrap(True)
        # Make the path label take full available width and allow wrapping
        size_policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        input_path_label.setSizePolicy(size_policy)
        # Add tooltip to show full path on hover
        if len(input_path) > 50:  # Only add tooltip for long paths
            input_path_label.setToolTip(input_path)
        info_layout.addWidget(input_path_label)
        info_layout.addWidget(BodyLabel(f"Status: {getattr(job, 'status', 'N/A') or 'N/A'}"))
        info_layout.addWidget(BodyLabel(f"Selected main language: {getattr(job, 'main_language', 'N/A') or 'N/A'}"))
        info_layout.addWidget(BodyLabel(f"Added: {self._format_time(getattr(job, 'added_time', None))}"))
        info_layout.addWidget(BodyLabel(f"Started: {self._format_time(getattr(job, 'start_time', None))}"))
        info_layout.addWidget(BodyLabel(f"Ended: {self._format_time(getattr(job, 'end_time', None))}"))
        error_msg = getattr(job, 'error_message', None)
        if error_msg:
            error_label = BodyLabel(f"Error: {error_msg.strip()}")
            error_label.setWordWrap(True)
            # Make the error label take full available width and allow wrapping
            size_policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            error_label.setSizePolicy(size_policy)
            # Add tooltip to show full error on hover
            if len(error_msg) > 50:
                error_label.setToolTip(error_msg.strip())
            info_layout.addWidget(error_label)
        info_layout.addStretch()
        # add progress bar if running
        if job.status == "running":
            progress = IndeterminateProgressBar(self)
            progress.setFixedHeight(8)
            info_layout.addWidget(progress)
        layout.addLayout(info_layout, stretch=6)

        # Button section
        self.button_layout = QVBoxLayout()
        self.button_layout.setSpacing(5)
        self.button_layout.setContentsMargins(0, 0, 0, 0)

        if job.status == "pending":
            self.start_btn = PushButton("Start", self)
            self.start_btn.setIcon(FluentIcon.PLAY)
            self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self.button_layout.addWidget(self.start_btn)
        elif job.status == "running":
            self.stop_btn = PushButton("Stop", self)
            self.stop_btn.setIcon(FluentIcon.CLOSE)
            self.stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self.button_layout.addWidget(self.stop_btn)
        elif job.status in {"cancelled", "error"}:
            self.restart_btn = PushButton("Restart", self)
            self.restart_btn.setIcon(FluentIcon.SYNC)
            self.restart_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self.button_layout.addWidget(self.restart_btn)
        
        if job.status == "complete":
            self.review_btn = PushButton("Review", self)
            self.review_btn.setIcon(FluentIcon.VIEW)
            self.review_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self.button_layout.addWidget(self.review_btn)
            self.review_btn.clicked.connect(self.open_review_window)

            self.rename_btn = PushButton("Rename", self)
            self.rename_btn.setIcon(FluentIcon.EDIT)
            self.rename_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self.button_layout.addWidget(self.rename_btn)

            self.export_btn = PushButton("Export", self)
            self.export_btn.setIcon(FluentIcon.DOWNLOAD)
            self.export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self.button_layout.addWidget(self.export_btn)

        self.delete_btn = PushButton("Delete", self)
        self.delete_btn.setIcon(FluentIcon.DELETE)
        self.delete_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.button_layout.addWidget(self.delete_btn)

        self.button_layout.addStretch()
        layout.addLayout(self.button_layout, stretch=1)

    def _format_time(self, timestamp: str | None) -> str:
        # convert iso string to human readable time, fallback to original if parsing fails
        if not timestamp:
            return 'N/A'
        try:
            return datetime.fromisoformat(timestamp).strftime('%Y-%m-%d %H:%M:%S')
        except Exception:
            return timestamp

    def open_review_window(self) -> None:
        # find the JobControlView parent and delegate to it
        parent_view = self.parent()
        while parent_view and not hasattr(parent_view, 'open_review_for_job'):
            parent_view = parent_view.parent()
        parent_view.open_review_for_job(self.job)

class JobControlView(QWidget):
    def __init__(self, job_controller=None) -> None:
        super().__init__()
        self.setObjectName("jobControl")
        self.setStyleSheet("#jobControl { background-color: transparent; }")
        self.settings = Settings()
        self.job_db = JobDB(self.settings)
        self.job_controller = job_controller
        self.workers = {}  # job_id: JobWorker
        self.logger = logging.getLogger("JobControlView")
        self._review_windows = []
        self._review_windows_by_job_id = {}
        self._job_widgets = {}  # job_id: widget
        self._last_refresh_time = 0
        # pagination state
        self._current_offset = 0
        self._jobs_per_page = 10
        self._has_more_jobs = True
        self._is_loading_more = False
        self._displayed_job_count = 10  # Track how many jobs are currently displayed
        # Layout
        layout = QVBoxLayout(self)
        # Job list area
        self.scroll_area = ScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.job_list_widget = QWidget()
        self.job_list_widget.setStyleSheet("background-color: transparent;")
        self.job_list_layout = QVBoxLayout(self.job_list_widget)
        self.job_list_layout.setAlignment(Qt.AlignTop)
        
        self.scroll_area.setWidget(self.job_list_widget)
        self.scroll_area.setStyleSheet("""
            QScrollArea {
                background-color: transparent;
                border: none;
            }
            QScrollArea > QWidget > QWidget {
                background-color: transparent;
            }
            QScrollArea QScrollBar:vertical {
                background-color: transparent;
            }
            QScrollArea QScrollBar:horizontal {
                background-color: transparent;
            }
        """)
        layout.addWidget(self.scroll_area)
        layout.setStretchFactor(self.scroll_area, 1)
        
        # Load more button (initially hidden) - add to the job list layout, not the main layout
        self.load_more_btn = PrimaryPushButton(FluentIcon.ADD, "Load More Jobs", self)
        self.load_more_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.load_more_btn.clicked.connect(self.load_more_jobs)
        self.load_more_btn.setFixedHeight(32)
        self.load_more_btn.hide()  # Initially hidden until we have more jobs
        
        # Manual refresh button
        self.refresh_interval = 10
        self.refresh_seconds_left = self.refresh_interval
        self.refresh_btn = PushButton(f"Refresh ({self.refresh_seconds_left}s)", self)
        self.refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refresh_btn.clicked.connect(self.refresh_jobs_and_reset_timer)
        layout.addWidget(self.refresh_btn)
        # Refresh timer - only start when needed
        self.refresh_timer = QTimer(self)
        self.refresh_timer.timeout.connect(self._on_refresh_timer)
        # Countdown timer for button text
        self.refresh_countdown_timer = QTimer(self)
        self.refresh_countdown_timer.timeout.connect(self.update_refresh_button_text)
        self.refresh_countdown_timer.start(1000)
        # track if we need active refreshing
        self._needs_active_refresh = False
        # Initial load
        self.refresh_jobs()
        # start refresh timer if needed
        self._update_refresh_timer()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # Reset view state when re-entering to ensure we start with first 10 jobs
        self.reset_view_state()
        # only refresh if we haven't refreshed recently or if jobs are running
        if self._should_refresh_on_show():
            self.refresh_jobs()
        self._update_refresh_timer()

    def refresh_jobs_and_reset_timer(self) -> None:
        self.reset_view_state()
        self.refresh_jobs()
        self.refresh_seconds_left = self.refresh_interval
        self.update_refresh_button_text()
        self._update_refresh_timer()

    def update_refresh_button_text(self) -> None:
        if not self._needs_active_refresh:
            # no countdown when no jobs are running
            self.refresh_btn.setText("Refresh")
            return
            
        if self.refresh_seconds_left > 0:
            self.refresh_seconds_left -= 1
        else:
            self.refresh_seconds_left = self.refresh_interval
        self.refresh_btn.setText(f"Refresh ({self.refresh_seconds_left}s)")
    
    def _on_refresh_timer(self) -> None:
        """called by refresh timer"""
        self.refresh_jobs()
        self.refresh_seconds_left = self.refresh_interval
        self._update_refresh_timer()
    
    def _should_refresh_on_show(self) -> bool:
        """determine if we should refresh when tab is shown"""
        # refresh if cache was explicitly invalidated (last_refresh_time reset to 0)
        if self._last_refresh_time == 0:
            return True
        # refresh if we haven't refreshed in the last 2 seconds (catches recent job starts)
        time_since_refresh = time.time() - self._last_refresh_time
        if time_since_refresh > 2:
            return True
        # check if any jobs are running - if so, data might be stale
        return any(getattr(job, 'status', '') == 'running' for job in self.job_db.list_jobs())
    
    def _update_refresh_timer(self) -> None:
        """start/stop refresh timer based on whether we have running jobs"""
        has_running_jobs = any(getattr(job, 'status', '') == 'running' for job in self.job_db.list_jobs())
        
        if has_running_jobs and not self.refresh_timer.isActive():
            # start timer when jobs are running
            self.refresh_timer.start(self.refresh_interval * 1000)
            self._needs_active_refresh = True
            self.refresh_seconds_left = self.refresh_interval
            self.update_refresh_button_text()
        elif not has_running_jobs and self.refresh_timer.isActive():
            # stop timer when no jobs are running
            self.refresh_timer.stop()
            self._needs_active_refresh = False
            self.update_refresh_button_text()

    def force_immediate_refresh(self) -> None:
        """force an immediate refresh - used when job states change"""
        self.refresh_jobs(reset_pagination=True)
        self._update_refresh_timer()
        
    def reset_view_state(self) -> None:
        """reset view state to force fresh database query on next refresh"""
        self._last_refresh_time = 0
        self._current_offset = 0
        self._displayed_job_count = 10
        self._has_more_jobs = True

    def refresh_jobs(self, reset_pagination: bool = False) -> None:
        # On refresh, load the same number of jobs that are currently displayed
        # but from the beginning to show the latest jobs
        self._current_offset = 0
        self._clear_job_widgets()

        jobs = self.job_db.list_jobs(limit=self._displayed_job_count, offset=self._current_offset)
        self._last_refresh_time = time.time()

        # check if there are more jobs available
        total_jobs = self.job_db.count_jobs()
        self._has_more_jobs = len(jobs) == self._displayed_job_count and total_jobs > self._displayed_job_count

        # always rebuild the UI - no complex cache comparison needed
        self._clear_job_widgets()

        if not jobs:
            self._show_no_jobs_message()
            return

        # create widgets for all jobs
        for job in jobs:
            card = self._create_job_widget(job)
            self._job_widgets[job.id] = card
            self.job_list_layout.addWidget(card)

        # add load more button at the end of the list
        self.job_list_layout.addWidget(self.load_more_btn, alignment=Qt.AlignCenter)

        # show/hide load more button
        if self._has_more_jobs:
            self.load_more_btn.show()
        else:
            self.load_more_btn.hide()

        self.job_list_layout.addStretch()
        
    
    def _clear_job_widgets(self) -> None:
        """efficiently clear all job widgets"""
        while self.job_list_layout.count():
            item = self.job_list_layout.takeAt(0)
            widget = item.widget()
            if widget and widget != self.load_more_btn:
                widget.deleteLater()
        self._job_widgets.clear()
    
    def _show_no_jobs_message(self) -> None:
        """show the no jobs message"""
        info_label = BodyLabel("No jobs have been created yet. To create a new job, go to the Home tab.", self)
        info_label.setAlignment(Qt.AlignCenter)
        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.addStretch()
        container_layout.addWidget(info_label)
        container_layout.addStretch()
        self.job_list_layout.addWidget(container)
    
    def _create_job_widget(self, job):
        """create a job widget with all connections"""
        card = JobCardWidget(job)
        # connect buttons
        if hasattr(card, 'start_btn'):
            card.start_btn.clicked.connect(lambda _, jid=job.id: self.start_job(jid))
        if hasattr(card, 'stop_btn'):
            card.stop_btn.clicked.connect(lambda _, jid=job.id: self.stop_job(jid))
        if hasattr(card, 'restart_btn'):
            card.restart_btn.clicked.connect(lambda _, jid=job.id: self.restart_job(jid))
        if hasattr(card, 'delete_btn'):
            card.delete_btn.clicked.connect(lambda _, jid=job.id: self.delete_job(jid))
        if hasattr(card, 'export_btn'):
            card.export_btn.clicked.connect(lambda _, jid=job.id: self.export_job(jid))
        if hasattr(card, 'rename_btn'):
            card.rename_btn.clicked.connect(lambda _, jid=job.id: self.rename_job(jid))
        return card

    def closeEvent(self, event) -> None:
        """cleanup timers and widgets when view is closed"""
        self.refresh_timer.stop()
        self.refresh_countdown_timer.stop()
        self._clear_job_widgets()
        super().closeEvent(event)

    def open_review_for_job(self, job) -> None:
        """open or focus a review window for the given job, preventing duplicates"""
        json_path = getattr(job, 'json_path', None)
        if not json_path or not os.path.exists(json_path):
            InfoBar.error(title="Open Review Failed", content="JSON file not found for this job.", position=InfoBarPosition.TOP, parent=self.parent(), duration=5000)
            return
        job_id = getattr(job, 'id', None)
        if job_id is None:
            InfoBar.error(title="Open Review Failed", content="Invalid job: missing job id.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        
        # Clean up any invalid windows before checking
        self._cleanup_invalid_review_windows()
        
        existing = self._review_windows_by_job_id.get(job_id)
        if existing is not None:
            # Check if window is still valid before trying to use it
            try:
                if not existing.isVisible():
                    # Window exists but is not visible, probably was closed improperly
                    self._remove_review_window(job_id)
                else:
                    if hasattr(existing, 'isMinimized') and existing.isMinimized():
                        existing.showNormal()
                    existing.raise_()
                    existing.activateWindow()
                    InfoBar.info(title="Already Open", content="A review window for this job is already open.", position=InfoBarPosition.TOP, parent=self, duration=5000)
                    return
            except (RuntimeError, AttributeError):
                # Window object is invalid (deleted), remove it from tracking
                self._remove_review_window(job_id)
            except Exception:
                # Other exception, try to bring window to front
                try:
                    existing.raise_()
                    existing.activateWindow()
                    InfoBar.info(title="Already Open", content="A review window for this job is already open.", position=InfoBarPosition.TOP, parent=self, duration=5000)
                    return
                except:
                    # Window is definitely invalid, remove it
                    self._remove_review_window(job_id)
        
        # Create new review window
        review_window = JobReviewWindow(json_path, image_path=getattr(job, 'input_path', None), job_name=getattr(job, 'name', None))
        self._review_windows_by_job_id[job_id] = review_window
        self._review_windows.append(review_window)
        
        # Set up cleanup when window is destroyed
        review_window.destroyed.connect(lambda: self._remove_review_window(job_id))
        
        review_window.show()

    def _remove_review_window(self, job_id: str) -> None:
        """Remove a review window from tracking structures"""
        # Remove from dictionary
        window = self._review_windows_by_job_id.pop(job_id, None)
        
        # Remove from list
        if window is not None and window in self._review_windows:
            self._review_windows.remove(window)

    def _cleanup_invalid_review_windows(self) -> None:
        """Clean up any invalid/deleted review windows from tracking structures"""
        # Check all tracked windows and remove invalid ones
        invalid_job_ids = []
        
        for job_id, window in self._review_windows_by_job_id.items():
            try:
                # Try to access a property to check if window is still valid
                _ = window.isVisible()
            except (RuntimeError, AttributeError):
                # Window object is invalid (deleted)
                invalid_job_ids.append(job_id)
        
        # Remove invalid windows
        for job_id in invalid_job_ids:
            self._remove_review_window(job_id)
        
        # Also clean up the list to remove any None or invalid entries
        self._review_windows = [w for w in self._review_windows if w is not None]
        try:
            # Additional check for windows that might be deleted but still in list
            self._review_windows = [w for w in self._review_windows if w.isVisible()]
        except (RuntimeError, AttributeError):
            # If any window in the list is invalid, rebuild the list from dictionary
            self._review_windows = list(self._review_windows_by_job_id.values())

    def _prompt_job_name(self, initial_name: str | None = None) -> str | None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Rename Job")
        dlg.setWindowIcon(QIcon(get_resource_path("resources/branding/textum-T-icon.png")))
        dlg.setMinimumWidth(400)
        dlg.setMinimumHeight(100)
        dlg.setStyleSheet("#jobNameDialog { background-color: transparent; }")
        v = QVBoxLayout(dlg)
        label = BodyLabel("Enter a new job name")
        v.addWidget(label)
        edit = LineEdit(dlg)
        placeholder = f"Job {datetime.now().strftime('%d.%m.%Y %H:%M:%S')}"
        edit.setPlaceholderText(placeholder)
        if initial_name:
            edit.setText(initial_name)
        v.addWidget(edit)
        row = QHBoxLayout()
        ok = PrimaryPushButton("Use this Name", dlg)
        cancel = PushButton("Cancel", dlg)
        row.addStretch()
        row.addWidget(cancel)
        row.addWidget(ok)
        v.addLayout(row)
        ok.clicked.connect(dlg.accept)
        cancel.clicked.connect(dlg.reject)
        if dlg.exec():
            return edit.text()
        return None

    def rename_job(self, job_id: str) -> None:
        job = self.job_db.get_job(job_id)
        if not job:
            InfoBar.error(title="Job Not Found", content=f"Job id={job_id} not found.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        if getattr(job, 'status', None) != 'complete':
            InfoBar.info(title="Unavailable", content="You can only rename completed jobs.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        new_name = self._prompt_job_name(getattr(job, 'name', None))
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

    def add_job(self, job_type: str, input_type: str, input_path: str, name: str | None = None, main_language: str = "Unset", double_pages: bool = False, selected_rotation: int = 0) -> str:
        job_id = str(uuid.uuid4())
        default_name = f"Job {datetime.now().strftime('%d.%m.%Y %H:%M:%S')}"
        job_name = name.strip() if isinstance(name, str) else None
        if not job_name:
            job_name = default_name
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
        )
        self.job_db.add_job(job)
        self.force_immediate_refresh()  # This will reset pagination and show the new job
        return job_id

    def start_job(self, job_id: str) -> None:
        job = self.job_db.get_job(job_id)
        if not job:
            InfoBar.error(title="Job Not Found", content=f"Job id={job_id} not found.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        # enforce limit via controller and inform user
        # ensure we read latest saved settings before messaging
        try:
            self.settings.reload()
        except Exception:
            pass
        started = self.job_controller.start_job(job_id)
        self.force_immediate_refresh()
        if started:
            InfoBar.success(title="Job Started", content=f"Job '{job.name}' started.", position=InfoBarPosition.TOP, parent=self, duration=5000)
        else:
            try:
                # reload again to reflect any concurrent changes
                self.settings.reload()
            except Exception:
                pass
            InfoBar.info(title="Maximum number of concurrent jobs reached", content=f"You can run up to {self.settings.max_concurrent_jobs} jobs at once.", position=InfoBarPosition.TOP, duration=5000, parent=self)

    def stop_job(self, job_id: str) -> None:
        job = self.job_db.get_job(job_id)
        if not job:
            InfoBar.error(title="Job Not Found", content=f"Job id={job_id} not found.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        # actually stop the worker via job_controller
        self.job_controller.stop_job(job_id)
        self.force_immediate_refresh()
        InfoBar.info(title="Requested Job Cancellation", content=f"Job '{job.name}' will be cancelled soon.", position=InfoBarPosition.TOP, parent=self, duration=5000)

    def restart_job(self, job_id: str) -> None:
        job = self.job_db.get_job(job_id)
        if not job:
            InfoBar.error(title="Job Not Found", content=f"Job id={job_id} not found.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        if getattr(job, 'status', None) not in {"cancelled", "error"}:
            InfoBar.info(title="Unavailable", content="Only cancelled or failed jobs can be restarted.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return

        try:
            if getattr(job, 'json_path', None) and os.path.exists(job.json_path):
                move_to_trash(job.json_path)
        except Exception:
            pass

        try:
            images_dir = os.path.join(self.settings.working_directory, "processed_images", job_id)
            if os.path.exists(images_dir):
                move_to_trash(images_dir)
        except Exception:
            pass

        self.job_db.update_job(job_id, {
            "status": "pending",
            "start_time": None,
            "end_time": None,
            "error_message": None,
            "json_path": None,
        })

        started = self.job_controller.start_job(job_id)
        self.force_immediate_refresh()
        if started:
            InfoBar.success(title="Job Restarted", content=f"Job '{job.name}' restarted.", position=InfoBarPosition.TOP, parent=self, duration=5000)
        else:
            InfoBar.info(title="Maximum number of concurrent jobs reached", content="Job was reset and is now pending. Start it when a slot is available.", position=InfoBarPosition.TOP, duration=5000, parent=self)

    def _confirm_delete(self, job) -> bool:
        box = MessageBox("Confirm Deletion", f"Delete job with name '{job.name}' ?\nThis will move its result file and processed images to the system trash.", self)
        try:
            box.yesButton.setText("Delete")
            box.cancelButton.setText("Cancel")
        except Exception:
            pass
        return box.exec()

    def delete_job(self, job_id: str) -> None:
        job = self.job_db.get_job(job_id)
        if not job:
            InfoBar.error(title="Job Not Found", content=f"Job id={job_id} not found.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        if job.status == "running":
            InfoBar.error(title="Cannot Delete Running Job", content="Stop the job before deleting.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        if not self._confirm_delete(job):
            return
        # move json file to system trash if exists
        if getattr(job, 'json_path', None):
            try:
                if os.path.exists(job.json_path):
                    move_to_trash(job.json_path)
            except Exception as e:
                InfoBar.warning(title="File Trash Error", content=f"Could not move result file to trash: {e}", position=InfoBarPosition.TOP, parent=self, duration=5000)
        # move processed_images subdir to system trash if exists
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
        """load all remaining jobs when the load more button is clicked"""
        if self._is_loading_more or not self._has_more_jobs:
            return

        self._is_loading_more = True
        self.load_more_btn.setText("Loading all...")
        self.load_more_btn.setEnabled(False)

        # load all remaining jobs in one click
        old_displayed_count = self._displayed_job_count
        total_jobs = self.job_db.count_jobs()
        remaining_jobs = max(0, total_jobs - old_displayed_count)
        self._displayed_job_count = total_jobs
        additional_jobs = self.job_db.list_jobs(limit=remaining_jobs, offset=old_displayed_count)

        # create widgets for new jobs (insert before the load more button)
        load_more_btn_index = self.job_list_layout.indexOf(self.load_more_btn)
        for job in additional_jobs:
            card = self._create_job_widget(job)
            self._job_widgets[job.id] = card
            self.job_list_layout.insertWidget(load_more_btn_index, card)
            load_more_btn_index += 1  # increment to insert next card after this one

        # check if there are more jobs
        self._has_more_jobs = total_jobs > self._displayed_job_count

        # update button state
        if self._has_more_jobs:
            self.load_more_btn.setText("Load More Jobs")
            self.load_more_btn.setEnabled(True)
        else:
            self.load_more_btn.hide()

        self._is_loading_more = False

    def _handle_item_clicked(self, item) -> None:
        pass 


    def export_job(self, job_id: str) -> None:
        job = self.job_db.get_job(job_id)
        if not job:
            InfoBar.error(title="Export Failed", content=f"Job id={job_id} not found.", position=InfoBarPosition.TOP, parent=self, duration=5000)
            return
        json_path = getattr(job, 'json_path', None)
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
