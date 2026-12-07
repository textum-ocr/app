import os
import sys
import time

# disable pytorch jit to prevent source code introspection issues in nuitka builds
os.environ.setdefault('PYTORCH_JIT', '0')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
# R-19 [REVISIT]: synchronous errors aid diagnosis but may reduce throughput.
# Set before PyTorch imports, preserving explicit launcher overrides.
os.environ.setdefault('CUDA_LAUNCH_BLOCKING', '1')
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
from PySide6.QtGui import QIcon
from qfluentwidgets import FluentWindow, FluentIcon, setTheme, Theme, MessageBox
from app.views.card_style import install_frameless_window_border, place_primary_button_right
from app.views.home_view import HomeView
from app.views.job_control_view import JobControlView
from app.views.migration_dialog import run_legacy_migration_if_needed
from app.views.model_hub_view import ModelHubView
from app.views.settings_view import SettingsView
from app.utils.resource_path import get_resource_path
from app.utils.ui_fonts import configure_platform_fonts
import logging
from logging.handlers import RotatingFileHandler
from app.controller.job import JobController
from app.controller.model_downloader import ModelHubController
from app.controller.update_controller import UpdateController
from app.utils.log_context import JobIdFilter
from app.models.settings import Settings
from app.models.job_db import JobDB


class MainWindow(FluentWindow):
    _SHUTDOWN_GRACE_MS = 3000

    def __init__(
        self,
        job_controller: JobController,
        settings: Settings,
        model_hub_controller: ModelHubController | None = None,
        update_controller: UpdateController | None = None,
    ):
        super().__init__()
        self.job_controller = job_controller
        self.model_hub_controller = model_hub_controller
        self.update_controller = update_controller
        self.job_db = JobDB(settings)
        self.job_control_view = None
        self._shutdown_timer = QTimer(self)
        self._shutdown_timer.setInterval(100)
        self._shutdown_timer.timeout.connect(self._finish_shutdown)
        self._shutdown_requested = False
        self._shutdown_deadline: float | None = None
        install_frameless_window_border(self)

    def active_model_ids(self) -> set[str]:
        """Return model IDs currently used by running jobs or active review reruns."""
        models = set(self.job_controller.active_model_ids())
        if self.job_control_view is not None and hasattr(self.job_control_view, "active_review_models"):
            models |= set(self.job_control_view.active_review_models())
        return models

    def _has_active_ocr(self):
        return bool(self.job_controller.workers) or (
            self.job_control_view is not None and self.job_control_view.has_review_ocr()
        )

    def _has_active_downloads(self):
        return (
            self.model_hub_controller is not None
            and self.model_hub_controller.has_active_downloads()
        )

    def _has_active_background_work(self):
        return self._has_active_ocr() or self._has_active_downloads()

    def _force_exit_process(self):
        logging.getLogger("main").warning(
            "Background workers did not exit within %.1fs, forcing process exit.",
            self._SHUTDOWN_GRACE_MS / 1000.0,
        )
        logging.shutdown()
        os._exit(0)

    def _finish_shutdown(self):
        if not self._has_active_background_work():
            self._shutdown_timer.stop()
            self.close()
            return
        if self._shutdown_deadline is not None and time.monotonic() >= self._shutdown_deadline:
            self._shutdown_timer.stop()
            self._force_exit_process()

    def closeEvent(self, event):
        if not self._shutdown_requested:
            has_ocr = self._has_active_ocr()
            has_downloads = self._has_active_downloads()
            if has_ocr or has_downloads:
                if has_ocr and has_downloads:
                    prompt = (
                        "Cancel running recognition jobs and model downloads, then exit Textum? "
                        "Running jobs will be marked cancelled and partial downloads can be resumed next time."
                    )
                    yes_text = "Cancel all and exit"
                elif has_downloads:
                    prompt = "Cancel active model download(s) and exit Textum? Partial downloads can be resumed next time."
                    yes_text = "Cancel downloads and exit"
                else:
                    prompt = "Cancel running recognition jobs and exit Textum? Running jobs will be marked cancelled."
                    yes_text = "Cancel OCR and exit"
                box = MessageBox("Confirm App Exit", prompt, self)
                box.yesButton.setText(yes_text)
                box.cancelButton.setText("Don't exit")
                place_primary_button_right(box)
                box.cancelButton.setFocus()
                if not box.exec():
                    event.ignore()
                    return
            self._shutdown_requested = True
            if self.update_controller is not None:
                self.update_controller.shutdown()
            self.job_controller.begin_shutdown()
            if self.model_hub_controller is not None:
                self.model_hub_controller.cancel_all_downloads()
            if self.job_control_view is not None:
                self.job_control_view.close_review_windows()
        if self._has_active_background_work():
            event.ignore()
            self.setEnabled(False)
            self.setWindowTitle("Textum - Stopping...")
            if self._shutdown_deadline is None:
                self._shutdown_deadline = time.monotonic() + (self._SHUTDOWN_GRACE_MS / 1000.0)
            if not self._shutdown_timer.isActive():
                self._shutdown_timer.start()
            return
        super().closeEvent(event)

if __name__ == "__main__":
    # configure stdout logging early so pre-Settings startup events (such as data migration) are logged
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    formatter = logging.Formatter('[%(asctime)s] [%(job_scope)s] %(name)s %(levelname)s: %(message)s')
    has_stdout = any(
        isinstance(h, logging.StreamHandler) and getattr(h, 'stream', None) is sys.stdout
        for h in root_logger.handlers
    )
    if not has_stdout:
        stdout_handler = logging.StreamHandler(sys.stdout)
        stdout_handler.setFormatter(formatter)
        stdout_handler.addFilter(JobIdFilter())
        root_logger.addHandler(stdout_handler)

    app = QApplication(sys.argv)
    app.setApplicationName("Textum")
    app.setApplicationDisplayName("Textum")
    app.setOrganizationName("Textum")
    app.setDesktopFileName("textum")
    app.setWindowIcon(QIcon(get_resource_path("resources/branding/textum-T-icon.png")))
    configure_platform_fonts(app)
    # Force light theme to match Textum's light UI palette and custom card styling.
    setTheme(Theme.LIGHT)

    # Prompt and migrate legacy ~/.cache/textum-data on Linux/macOS before initializing Settings.
    migration_ok, _migration_err = run_legacy_migration_if_needed()
    if not migration_ok:
        sys.exit(1)

    # initialize settings early to know working directory for logging
    settings = Settings()

    # configure file logging in working dir and apply debug_logging level
    try:
        os.makedirs(settings.working_directory, exist_ok=True)
    except Exception:
        pass

    root_logger.setLevel(logging.DEBUG if settings.debug_logging else logging.INFO)

    # rotating file handler (5 MB per file, keep 3 backups)
    log_path = os.path.join(settings.working_directory, 'log.txt')
    has_file = any(
        isinstance(h, logging.FileHandler) and getattr(h, 'baseFilename', None) == os.path.abspath(log_path)
        for h in root_logger.handlers
    )
    if not has_file:
        file_handler = RotatingFileHandler(log_path, maxBytes=5 * 1024 * 1024, backupCount=3)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(JobIdFilter())
        root_logger.addHandler(file_handler)

    logging.getLogger("main").info(f"===== NEW APP RUN =====")
    logging.getLogger("main").info(f"settings: {vars(settings)}")
    logging.getLogger("main").info(f"logging initialized (stdout, file: {log_path})")

    # maybe future feature app zoom?
    # allow: 14,16,18,?20 dropdown in settings with apply button. NOTETEXT: Changes will apply on application restart.
    """
    app.setStyleSheet(
    QWidget, QLabel, QFrame, SettingCard, QPushButton,
    SwitchButton, ComboBox, ToolButton, DropDownPushButton,
    RoundMenu, Action, SwitchButton, MessageBox { font-size: YYYYpx; }
    )
    """

    # create interfaces and controller
    job_controller = JobController(settings)
    model_hub_controller = ModelHubController(settings=settings)
    update_controller = UpdateController(settings=settings)
    window = MainWindow(
        job_controller,
        settings,
        model_hub_controller=model_hub_controller,
        update_controller=update_controller,
    )
    model_hub_controller.set_active_models_provider(window.active_model_ids)
    window.setWindowTitle("Textum")
    window.setWindowIcon(QIcon(get_resource_path("resources/branding/textum-T-icon.png")))
    window.setMinimumHeight(700)
    window.setMinimumWidth(1000)
    screen = app.primaryScreen()
    if screen is not None:
        avail = screen.availableGeometry()
        target_w = min(1200, max(1000, avail.width() - 40))
        target_h = min(800, max(700, avail.height() - 40))
        window.resize(target_w, target_h)
    else:
        window.resize(1200, 800)
    
    # sidebar width
    window.navigationInterface.setExpandWidth(250)
    window.navigationInterface.setCollapsible(False)

    job_control_view = JobControlView(job_controller=job_controller)
    window.job_control_view = job_control_view
    model_hub_view = ModelHubView(model_hub_controller=model_hub_controller, settings=settings)
    settings_view: SettingsView | None = None
    home_view = HomeView(
        job_control_view=job_control_view,
        job_controller=job_controller,
        model_hub_controller=model_hub_controller,
        open_model_hub=lambda: window.switchTo(model_hub_view),
        on_update_checks_disabled=lambda: settings_view.sync_update_check_switch() if settings_view is not None else None,
    )
    settings_view = SettingsView(
        update_controller=update_controller,
        on_update_checks_toggled=lambda enabled: (
            update_controller.check_on_startup() if enabled else home_view.hide_update_notice()
        ),
    )
    update_controller.update_available.connect(home_view.show_update_notice)
    update_controller.manual_update_available.connect(
        lambda release: home_view.show_update_notice(release, force=True)
    )

    window.addSubInterface(home_view, FluentIcon.HOME, "Home")
    window.addSubInterface(job_control_view, FluentIcon.APPLICATION, "Job Control")
    window.addSubInterface(model_hub_view, FluentIcon.CLOUD_DOWNLOAD, "Model Hub")
    window.addSubInterface(settings_view, FluentIcon.SETTING, "Settings")

    window.show()
    QTimer.singleShot(1500, update_controller.check_on_startup)
    sys.exit(app.exec())
