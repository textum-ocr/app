import os
# disable pytorch jit to prevent source code introspection issues in nuitka builds
os.environ.setdefault('PYTORCH_JIT', '0')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
# ultralytics module crashes if connectivity is bad
os.environ.setdefault("YOLO_OFFLINE", "true")
# R-19 [REVISIT]: synchronous errors aid diagnosis but may reduce throughput.
# Set before Ultralytics/PyTorch imports; preserve explicit launcher overrides.
os.environ.setdefault('CUDA_LAUNCH_BLOCKING', '1')
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
from ultralytics import settings as yolo_settings
yolo_settings.update({"sync": False})

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QIcon
from qfluentwidgets import FluentWindow, FluentIcon, setTheme, Theme, MessageBox
from app.views.home_view import HomeView
from app.views.job_control_view import JobControlView
from app.views.settings_view import SettingsView
from app.utils.resource_path import get_resource_path
import sys
import logging
from logging.handlers import RotatingFileHandler
from app.controller.job import JobController
from app.utils.log_context import JobIdFilter
from app.models.settings import Settings
from app.models.job_db import JobDB


class MainWindow(FluentWindow):
    def __init__(self, job_controller: JobController, settings: Settings):
        super().__init__()
        self.job_controller = job_controller
        self.job_db = JobDB(settings)

    def closeEvent(self, event):
        any_running = False
        try:
            jobs = self.job_db.list_jobs()
            any_running = any(getattr(j, 'status', None) == 'running' for j in jobs)
        except Exception:
            pass
        if not any_running:
            try:
                if getattr(self.job_controller, 'workers', {}):
                    any_running = True
            except Exception:
                pass

        if any_running:
            box = MessageBox(
                "Confirm App Exit ?",
                "There are still jobs running, they will be forced to stop if you exit now.",
                self,
            )
            box.yesButton.setText("EXIT APP AND KILL ALL RUNNING JOBS")
            box.cancelButton.setText("Don't exit")
            box.cancelButton.setFocus()

            if not box.exec():
                event.ignore()
                return

            try:
                # request stop for all running jobs
                for job in self.job_db.list_jobs():
                    try:
                        if getattr(job, 'status', None) == 'running':
                            self.job_controller.stop_job(job.id)
                    except Exception:
                        pass
                # ensure any leftover workers are also stopped
                for jid in list(getattr(self.job_controller, 'workers', {}).keys()):
                    try:
                        self.job_controller.stop_job(jid)
                    except Exception:
                        pass
            except Exception:
                pass

        super().closeEvent(event)

if __name__ == "__main__":
    # initialize settings early to know working directory for logging
    settings = Settings()

    # configure root logging: stdout and file in working dir
    try:
        os.makedirs(settings.working_directory, exist_ok=True)
    except Exception:
        pass

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG if settings.debug_logging else logging.INFO)
    formatter = logging.Formatter('[%(asctime)s] [%(job_scope)s] %(name)s %(levelname)s: %(message)s')

    # stdout handler
    has_stdout = any(
        isinstance(h, logging.StreamHandler) and getattr(h, 'stream', None) is sys.stdout
        for h in root_logger.handlers
    )
    if not has_stdout:
        stdout_handler = logging.StreamHandler(sys.stdout)
        stdout_handler.setFormatter(formatter)
        stdout_handler.addFilter(JobIdFilter())
        root_logger.addHandler(stdout_handler)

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

    app = QApplication(sys.argv)

    # maybe future feature app zoom?
    # allow: 14,16,18,?20 dropdown in settings with apply button. NOTETEXT: Changes will apply on application restart.
    """
    app.setStyleSheet(
    QWidget, QLabel, QFrame, SettingCard, QPushButton,
    SwitchButton, ComboBox, ToolButton, DropDownPushButton,
    RoundMenu, Action, SwitchButton, MessageBox { font-size: YYYYpx; }
    )
    """

    # the qdialogs used for start job dialog, rename, export dialog are not themed, so force light
    setTheme(Theme.LIGHT)

    # create interfaces and controller
    job_controller = JobController(settings)
    window = MainWindow(job_controller, settings)
    window.setWindowTitle("Textum")
    window.setWindowIcon(QIcon(get_resource_path("resources/branding/textum-T-icon.png")))
    window.resize(1200, 800)
    window.setMinimumHeight(700)
    window.setMinimumWidth(1000)
    
    # sidebar width
    window.navigationInterface.setExpandWidth(250)
    window.navigationInterface.setCollapsible(False)

    job_control_view = JobControlView(job_controller=job_controller)
    home_view = HomeView(job_control_view=job_control_view, job_controller=job_controller)
    settings_view = SettingsView()

    window.addSubInterface(home_view, FluentIcon.HOME, "Home")
    window.addSubInterface(job_control_view, FluentIcon.APPLICATION, "Job Control")
    window.addSubInterface(settings_view, FluentIcon.SETTING, "Settings")

    window.show()
    sys.exit(app.exec())
