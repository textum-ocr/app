import logging
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QSizePolicy, QFrame, QLayout
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from qfluentwidgets import (
    FluentIcon,
    PushButton,
    LineEdit,
    CardWidget,
    InfoBar,
    InfoBarPosition,
    SwitchButton,
    StrongBodyLabel,
    ScrollArea,
)
from app.models.settings import Settings
from app.utils.cuda_diagnostics import collect_cuda_diagnostics
from app.utils.update_checker import ReleaseInfo
from app.views.card_style import (
    CARD_HEADLINE_SPACING,
    create_card_description,
    create_card_title,
    style_card,
)
from app.views.cuda_dialog import CudaDiagnosticsDialog
from app.views.update_dialog import UpdateInfoDialog
from pathlib import Path


class SettingsView(QWidget):
    def __init__(self, update_controller=None, on_update_checks_toggled=None) -> None:
        super().__init__()
        self.setObjectName("settings")
        self.setStyleSheet("#settings { background-color: transparent; }")
        
        self.settings = Settings()
        self.update_controller = update_controller
        self._on_update_checks_toggled = on_update_checks_toggled
        
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        self.scroll_area = ScrollArea(self)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll_area.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
        outer_layout.addWidget(self.scroll_area)
        content = QWidget()
        self.scroll_area.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        layout.setContentsMargins(20, 16, 20, 20)
        layout.setSpacing(14)
        
        # card order config
        card_order = [
    
            "auto_start_jobs", 
            "notification_sound",
            "check_for_updates",
            "max_concurrent_jobs",
            "cuda_diagnostics",
            "application_log",
            "debug_logging",
            "divider_advanced",  # divider before advanced options
            "working_directory",
            "review_help_dialog",
        ]
        
        # create all cards
        self._create_cards()

        if self.update_controller is not None:
            self.update_controller.manual_check_busy_changed.connect(self._on_manual_update_check_busy)
            self.update_controller.manual_update_available.connect(self._on_manual_update_available)
            self.update_controller.manual_up_to_date.connect(self._on_manual_up_to_date)
            self.update_controller.manual_check_unavailable.connect(self._on_manual_check_unavailable)
        
        # add cards to layout in specified order
        for card_name in card_order:
            if card_name in self.cards:
                layout.addWidget(self.cards[card_name])
        
        # add stretch to push everything to the top
        layout.addStretch()
    
    def _create_cards(self) -> None:
        """create all setting cards and store them in self.cards dict"""
        self.cards = {}
        
        # working directory card
        self.cards["working_directory"] = self._create_working_directory_card()
        
        # auto-start jobs card
        self.cards["auto_start_jobs"] = self._create_auto_start_card()
        
        # max concurrent jobs card
        self.cards["max_concurrent_jobs"] = self._create_max_jobs_card()
        
        # application log card
        self.cards["application_log"] = self._create_log_card()

        # CUDA diagnostics card
        self.cards["cuda_diagnostics"] = self._create_cuda_diagnostics_card()
        
        # review help dialog card
        self.cards["review_help_dialog"] = self._create_help_dialog_card()
        
        # notification sound card
        self.cards["notification_sound"] = self._create_notification_sound_card()

        # check for updates card
        self.cards["check_for_updates"] = self._create_check_for_updates_card()

        # debug logging card
        self.cards["debug_logging"] = self._create_debug_logging_card()

        # advanced options divider
        self.cards["divider_advanced"] = self._create_advanced_divider()
    
    def _create_working_directory_card(self) -> CardWidget:
        """create working directory card"""
        card = CardWidget(self)
        style_card(card)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(CARD_HEADLINE_SPACING)

        title_label = create_card_title("Working Directory", self)
        desc_label = create_card_description(
            f"This is where your jobs, results, logs, and downloaded models are stored.\n{self.settings.working_directory}",
            self,
        )
        text_layout.addWidget(title_label)
        text_layout.addWidget(desc_label)

        self.open_working_dir_btn = PushButton("Open Folder", self)
        self.open_working_dir_btn.setIcon(FluentIcon.FOLDER)
        self.open_working_dir_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_working_dir_btn.clicked.connect(self._open_working_directory)

        layout.addLayout(text_layout, 1)
        layout.addWidget(self.open_working_dir_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        return card
    
    def _create_auto_start_card(self) -> CardWidget:
        """create auto-start jobs card"""
        card = CardWidget(self)
        style_card(card)
        card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(CARD_HEADLINE_SPACING)

        title = create_card_title("Auto-start new jobs", self)
        desc = create_card_description("When enabled, newly created jobs will start automatically.", self)

        text_layout.addWidget(title)
        text_layout.addWidget(desc)

        self.auto_start_switch = SwitchButton(self)
        self.auto_start_switch.setToolTip("Start jobs automatically after creation")
        self.auto_start_switch.setChecked(self.settings.auto_start_jobs)
        self.auto_start_switch.checkedChanged.connect(self._on_auto_start_changed)
        layout.addLayout(text_layout, 1)
        layout.addWidget(self.auto_start_switch, 0, Qt.AlignVCenter)
        return card
    
    def _create_max_jobs_card(self) -> CardWidget:
        """create max concurrent jobs card"""
        card = CardWidget(self)
        style_card(card)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(CARD_HEADLINE_SPACING)

        title = create_card_title("Maximum number of concurrent jobs", self)
        desc = create_card_description(
            "Maximum number of jobs allowed to run at the same time (default is 3). "
            "At most 1 job uses the CUDA GPU at a time.",
            self,
        )
        text_layout.addWidget(title)
        text_layout.addWidget(desc)

        self.max_jobs_edit = LineEdit(self)
        self.max_jobs_edit.setText(str(self.settings.max_concurrent_jobs))
        self.max_jobs_edit.setFixedWidth(100)
        apply_btn = PushButton("Apply", self)
        apply_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        def apply_max():
            text = self.max_jobs_edit.text().strip()
            try:
                value = int(text)
            except Exception:
                value = self.settings.max_concurrent_jobs
            if value < 1:
                value = 1
            self.settings.max_concurrent_jobs = value
            self.max_jobs_edit.setText(str(self.settings.max_concurrent_jobs))
            InfoBar.success(
                title="Settings Updated",
                content=f"Maximum concurrent jobs set to {self.settings.max_concurrent_jobs}.",
                position=InfoBarPosition.TOP,
                parent=self,
                duration=5000
            )

        apply_btn.clicked.connect(apply_max)

        layout.addLayout(text_layout, 1)
        layout.addWidget(self.max_jobs_edit)
        layout.addWidget(apply_btn)
        return card
    
    def _create_log_card(self) -> CardWidget:
        """create application log card"""
        card = CardWidget(self)
        style_card(card)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(CARD_HEADLINE_SPACING)

        title = create_card_title("Application Log", self)
        desc = create_card_description("Open the log file (log.txt) from the working directory in your default text editor.", self)
        text_layout.addWidget(title)
        text_layout.addWidget(desc)

        open_btn = PushButton("Open Log File", self)
        open_btn.setIcon(FluentIcon.DOCUMENT)
        open_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        def open_log():
            log_path = Path(self.settings.working_directory) / "log.txt"
            if not log_path.exists():
                InfoBar.info(title="Log Not Found", content=f"log file not found at {log_path}", position=InfoBarPosition.TOP, parent=self)
                return
            try:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(log_path)))
            except Exception as e:
                InfoBar.error(title="Open Failed", content=str(e), position=InfoBarPosition.TOP, parent=self)

        open_btn.clicked.connect(open_log)

        layout.addLayout(text_layout, 1)
        layout.addWidget(open_btn)
        return card

    def _create_cuda_diagnostics_card(self) -> CardWidget:
        """Create CUDA and GPU diagnostics card."""
        card = CardWidget(self)
        style_card(card)
        card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(CARD_HEADLINE_SPACING)

        title = create_card_title("NVIDIA CUDA & GPU Diagnostics", self)
        desc = create_card_description(
            "Check whether NVIDIA CUDA is available and working, and inspect your detected GPU, VRAM, PyTorch, and driver versions.",
            self,
        )
        text_layout.addWidget(title)
        text_layout.addWidget(desc)

        self.check_cuda_btn = PushButton("Check CUDA", self)
        self.check_cuda_btn.setIcon(FluentIcon.SPEED_HIGH)
        self.check_cuda_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.check_cuda_btn.clicked.connect(self._on_check_cuda_clicked)

        layout.addLayout(text_layout, 1)
        layout.addWidget(self.check_cuda_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        return card

    def _on_check_cuda_clicked(self) -> None:
        report = collect_cuda_diagnostics()
        dialog = CudaDiagnosticsDialog(report, parent=self)
        dialog.exec()
    
    def _create_help_dialog_card(self) -> CardWidget:
        """create review help dialog card"""
        card = CardWidget(self)
        style_card(card)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(CARD_HEADLINE_SPACING)

        title = create_card_title("Review Help Dialog", self)
        desc = create_card_description("Reset the review help dialog to show again on next review session.", self)
        text_layout.addWidget(title)
        text_layout.addWidget(desc)

        reset_btn = PushButton("Reset Help Dialog", self)
        reset_btn.setIcon(FluentIcon.CANCEL)
        reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        def reset_help_dialog():
            self.settings.show_review_help_dialog = True
            InfoBar.success(
                title="Settings Updated",
                content="Review help dialog will show again on next review session.",
                position=InfoBarPosition.TOP,
                parent=self,
                duration=5000
            )

        reset_btn.clicked.connect(reset_help_dialog)

        layout.addLayout(text_layout, 1)
        layout.addWidget(reset_btn)
        return card
    
    def _create_notification_sound_card(self) -> CardWidget:
        """create notification sound card"""
        card = CardWidget(self)
        style_card(card)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(CARD_HEADLINE_SPACING)

        title = create_card_title("Notification Sound", self)
        desc = create_card_description("Play a sound when jobs complete successfully.", self)
        text_layout.addWidget(title)
        text_layout.addWidget(desc)

        self.notification_sound_switch = SwitchButton(self)
        self.notification_sound_switch.setToolTip("Play sound when jobs complete")
        self.notification_sound_switch.setChecked(self.settings.enable_notification_sound)
        self.notification_sound_switch.checkedChanged.connect(self._on_notification_sound_changed)

        layout.addLayout(text_layout, 1)
        layout.addWidget(self.notification_sound_switch, 0, Qt.AlignVCenter)
        return card

    def _create_check_for_updates_card(self) -> CardWidget:
        """Create check for updates card with manual check button and startup toggle."""
        card = CardWidget(self)
        style_card(card)
        card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(CARD_HEADLINE_SPACING)

        title = create_card_title("Check for updates", self)
        desc = create_card_description(
            "Check GitHub Releases on startup and show a quiet notice on the Home screen when a newer version is available.",
            self,
        )
        text_layout.addWidget(title)
        text_layout.addWidget(desc)

        self.check_updates_now_btn = PushButton("Check now", self)
        self.check_updates_now_btn.setIcon(FluentIcon.SYNC)
        self.check_updates_now_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.check_updates_now_btn.clicked.connect(self._on_check_updates_now_clicked)

        self.check_for_updates_switch = SwitchButton(self)
        self.check_for_updates_switch.setToolTip("Automatically check for updates on startup")
        self.check_for_updates_switch.setChecked(self.settings.check_for_updates)
        self.check_for_updates_switch.checkedChanged.connect(self._on_check_for_updates_changed)

        layout.addLayout(text_layout, 1)
        layout.addWidget(self.check_updates_now_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.check_for_updates_switch, 0, Qt.AlignmentFlag.AlignVCenter)
        return card

    def sync_update_check_switch(self) -> None:
        """Reload and sync the update-check toggle without emitting a redundant toast."""
        try:
            self.settings.reload()
        except Exception:
            pass
        was_blocked = self.check_for_updates_switch.blockSignals(True)
        try:
            self.check_for_updates_switch.setChecked(self.settings.check_for_updates)
        finally:
            self.check_for_updates_switch.blockSignals(was_blocked)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.sync_update_check_switch()

    def _create_debug_logging_card(self) -> CardWidget:
        """create debug logging card"""
        card = CardWidget(self)
        style_card(card)
        card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(CARD_HEADLINE_SPACING)

        title = create_card_title("Debug Logging", self)
        desc = create_card_description("Enable verbose debug-level logging. Includes per-image memory stats and internal algorithm details.", self)

        text_layout.addWidget(title)
        text_layout.addWidget(desc)

        self.debug_logging_switch = SwitchButton(self)
        self.debug_logging_switch.setToolTip("Enable debug logging")
        self.debug_logging_switch.setChecked(self.settings.debug_logging)
        self.debug_logging_switch.checkedChanged.connect(self._on_debug_logging_changed)

        layout.addLayout(text_layout, 1)
        layout.addWidget(self.debug_logging_switch, 0, Qt.AlignVCenter)
        return card

    def _create_advanced_divider(self) -> QWidget:
        """create advanced options divider"""
        container = QWidget(self)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 20, 0, 20)
        
        # add separator line
        separator = QFrame(container)
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setFrameShadow(QFrame.Shadow.Sunken)
        separator.setLineWidth(1)
        layout.addWidget(separator)
        
        # add "advanced options" label
        label = StrongBodyLabel("Advanced Options", container)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(label)
        
        return container
    
    def _open_working_directory(self) -> None:
        """Open the working directory in the system file manager."""
        dir_path = Path(self.settings.working_directory)
        try:
            dir_path.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(dir_path)))
        except Exception as exc:
            InfoBar.error(
                title="Open Failed",
                content=str(exc),
                position=InfoBarPosition.TOP,
                parent=self,
                duration=5000,
            )

    def _on_auto_start_changed(self, is_checked: bool) -> None:
        self.settings.auto_start_jobs = is_checked
        InfoBar.success(
            title="Settings Updated",
            content=f"{'Enabled' if is_checked else 'Disabled'} auto-starting for jobs.",
            position=InfoBarPosition.TOP,
            parent=self,
            duration=5000
        )

    def _on_notification_sound_changed(self, is_checked: bool) -> None:
        self.settings.enable_notification_sound = is_checked
        InfoBar.success(
            title="Settings Updated",
            content=f"{'Enabled' if is_checked else 'Disabled'} notification sound for job completion.",
            position=InfoBarPosition.TOP,
            parent=self,
            duration=5000
        )

    def _on_debug_logging_changed(self, is_checked: bool) -> None:
        self.settings.debug_logging = is_checked
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.DEBUG if is_checked else logging.INFO)
        root_logger.info(f"debug logging {'enabled' if is_checked else 'disabled'} via settings")
        InfoBar.success(
            title="Settings Updated",
            content=f"Debug logging {'enabled' if is_checked else 'disabled'}.",
            position=InfoBarPosition.TOP,
            parent=self,
            duration=5000
        )

    def _on_check_for_updates_changed(self, is_checked: bool) -> None:
        try:
            self.settings.reload()
        except Exception:
            pass
        self.settings.check_for_updates = is_checked
        if self._on_update_checks_toggled is not None:
            self._on_update_checks_toggled(is_checked)
        InfoBar.success(
            title="Settings Updated",
            content=f"{'Enabled' if is_checked else 'Disabled'} automatic update checks on startup.",
            position=InfoBarPosition.TOP,
            parent=self,
            duration=5000,
        )

    def _on_check_updates_now_clicked(self) -> None:
        if self.update_controller is None:
            return
        self.update_controller.check_now()

    def _on_manual_update_check_busy(self, busy: bool) -> None:
        self.check_updates_now_btn.setEnabled(not busy)
        self.check_updates_now_btn.setText("Checking..." if busy else "Check now")

    def _on_manual_update_available(self, release: ReleaseInfo) -> None:
        dialog = UpdateInfoDialog(release, parent=self)
        dialog.exec()

    def _on_manual_up_to_date(self, current_version: str) -> None:
        InfoBar.success(
            title="Up to Date",
            content=f"You are running the latest version (v{current_version}).",
            position=InfoBarPosition.TOP,
            parent=self,
            duration=5000,
        )

    def _on_manual_check_unavailable(self, _detail: str) -> None:
        InfoBar.info(
            title="Update Check",
            content="Could not reach GitHub right now.",
            position=InfoBarPosition.TOP,
            parent=self,
            duration=5000,
        )
