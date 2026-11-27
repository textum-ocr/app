import logging
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QFileDialog, QSizePolicy, QFrame, QLayout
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
    BodyLabel,
    ComboBox,
    ScrollArea,
)
from app.models.settings import Settings
from pathlib import Path


class SettingsView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("settings")
        self.setStyleSheet("#settings { background-color: transparent; }")
        
        self.settings = Settings()
        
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
        layout.setSpacing(20)
        
        # card order config
        card_order = [
    
            "auto_start_jobs", 
            "notification_sound",
            "max_concurrent_jobs",
            "application_log",
            "debug_logging",
            "divider_advanced",  # divider before advanced options
            "working_directory",
            "review_help_dialog",
            "handwritten_model",
        ]
        
        # create all cards
        self._create_cards()
        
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
        
        # review help dialog card
        self.cards["review_help_dialog"] = self._create_help_dialog_card()
        
        # notification sound card
        self.cards["notification_sound"] = self._create_notification_sound_card()

        # debug logging card
        self.cards["debug_logging"] = self._create_debug_logging_card()

        self.cards["handwritten_model"] = self._create_handwritten_model_card()
        
        # advanced options divider
        self.cards["divider_advanced"] = self._create_advanced_divider()
    
    def _create_working_directory_card(self) -> CardWidget:
        """create working directory card"""
        card = CardWidget(self)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(4)
        
        # title
        title_label = StrongBodyLabel("Working Directory", self)
        layout.addWidget(title_label)
        
        # description
        desc_label = BodyLabel("This is where your jobs and their results will be stored. If you don't know what you're doing, don't change this!\nAfter changing, please restart the app.", self)
        desc_label.setWordWrap(True)
        layout.addWidget(desc_label)
        
        # directory selection
        dir_layout = QHBoxLayout()
        self.dir_edit = LineEdit(self)
        self.dir_edit.setText(self.settings.working_directory)
        self.dir_edit.setReadOnly(True)
        dir_layout.addWidget(self.dir_edit)
        
        browse_btn = PushButton("Browse", self)
        browse_btn.setIcon(FluentIcon.FOLDER)
        browse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        browse_btn.clicked.connect(self._browse_directory)
        dir_layout.addWidget(browse_btn)
        
        layout.addLayout(dir_layout)
        return card

    def _create_handwritten_model_card(self) -> CardWidget:
        card = CardWidget(self)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(12)
        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(2)
        text_layout.addWidget(StrongBodyLabel("Handwritten Model Selection", self))
        desc = BodyLabel("Choose the model for newly started handwritten jobs. Printed jobs still use Kosmos.", self)
        desc.setWordWrap(True)
        text_layout.addWidget(desc)
        self.ocr_model_switch = ComboBox(self)
        self.ocr_model_switch.addItems(["Churro3B", "TrOCR"])
        self.ocr_model_switch.setCurrentText("Churro3B" if self.settings.use_churro3b else "TrOCR")
        self.ocr_model_switch.setToolTip(
            "Churro3B is the default and requires resources/models/churro3b/. "
            "TrOCR uses resources/models/trocr/. Running jobs keep their model; "
            "queued or restarted handwritten jobs use the selection when started."
        )
        self.ocr_model_switch.currentTextChanged.connect(self._on_ocr_model_changed)
        layout.addLayout(text_layout, 1)
        layout.addWidget(self.ocr_model_switch)
        return card

    def _on_ocr_model_changed(self, model_name: str) -> None:
        self.settings.use_churro3b = model_name == "Churro3B"
        InfoBar.success(title="Settings Updated",
                        content=f"New handwritten jobs will use {model_name}.",
                        position=InfoBarPosition.TOP, parent=self, duration=5000)
    
    def _create_auto_start_card(self) -> CardWidget:
        """create auto-start jobs card"""
        card = CardWidget(self)
        card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(12)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(2)

        title = StrongBodyLabel("Auto-start new jobs", self)
        desc = BodyLabel("When enabled, newly created jobs will start automatically.", self)

        text_layout.addWidget(title)
        text_layout.addWidget(desc)

        self.auto_start_switch = SwitchButton(self)
        self.auto_start_switch.setToolTip("Start jobs automatically after creation")
        self.auto_start_switch.setChecked(self.settings.auto_start_jobs)
        self.auto_start_switch.checkedChanged.connect(self._on_auto_start_changed)
        layout.addLayout(text_layout)
        layout.addStretch()
        layout.addWidget(self.auto_start_switch, 0, Qt.AlignVCenter)
        return card
    
    def _create_max_jobs_card(self) -> CardWidget:
        """create max concurrent jobs card"""
        card = CardWidget(self)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(12)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(2)

        title = StrongBodyLabel("Maximum number of concurrent jobs", self)
        desc = BodyLabel("Maximum number of jobs allowed to run at the same time. Default is 3.", self)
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

        layout.addLayout(text_layout)
        layout.addStretch()
        layout.addWidget(self.max_jobs_edit)
        layout.addWidget(apply_btn)
        return card
    
    def _create_log_card(self) -> CardWidget:
        """create application log card"""
        card = CardWidget(self)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(12)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(2)

        title = StrongBodyLabel("Application Log", self)
        desc = BodyLabel("Open the log file (log.txt) from the working directory in your default text editor.", self)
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

        layout.addLayout(text_layout)
        layout.addStretch()
        layout.addWidget(open_btn)
        return card
    
    def _create_help_dialog_card(self) -> CardWidget:
        """create review help dialog card"""
        card = CardWidget(self)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(12)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(2)

        title = StrongBodyLabel("Review Help Dialog", self)
        desc = BodyLabel("Reset the review help dialog to show again on next review session.", self)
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

        layout.addLayout(text_layout)
        layout.addStretch()
        layout.addWidget(reset_btn)
        return card
    
    def _create_notification_sound_card(self) -> CardWidget:
        """create notification sound card"""
        card = CardWidget(self)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(12)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(2)

        title = StrongBodyLabel("Notification Sound", self)
        desc = BodyLabel("Play a sound when jobs complete successfully.", self)
        text_layout.addWidget(title)
        text_layout.addWidget(desc)

        self.notification_sound_switch = SwitchButton(self)
        self.notification_sound_switch.setToolTip("Play sound when jobs complete")
        self.notification_sound_switch.setChecked(self.settings.enable_notification_sound)
        self.notification_sound_switch.checkedChanged.connect(self._on_notification_sound_changed)

        layout.addLayout(text_layout)
        layout.addStretch()
        layout.addWidget(self.notification_sound_switch, 0, Qt.AlignVCenter)
        return card

    def _create_debug_logging_card(self) -> CardWidget:
        """create debug logging card"""
        card = CardWidget(self)
        card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(12)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(2)

        title = StrongBodyLabel("Debug Logging", self)
        desc = BodyLabel("Enable verbose debug-level logging. Includes per-image memory stats and internal algorithm details.", self)

        text_layout.addWidget(title)
        text_layout.addWidget(desc)

        self.debug_logging_switch = SwitchButton(self)
        self.debug_logging_switch.setToolTip("Enable debug logging")
        self.debug_logging_switch.setChecked(self.settings.debug_logging)
        self.debug_logging_switch.checkedChanged.connect(self._on_debug_logging_changed)

        layout.addLayout(text_layout)
        layout.addStretch()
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
    
    def _browse_directory(self) -> None:
        """Open directory browser dialog."""
        dir_path = QFileDialog.getExistingDirectory(
            self,
            "Select Working Directory",
            self.settings.working_directory
        )
        
        if dir_path:
            self.settings.working_directory = dir_path
            self.dir_edit.setText(dir_path)
            
            InfoBar.success(
                title="Settings Updated",
                content="Working directory has been updated.",
                position=InfoBarPosition.TOP,
                parent=self,
                duration=5000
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
        import logging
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
