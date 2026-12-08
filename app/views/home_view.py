from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QFileDialog, QFrame, QMessageBox
import sys
from qfluentwidgets import (
    Action,
    FluentIcon,
    PushButton,
    InfoBar,
    InfoBarIcon,
    InfoBarPosition,
    CardWidget,
    MessageBox,
    MessageBoxBase,
    LineEdit,
    ComboBox,
    RoundMenu,
    SwitchButton,
    StrongBodyLabel,
    SubtitleLabel,
    CaptionLabel,
    ScrollArea,
    ImageLabel,
    TransparentToolButton,
)
from PySide6.QtCore import Qt, QSize, QUrl
from PySide6.QtGui import QFont, QDesktopServices
from pathlib import Path
from datetime import datetime
from app.__version__ import get_version_display
from app.models.model_registry import (
    get_models_for_job_type,
    is_model_installed,
    validate_job_models,
)
from app.models.settings import Settings
from app.views.card_style import (
    create_card_description,
    create_card_meta,
    create_card_title,
    place_primary_button_right,
    style_card,
)
from app.views.preview_widget import ImagePreviewWidget
from app.views.update_dialog import UpdateInfoDialog
from app.utils.resource_path import get_resource_path, validate_installation
from app.utils.update_checker import ReleaseInfo


class StartJobDialog(MessageBoxBase):
    """Fluent modal dialog for configuring and starting a new OCR job."""

    def __init__(self, parent=None, job_type: str = "printed") -> None:
        host = parent.window() if parent is not None else None
        super().__init__(host)
        self.job_type = job_type
        self.selected_type = None
        self.selected_path = ""
        self.job_name = ""
        self.main_language = "Unset"
        self.double_pages = False
        self.selected_rotation = 0

        host_w = host.width() if host is not None and host.width() > 0 else 1200
        host_h = host.height() if host is not None and host.height() > 0 else 800
        dialog_w = min(740, max(640, host_w - 140))
        scroll_h = min(560, max(360, host_h - 230))
        self.widget.setMinimumWidth(dialog_w)
        self.widget.setMaximumWidth(dialog_w)

        self.viewLayout.setContentsMargins(24, 20, 24, 16)
        self.viewLayout.setSpacing(10)

        # Dialog title and subtitle
        title_text = (
            "Start New Handwritten Job" if job_type == "handwritten" else "Start New Printed Job"
        )
        self.title_label = SubtitleLabel(title_text, self.widget)
        self.subtitle_label = create_card_description(
            "Choose an input source, language, and orientation before starting the job.",
            self.widget,
        )
        self.viewLayout.addWidget(self.title_label)
        self.viewLayout.addWidget(self.subtitle_label)

        # Fluent scroll area for job configuration cards
        scroll_area = ScrollArea(self.widget)
        scroll_area.setWidgetResizable(True)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        scroll_area.setFixedHeight(scroll_h)
        scroll_area.setStyleSheet(
            "QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }"
        )

        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)
        content_layout.setSpacing(12)
        content_layout.setContentsMargins(0, 4, 12, 4)

        # Job name section
        name_section = CardWidget(content_widget)
        style_card(name_section)
        name_layout = QVBoxLayout(name_section)
        name_layout.setContentsMargins(16, 14, 16, 14)
        name_layout.setSpacing(8)
        name_label = create_card_title("Job Name", name_section)
        name_layout.addWidget(name_label)

        self.name_edit = LineEdit(name_section)
        self.name_edit.setClearButtonEnabled(True)
        placeholder = f"Job {datetime.now().strftime('%d.%m.%Y %H:%M:%S')}"
        self.name_edit.setPlaceholderText(placeholder)
        name_layout.addWidget(self.name_edit)
        content_layout.addWidget(name_section)

        # Input type section
        input_section = CardWidget(content_widget)
        style_card(input_section)
        input_layout = QVBoxLayout(input_section)
        input_layout.setContentsMargins(16, 14, 16, 14)
        input_layout.setSpacing(10)
        input_label = create_card_title("Input Type", input_section)
        input_layout.addWidget(input_label)

        buttons_layout = QHBoxLayout()
        buttons_layout.setSpacing(10)
        self.single_image_btn = PushButton("Single Image", input_section)
        self.single_image_btn.setIcon(FluentIcon.PHOTO)
        self.single_image_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.single_image_btn.clicked.connect(lambda: self.select_input_type("single_image"))

        self.pdf_btn = PushButton("PDF File", input_section)
        self.pdf_btn.setIcon(FluentIcon.DOCUMENT)
        self.pdf_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pdf_btn.clicked.connect(lambda: self.select_input_type("pdf"))

        self.folder_btn = PushButton("Image Folder", input_section)
        self.folder_btn.setIcon(FluentIcon.FOLDER)
        self.folder_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.folder_btn.clicked.connect(lambda: self.select_input_type("folder"))

        buttons_layout.addWidget(self.single_image_btn, 1)
        buttons_layout.addWidget(self.pdf_btn, 1)
        buttons_layout.addWidget(self.folder_btn, 1)
        input_layout.addLayout(buttons_layout)

        self.path_label = create_card_meta("No file selected", input_section)
        self.path_label.setWordWrap(True)
        input_layout.addWidget(self.path_label)
        content_layout.addWidget(input_section)

        # Language and options section
        options_section = CardWidget(content_widget)
        style_card(options_section)
        options_layout = QVBoxLayout(options_section)
        options_layout.setContentsMargins(16, 14, 16, 14)
        options_layout.setSpacing(8)

        lang_layout = QHBoxLayout()
        lang_layout.setSpacing(12)
        lang_label = create_card_title("Main Language", options_section)
        lang_layout.addWidget(lang_label)

        self.language_combo = ComboBox(options_section)
        self.language_combo.addItems(["German", "English", "Dutch", "Unset"])
        self.language_combo.setCurrentText("Unset")
        self.language_combo.currentTextChanged.connect(self.on_language_changed)
        lang_layout.addWidget(self.language_combo)
        lang_layout.addStretch()
        options_layout.addLayout(lang_layout)

        lang_note_label = create_card_meta(
            "Using option 'Unset' disables all unknown words recognition and highlighting.",
            options_section,
        )
        lang_note_label.setWordWrap(True)
        options_layout.addWidget(lang_note_label)

        options_layout.addSpacing(12)

        double_layout = QHBoxLayout()
        double_layout.setSpacing(12)
        double_label = create_card_title("Scan consists of double pages", options_section)
        self.double_pages_switch = SwitchButton(options_section)
        self.double_pages_switch.checkedChanged.connect(self.on_double_pages_changed)
        double_layout.addWidget(double_label)
        double_layout.addWidget(self.double_pages_switch)
        double_layout.addStretch()
        options_layout.addLayout(double_layout)

        pages_note_label = create_card_meta(
            "Input files must be consistent. Do not mix single-page and double-page scans within the same file.\n"
            "The automatic splitting may fail if:\n"
            " - The binding seam is not clearly visible.\n"
            " - The page contains vertical lines or other patterns that could resemble a binding seam.\n"
            "If a page is not split correctly, please split it manually.",
            options_section,
        )
        pages_note_label.setWordWrap(True)
        options_layout.addWidget(pages_note_label)
        content_layout.addWidget(options_section)

        # Preview section
        self.preview_widget = ImagePreviewWidget(content_widget)
        self.preview_widget.rotation_changed.connect(self._on_rotation_changed)
        content_layout.addWidget(self.preview_widget)

        content_layout.addStretch()
        scroll_area.setWidget(content_widget)
        self.viewLayout.addWidget(scroll_area)

        # Fluent footer buttons: Cancel on the left, Start Job on the right.
        self.cancelButton.setText("Cancel")
        self.cancelButton.setCursor(Qt.CursorShape.PointingHandCursor)
        self.yesButton.setText("Start Job")
        self.yesButton.setIcon(FluentIcon.PLAY)
        self.yesButton.setCursor(Qt.CursorShape.PointingHandCursor)
        self.yesButton.setEnabled(False)
        self.start_btn = self.yesButton

        place_primary_button_right(self)

    def validate(self) -> bool:
        """Validate that an input source is selected and capture the job name."""
        if not self.selected_path or not self.selected_type:
            return False
        self.job_name = self.name_edit.text().strip() or self.name_edit.placeholderText()
        return True

    def start_job(self) -> None:
        if self.validate():
            self.accept()
    
    def select_input_type(self, input_type: str) -> None:
        # Open file dialog immediately based on type
        selected_path = ""
        
        # start file dialogs in user home directory (platform independent)
        home_dir = str(Path.home())
        
        if input_type == "single_image":
            selected_path, _ = QFileDialog.getOpenFileName(
                self, "Select Image File", home_dir, 
                "Image Files (*.png *.jpg *.jpeg *.tiff *.tif *.bmp)"
            )
        elif input_type == "pdf":
            selected_path, _ = QFileDialog.getOpenFileName(
                self, "Select PDF File", home_dir, 
                "PDF Files (*.pdf)"
            )
        elif input_type == "folder":
            selected_path = QFileDialog.getExistingDirectory(
                self, "Select Image Folder", home_dir
            )
        
        # If user cancelled file dialog, return without changing anything
        if not selected_path:
            return
            
        # Store selections
        self.selected_type = input_type
        self.selected_path = selected_path
        
        # Update path display with truncation for very long paths
        display_path = selected_path
        if len(selected_path) > 80:
            display_path = "..." + selected_path[-77:]
        
        input_type_labels = {
            "single_image": "Image",
            "pdf": "PDF", 
            "folder": "Folder"
        }
        type_label = input_type_labels.get(input_type, input_type)
        
        self.path_label.setText(f"Selected {type_label}: {display_path}")
        self.path_label.setToolTip(selected_path)  # show full path on hover
        
        # Update preview widget
        if self.preview_widget:
            self.preview_widget.set_input(input_type, selected_path)
        
        # Enable start button
        self.start_btn.setEnabled(True)
    
    def on_language_changed(self, language: str) -> None:
        self.main_language = language
    
    def on_double_pages_changed(self, checked: bool) -> None:
        self.double_pages = checked
    
    def _on_rotation_changed(self, rotation: int) -> None:
        """Handle rotation change from preview widget."""
        self.selected_rotation = rotation


class HomeView(QWidget):
    def __init__(
        self,
        job_control_view=None,
        job_controller=None,
        model_hub_controller=None,
        open_model_hub=None,
        on_update_checks_disabled=None,
    ) -> None:
        super().__init__()
        self.setObjectName("homeView")
        self.setStyleSheet("#homeView { background-color: transparent; }")
        self.job_control_view = job_control_view
        self.job_controller = job_controller
        self.model_hub_controller = model_hub_controller
        self._open_model_hub = open_model_hub
        self._on_update_checks_disabled = on_update_checks_disabled
        self.settings = Settings()
        self._pending_update_release: ReleaseInfo | None = None
        self._update_dismissed_for_session = False
        self._update_notice_bar: InfoBar | None = None
        self._update_more_menu: RoundMenu | None = None

        main_layout = QVBoxLayout(self)

        # Inline Option A update notice container at top of Home screen (hidden unless an update is found)
        self._update_notice_container = QWidget(self)
        self._update_notice_container.setStyleSheet("background: transparent;")
        self._update_notice_layout = QHBoxLayout(self._update_notice_container)
        self._update_notice_layout.setContentsMargins(20, 12, 20, 0)
        self._update_notice_layout.setSpacing(0)
        self._update_notice_container.hide()
        main_layout.addWidget(self._update_notice_container)

        # center image+buttons vertically: add stretch before image
        main_layout.addStretch()
        
        # add splash image above buttons
        image = ImageLabel(get_resource_path("resources/branding/textum-transparent.png"))
        image.scaledToHeight(300)
        main_layout.addWidget(image, alignment=Qt.AlignmentFlag.AlignCenter)
        
        button_layout = QHBoxLayout()

        # whitespace pad to avoid overlap with icon
        self.handwritten_button = PushButton("      Start handwritten job", self)
        self.printed_button = PushButton("      Start printed job", self)

        self.handwritten_button.setIcon(FluentIcon.PENCIL_INK)
        self.printed_button.setIcon(FluentIcon.PRINT)
        self.handwritten_button.setIconSize(QSize(32, 32))
        self.printed_button.setIconSize(QSize(32, 32))

        self.handwritten_button.setFixedSize(320, 96)
        self.printed_button.setFixedSize(320, 96)
        font = QFont(self.handwritten_button.font())
        font.setPixelSize(16)
        self.handwritten_button.setFont(font)
        self.printed_button.setFont(font)

        self.handwritten_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.printed_button.setCursor(Qt.CursorShape.PointingHandCursor)

        button_layout.addStretch()
        button_layout.addWidget(self.handwritten_button)
        button_layout.addSpacing(60)
        button_layout.addWidget(self.printed_button)
        button_layout.addStretch()

        main_layout.addSpacing(40)
        main_layout.addLayout(button_layout)

        # centered "Model to use" selectors directly below Start buttons
        main_layout.addSpacing(18)
        selectors_layout = QHBoxLayout()
        selectors_layout.addStretch()

        handwritten_selector_box = QWidget(self)
        handwritten_selector_box.setFixedWidth(320)
        handwritten_selector_layout = QVBoxLayout(handwritten_selector_box)
        handwritten_selector_layout.setContentsMargins(0, 0, 0, 0)
        handwritten_selector_layout.setSpacing(6)
        self.handwritten_model_label = StrongBodyLabel("Model to use", handwritten_selector_box)
        self.handwritten_model_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.handwritten_model_combo = ComboBox(handwritten_selector_box)
        self.handwritten_model_combo.setFixedWidth(260)
        self.handwritten_model_combo.setToolTip(
            "Model to use for newly started handwritten jobs. Download models in Model Hub."
        )
        handwritten_selector_layout.addWidget(self.handwritten_model_label, alignment=Qt.AlignmentFlag.AlignCenter)
        handwritten_selector_layout.addWidget(self.handwritten_model_combo, alignment=Qt.AlignmentFlag.AlignCenter)

        printed_selector_box = QWidget(self)
        printed_selector_box.setFixedWidth(320)
        printed_selector_layout = QVBoxLayout(printed_selector_box)
        printed_selector_layout.setContentsMargins(0, 0, 0, 0)
        printed_selector_layout.setSpacing(6)
        self.printed_model_label = StrongBodyLabel("Model to use", printed_selector_box)
        self.printed_model_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.printed_model_combo = ComboBox(printed_selector_box)
        self.printed_model_combo.setFixedWidth(260)
        self.printed_model_combo.setToolTip(
            "Model to use for newly started printed jobs. Download models in Model Hub."
        )
        printed_selector_layout.addWidget(self.printed_model_label, alignment=Qt.AlignmentFlag.AlignCenter)
        printed_selector_layout.addWidget(self.printed_model_combo, alignment=Qt.AlignmentFlag.AlignCenter)

        selectors_layout.addWidget(handwritten_selector_box)
        selectors_layout.addSpacing(60)
        selectors_layout.addWidget(printed_selector_box)
        selectors_layout.addStretch()
        main_layout.addLayout(selectors_layout)

        self.refresh_model_selectors()
        self.handwritten_model_combo.currentIndexChanged.connect(
            lambda _idx: self._on_model_selection_changed("handwritten")
        )
        self.printed_model_combo.currentIndexChanged.connect(
            lambda _idx: self._on_model_selection_changed("printed")
        )
        if self.model_hub_controller is not None:
            self.model_hub_controller.models_changed.connect(self.refresh_model_selectors)
        
        # add documentation button below model selectors
        main_layout.addSpacing(32)
        
        doc_button_layout = QHBoxLayout()
        self.doc_button = PushButton("Open documentation", self)
        self.doc_button.setIcon(FluentIcon.LINK)
        self.doc_button.setIconSize(QSize(20, 20))
        self.doc_button.setFixedSize(200, 40)
        self.doc_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.doc_button.clicked.connect(self.open_documentation)
        
        doc_button_layout.addStretch()
        doc_button_layout.addWidget(self.doc_button)
        doc_button_layout.addStretch()
        
        main_layout.addLayout(doc_button_layout)
        main_layout.addStretch()

        self.version_label = CaptionLabel(get_version_display(), self)
        self.version_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.version_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.version_label.setStyleSheet("color: rgb(130, 130, 138); background: transparent; border: none;")
        main_layout.addWidget(self.version_label, alignment=Qt.AlignmentFlag.AlignCenter)
        
        self.printed_button.clicked.connect(self.handle_printed_job)
        self.handwritten_button.clicked.connect(self.handle_handwritten_job)
        
        # validate installation
        self._validate_installation()

    def _clear_update_notice_widget(self) -> None:
        bar = self._update_notice_bar
        self._update_notice_bar = None
        if bar is not None:
            try:
                bar.closedSignal.disconnect(self._on_update_notice_dismissed)
            except (RuntimeError, TypeError):
                pass
            bar.hide()
            bar.deleteLater()
        while self._update_notice_layout.count():
            item = self._update_notice_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._update_notice_container.hide()

    def show_update_notice(self, release: ReleaseInfo, *, force: bool = False) -> None:
        """Show the quiet inline Option A update banner at the top of the Home screen."""
        self._pending_update_release = release
        if force:
            self._update_dismissed_for_session = False
        if self._update_dismissed_for_session:
            return

        self._clear_update_notice_widget()

        notice_title = f"Textum version {release.version} is available"
        bar = InfoBar(
            icon=InfoBarIcon.INFORMATION,
            title=notice_title,
            content="",
            orient=Qt.Orientation.Horizontal,
            isClosable=True,
            duration=-1,
            position=InfoBarPosition.NONE,
            parent=self._update_notice_container,
        )
        bar.titleLabel.setWordWrap(False)
        bar.titleLabel.setText(notice_title)
        bar.hBoxLayout.setContentsMargins(8, 6, 8, 6)
        bar.iconWidget.setFixedSize(35, 35)
        bar.textLayout.setContentsMargins(2, 0, 6, 0)
        bar.textLayout.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        bar.textLayout.setAlignment(bar.titleLabel, Qt.AlignmentFlag.AlignVCenter)
        bar.hBoxLayout.setAlignment(bar.iconWidget, Qt.AlignmentFlag.AlignVCenter)
        bar.hBoxLayout.setAlignment(bar.closeButton, Qt.AlignmentFlag.AlignVCenter)
        bar.closeButton.setToolTip("Dismiss until next restart")
        bar.closeButton.setCursor(Qt.CursorShape.PointingHandCursor)

        how_to_btn = PushButton("How to update", bar)
        how_to_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        how_to_btn.clicked.connect(self.open_update_dialog)
        bar.addWidget(how_to_btn)

        more_btn = TransparentToolButton(FluentIcon.MORE, bar)
        more_btn.setFixedSize(bar.closeButton.size())
        more_btn.setIconSize(QSize(14, 14))
        more_btn.setToolTip("More update options")
        more_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        more_btn.clicked.connect(lambda: self._show_update_more_menu(more_btn))
        bar.addWidget(more_btn)
        bar.widgetLayout.setSpacing(6)

        bar.closedSignal.connect(self._on_update_notice_dismissed)

        self._update_how_to_btn = how_to_btn
        self._update_more_btn = more_btn
        self._update_notice_bar = bar

        self._update_notice_layout.addStretch(1)
        self._update_notice_layout.addWidget(bar, 0, Qt.AlignmentFlag.AlignCenter)
        self._update_notice_layout.addStretch(1)
        self._update_notice_container.show()
        bar.show()

    def hide_update_notice(self) -> None:
        """Hide the inline update banner without marking it dismissed."""
        self._clear_update_notice_widget()

    def _on_update_notice_dismissed(self) -> None:
        """Dismiss the update notice for the rest of this app session."""
        self._update_dismissed_for_session = True
        self._update_notice_bar = None
        self._update_notice_container.hide()

    def _show_update_more_menu(self, anchor: TransparentToolButton) -> None:
        menu = RoundMenu(parent=self)
        disable_action = Action(FluentIcon.PAUSE, "Turn off update checks", menu)
        disable_action.triggered.connect(self._disable_update_checks)
        menu.addAction(disable_action)

        release = self._pending_update_release
        if release is not None:
            notes_action = Action(FluentIcon.LINK, "View release notes", menu)
            notes_action.triggered.connect(lambda: QDesktopServices.openUrl(QUrl(release.html_url)))
            menu.addAction(notes_action)

        self._update_more_menu = menu
        menu.exec(anchor.mapToGlobal(anchor.rect().bottomLeft()))

    def _disable_update_checks(self) -> None:
        self.settings.reload()
        self.settings.check_for_updates = False
        self._update_dismissed_for_session = True
        self._clear_update_notice_widget()
        if self._on_update_checks_disabled is not None:
            self._on_update_checks_disabled()
        InfoBar.info(
            title="Update Checks Disabled",
            content="You can re-enable update checks anytime in Settings.",
            position=InfoBarPosition.TOP,
            parent=self,
            duration=5000,
        )

    def open_update_dialog(self) -> None:
        release = self._pending_update_release
        if release is None:
            return
        dialog = UpdateInfoDialog(release, parent=self)
        dialog.exec()

    def open_documentation(self) -> None:
        """open documentation link in browser and show info bar"""
        url = QUrl("https://textum-ocr.github.io/")
        if QDesktopServices.openUrl(url):
            InfoBar.success(
                title="Documentation",
                content="Opening documentation in your browser...",
                position=InfoBarPosition.TOP,
                parent=self,
                duration=3000
            )
        else:
            InfoBar.error(
                title="Error",
                content="Could not open documentation link",
                position=InfoBarPosition.TOP,
                parent=self,
                duration=3000
            )

    def _validate_installation(self) -> None:
        """validate that installation files are accessible"""
        is_valid, message = validate_installation()
        
        if not is_valid:
            msg_box = QMessageBox(self)
            msg_box.setWindowTitle("Resource Error")
            msg_box.setIcon(QMessageBox.Icon.Critical)
            msg_box.setText("Textum's installation files could not be found")
            msg_box.setInformativeText(
                "The program should be launched from inside the installation folder (Desktop shortcuts still work). "
                "If the error persists, your installation might be corrupt."
            )
            msg_box.setDetailedText(f"Validation error: {message}")
            msg_box.exec()
            # exit the app after showing the error dialog
            sys.exit(1)

    def show_start_job_dialog(self, job_type="printed") -> tuple[str, str, str, str, bool, int] | None:

        dialog = StartJobDialog(self, job_type)
        if dialog.exec():
            # Check if user selected a file/folder (required)
            if not dialog.selected_path or not dialog.selected_type:
                return None
                
            return (
                dialog.selected_type,
                dialog.selected_path, 
                dialog.job_name,
                dialog.main_language,
                dialog.double_pages,
                dialog.selected_rotation
            )
        
        return None

    def _models_root(self) -> Path | None:
        if self.model_hub_controller is not None:
            return self.model_hub_controller.get_models_root()
        return None

    def _populate_combo(self, combo: ComboBox, job_type: str, selected_id: str | None) -> None:
        models_root = self._models_root()
        was_blocked = combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItem("No model selected", userData=None)
            for spec in get_models_for_job_type(job_type):
                installed = is_model_installed(spec.model_id, models_root=models_root)
                label = spec.display_name if installed else f"{spec.display_name} (not downloaded)"
                combo.addItem(label, userData=spec.model_id)

            target_idx = combo.findData(selected_id) if selected_id else 0
            combo.setCurrentIndex(target_idx if target_idx >= 0 else 0)
        finally:
            combo.blockSignals(was_blocked)

    def refresh_model_selectors(self) -> None:
        """Reload model dropdowns and installation labels without mutating settings."""
        try:
            self.settings.reload()
        except Exception:
            pass
        self._populate_combo(self.handwritten_model_combo, "handwritten", self.settings.selected_handwritten_model)
        self._populate_combo(self.printed_model_combo, "printed", self.settings.selected_printed_model)

    def _on_model_selection_changed(self, job_type: str) -> None:
        combo = self.handwritten_model_combo if job_type == "handwritten" else self.printed_model_combo
        model_id = combo.currentData()
        self.settings.set_selected_model(job_type, model_id)

    def _ensure_model_ready_for_job(self, job_type: str) -> bool:
        """Validate model selection, model installation, and YOLO before starting a job."""
        try:
            self.settings.reload()
        except Exception:
            pass
        selected = self.settings.get_selected_model(job_type)
        ready, title, message = validate_job_models(job_type, selected, models_root=self._models_root())
        if ready:
            return True

        box = MessageBox(
            title or "Model Unavailable",
            message or "Please select and download a model.",
            self.window(),
        )
        if self._open_model_hub is not None:
            box.yesButton.setText("Open Model Hub")
            box.cancelButton.setText("Close")
            place_primary_button_right(box)
            if box.exec():
                self._open_model_hub()
        else:
            box.yesButton.setText("OK")
            box.cancelButton.hide()
            box.exec()
        return False

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh_model_selectors()

    def _handle_new_job(self, job_type: str) -> None:
        if not self._ensure_model_ready_for_job(job_type):
            return
        result = self.show_start_job_dialog(job_type)
        if not result:
            return

        input_type, path, job_name, main_language, double_pages, rotation = result
        if not self.job_control_view:
            return

        selected_model = self.settings.get_selected_model(job_type)
        job_id = self.job_control_view.add_job(
            job_type,
            input_type,
            path,
            name=job_name,
            main_language=main_language,
            double_pages=double_pages,
            selected_rotation=rotation,
            model_id=selected_model,
        )
        # Reload to pick up the latest toggle state from Settings.
        self.settings.reload()
        if not self.settings.auto_start_jobs:
            InfoBar.info(
                title="Job Created",
                content="Job created and pending. Start it from the Jobs tab.",
                position=InfoBarPosition.TOP,
                parent=self,
                duration=5000,
            )
            return

        # Respect max concurrent jobs and notify if the limit is reached.
        started = self.job_controller.start_job(job_id)
        # Refresh again after start_job so the view reads "running" status
        # and arms the auto-refresh timer (add_job's refresh may have raced).
        self.job_control_view.force_immediate_refresh()
        if started:
            label = "Handwritten" if job_type == "handwritten" else "Printed"
            InfoBar.success(
                title=f"{label} Job",
                content=f"{label} job started successfully.",
                position=InfoBarPosition.TOP,
                parent=self,
                duration=5000,
            )
            return

        failure = getattr(self.job_controller, "last_start_failure_reason", None)
        if failure and failure[0] == "gpu_concurrency_limit":
            InfoBar.info(
                title="GPU Busy",
                content="Another job is already using the GPU. Your job is queued and can start once the GPU is free.",
                position=InfoBarPosition.TOP,
                parent=self,
                duration=5000,
            )
        elif failure and failure[0] != "concurrency_limit":
            InfoBar.warning(
                title=failure[0],
                content=failure[1],
                position=InfoBarPosition.TOP,
                duration=7000,
                parent=self,
            )
        else:
            try:
                self.settings.reload()
            except Exception:
                pass
            InfoBar.info(
                title="Maximum number of concurrent jobs reached",
                content="You can manually start the job later from the Jobs tab.",
                position=InfoBarPosition.TOP,
                duration=5000,
                parent=self,
            )

    def handle_printed_job(self) -> None:
        self._handle_new_job("printed")

    def handle_handwritten_job(self) -> None:
        self._handle_new_job("handwritten")
