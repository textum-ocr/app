from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QFileDialog, QDialog, QScrollArea, QMessageBox
import sys
from qfluentwidgets import (
    FluentIcon,
    PushButton,
    InfoBar,
    InfoBarPosition,
    CardWidget,
    MessageBox,
    PrimaryPushButton,
    LineEdit,
    ComboBox,
    SwitchButton,
    CaptionLabel,
    StrongBodyLabel,
    ImageLabel,
)
from PySide6.QtCore import Qt, QSize, QUrl
from PySide6.QtGui import QFont, QIcon, QDesktopServices
from pathlib import Path
from datetime import datetime
from app.models.model_registry import (
    get_models_for_job_type,
    is_model_installed,
    validate_job_models,
)
from app.models.settings import Settings
from app.views.card_style import create_card_meta, create_card_title, style_card
from app.views.preview_widget import ImagePreviewWidget
from app.utils.resource_path import get_resource_path, validate_installation

class StartJobDialog(QDialog):
    def __init__(self, parent=None, job_type: str = "printed") -> None:
        super().__init__(parent)
        self.job_type = job_type
        self.selected_type = None
        self.selected_path = ""
        self.job_name = ""
        self.main_language = "Unset"
        self.double_pages = False
        self.selected_rotation = 0  # for handwritten jobs
        
        self.setWindowTitle("Start New Job")
        self.setWindowIcon(QIcon(get_resource_path("resources/branding/textum-T-icon.png")))
        self.setMinimumWidth(650)  # increase width to accommodate scrollbar
        self.setMinimumHeight(500)
        self.setMaximumHeight(800)  # allow more space for preview widget
        self.setStyleSheet("#startJobDialog { background-color: transparent; }")
        
        # Create main layout for dialog
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)  # add margins to prevent scrollbar overlap
        
        # Create scroll area for form content
        scroll_area = QScrollArea(self)
        scroll_area.setWidgetResizable(True)
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll_area.setMinimumHeight(600)  # reduce height to prevent overlap
        scroll_area.setMaximumHeight(600)  # set max height to prevent overlap
        # ensure scrollbar doesn't overlap content
        scroll_area.setStyleSheet("QScrollArea { padding-right: 10px; }")
        
        # Create content widget for scroll area
        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)
        content_layout.setSpacing(15)
        content_layout.setContentsMargins(10, 10, 20, 10)  # add right margin for scrollbar
        
        # Job name section
        name_section = CardWidget(self)
        style_card(name_section)
        name_layout = QVBoxLayout(name_section)
        name_layout.setContentsMargins(16, 14, 16, 14)
        name_label = create_card_title("Job Name", self)
        name_layout.addWidget(name_label)
        
        self.name_edit = LineEdit(self)
        placeholder = f"Job {datetime.now().strftime('%d.%m.%Y %H:%M:%S')}"
        self.name_edit.setPlaceholderText(placeholder)
        name_layout.addWidget(self.name_edit)
        content_layout.addWidget(name_section)
        
        # Input type section
        input_section = CardWidget(self)
        style_card(input_section)
        input_layout = QVBoxLayout(input_section)
        input_layout.setContentsMargins(16, 14, 16, 14)
        input_label = create_card_title("Input Type", self)
        input_layout.addWidget(input_label)
        
        # Horizontal buttons for input type
        buttons_layout = QHBoxLayout()
        buttons_layout.setSpacing(8)  # add spacing between input type buttons
        self.single_image_btn = PrimaryPushButton("Single Image", self)
        self.single_image_btn.setIcon(FluentIcon.PHOTO)
        self.single_image_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.single_image_btn.clicked.connect(lambda: self.select_input_type("single_image"))
        
        self.pdf_btn = PrimaryPushButton("PDF File", self)
        self.pdf_btn.setIcon(FluentIcon.DOCUMENT)
        self.pdf_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pdf_btn.clicked.connect(lambda: self.select_input_type("pdf"))
        
        self.folder_btn = PrimaryPushButton("Image Folder", self)
        self.folder_btn.setIcon(FluentIcon.FOLDER)
        self.folder_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.folder_btn.clicked.connect(lambda: self.select_input_type("folder"))
        
        buttons_layout.addWidget(self.single_image_btn)
        buttons_layout.addSpacing(8)  # spacing between buttons
        buttons_layout.addWidget(self.pdf_btn)
        buttons_layout.addSpacing(8)  # spacing between buttons
        buttons_layout.addWidget(self.folder_btn)
        input_layout.addLayout(buttons_layout)
        
        # Path display label
        self.path_label = CaptionLabel("No file selected", self)
        self.path_label.setWordWrap(True)
        input_layout.addWidget(self.path_label)
        
        content_layout.addWidget(input_section)
        
        # Language and options section
        options_section = CardWidget(self)
        style_card(options_section)
        options_layout = QVBoxLayout(options_section)
        options_layout.setContentsMargins(16, 14, 16, 14)
        
        # Main language dropdown
        lang_layout = QHBoxLayout()
        lang_label = create_card_title("Main Language", self)
        lang_layout.addWidget(lang_label)
        
        self.language_combo = ComboBox(self)
        self.language_combo.addItems(["German", "English", "Dutch", "Unset"])
        self.language_combo.setCurrentText("Unset")
        self.language_combo.currentTextChanged.connect(self.on_language_changed)
        lang_layout.addWidget(self.language_combo)
        lang_layout.addStretch()
        options_layout.addLayout(lang_layout)
        
        # Note about Unset option
        lang_note_label = create_card_meta("Using option 'Unset' disables all unknown words recognition and highlighting.", self)
        options_layout.addWidget(lang_note_label)
        
        options_layout.addSpacing(20)

        # Double pages toggle
        double_layout = QHBoxLayout()
        double_label = create_card_title("Scan consists of double pages", self)
        self.double_pages_switch = SwitchButton(self)
        self.double_pages_switch.checkedChanged.connect(self.on_double_pages_changed)
        double_layout.addWidget(double_label)
        double_layout.addWidget(self.double_pages_switch)
        double_layout.addStretch()
        options_layout.addLayout(double_layout)
        
        # Note about double pages option
        pages_note_label3 = create_card_meta("Input files must be consistent. Do not mix single-page and double-page scans within the same file.\nThe automatic splitting may fail if:\n - The binding seam is not clearly visible.\n - The page contains vertical lines or other patterns that could resemble a binding seam.\nIf a page is not split correctly, please split it manually.", self)
        options_layout.addWidget(pages_note_label3)
        
        content_layout.addWidget(options_section)
        
        # Preview section (for all job types)
        self.preview_widget = ImagePreviewWidget(self)
        self.preview_widget.rotation_changed.connect(self._on_rotation_changed)
        content_layout.addWidget(self.preview_widget)
        
        content_layout.addStretch()
        
        # Set content widget to scroll area and add to main layout
        scroll_area.setWidget(content_widget)
        main_layout.addWidget(scroll_area)
        
        # Action buttons
        buttons_layout = QHBoxLayout()
        buttons_layout.setSpacing(20)  # increase spacing between buttons
        buttons_layout.setContentsMargins(0, 10, 0, 0)  # add top margin to separate from scroll area
        cancel_btn = PushButton("Cancel", self)
        cancel_btn.setIcon(FluentIcon.CLOSE)
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.clicked.connect(self.reject)
        
        self.start_btn = PrimaryPushButton("Start Job", self)
        self.start_btn.setIcon(FluentIcon.PLAY)
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.clicked.connect(self.start_job)
        self.start_btn.setEnabled(False)  # disabled until file is selected
        
        buttons_layout.addStretch()
        buttons_layout.addWidget(cancel_btn)
        buttons_layout.addSpacing(30)  # more spacing between cancel and start buttons
        buttons_layout.addWidget(self.start_btn)
        buttons_layout.addStretch()  # add stretch on right side too for better centering
        main_layout.addLayout(buttons_layout)
    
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
    
    def start_job(self) -> None:
        self.job_name = self.name_edit.text().strip() or self.name_edit.placeholderText()
        self.accept()


class HomeView(QWidget):
    def __init__(
        self,
        job_control_view=None,
        job_controller=None,
        model_hub_controller=None,
        open_model_hub=None,
    ) -> None:
        super().__init__()
        self.setObjectName("homeView")
        self.setStyleSheet("#homeView { background-color: transparent; }")
        self.job_control_view = job_control_view
        self.job_controller = job_controller
        self.model_hub_controller = model_hub_controller
        self._open_model_hub = open_model_hub
        self.settings = Settings()

        main_layout = QVBoxLayout(self)
        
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
        
        self.printed_button.clicked.connect(self.handle_printed_job)
        self.handwritten_button.clicked.connect(self.handle_handwritten_job)
        
        # validate installation
        self._validate_installation()

    def open_documentation(self) -> None:
        """open documentation link in browser and show info bar"""
        url = QUrl("https://textum.codeberg.page/")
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
            # Place Close on the left and Open Model Hub (primary) on the right.
            box.buttonLayout.removeWidget(box.yesButton)
            box.buttonLayout.removeWidget(box.cancelButton)
            box.buttonLayout.addWidget(box.cancelButton, 1, Qt.AlignmentFlag.AlignVCenter)
            box.buttonLayout.addWidget(box.yesButton, 1, Qt.AlignmentFlag.AlignVCenter)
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

    def handle_printed_job(self) -> None:
        if not self._ensure_model_ready_for_job("printed"):
            return
        result = self.show_start_job_dialog("printed")
        if not result:
            return
            
        input_type, path, job_name, main_language, double_pages, rotation = result

        if self.job_control_view:
            job_id = self.job_control_view.add_job("printed", input_type, path, name=job_name, main_language=main_language, double_pages=double_pages, selected_rotation=rotation)
            # reload to pick up latest toggle state from settings view
            self.settings.reload()
            if self.settings.auto_start_jobs:
                # respect max concurrent jobs; notify if limit reached
                started = self.job_controller.start_job(job_id)
                # refresh again after start_job so the view reads "running" status
                # and arms the auto-refresh timer (add_job's refresh may have raced)
                self.job_control_view.force_immediate_refresh()
                if started:
                    InfoBar.success(
                        title="Printed Job",
                        content="Printed job started successfully.",
                        position=InfoBarPosition.TOP,
                        parent=self,
                        duration=5000
                    )
                else:
                    failure = getattr(self.job_controller, "last_start_failure_reason", None)
                    if failure and failure[0] != "concurrency_limit":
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
                            parent=self
                        )
            else:
                InfoBar.info(
                    title="Job Created",
                    content="Job created and pending. Start it from the Jobs tab.",
                    position=InfoBarPosition.TOP,
                    parent=self,
                    duration=5000
                )

    def handle_handwritten_job(self) -> None:
        if not self._ensure_model_ready_for_job("handwritten"):
            return
        result = self.show_start_job_dialog("handwritten")
        if not result:
            return
            
        input_type, path, job_name, main_language, double_pages, rotation = result

        if self.job_control_view:
            job_id = self.job_control_view.add_job("handwritten", input_type, path, name=job_name, main_language=main_language, double_pages=double_pages, selected_rotation=rotation)
            # reload to pick up latest toggle state from settings view
            self.settings.reload()
            if self.settings.auto_start_jobs:
                # respect max concurrent jobs; notify if limit reached
                started = self.job_controller.start_job(job_id)
                # refresh again after start_job so the view reads "running" status
                # and arms the auto-refresh timer (add_job's refresh may have raced)
                self.job_control_view.force_immediate_refresh()
                if started:
                    InfoBar.success(
                        title="Handwritten Job",
                        content="Handwritten job started successfully.",
                        position=InfoBarPosition.TOP,
                        parent=self,
                        duration=5000
                    )
                else:
                    failure = getattr(self.job_controller, "last_start_failure_reason", None)
                    if failure and failure[0] != "concurrency_limit":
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
                            parent=self
                        )
            else:
                InfoBar.info(
                    title="Job Created",
                    content="Job created and pending. Start it from the Jobs tab.",
                    position=InfoBarPosition.TOP,
                    parent=self,
                    duration=5000
                )
