from qfluentwidgets import (
    FluentWindow,
    PlainTextEdit,
    FluentIcon,
    PushButton,
    ComboBox,
    ToolButton,
    DropDownPushButton,
    RoundMenu,
    Action,
    SwitchButton,
    MessageBox,
    BodyLabel,
    InfoBar,
    InfoBarPosition,
)
from PySide6.QtWidgets import QApplication, QWidget, QHBoxLayout, QVBoxLayout, QGraphicsView, QGraphicsScene, QFrame, QSizePolicy, QSplitter
from PySide6.QtGui import QFontDatabase, QColor, QPainter, QPixmap, QImage, QPen, QIcon, QFontMetrics, QTransform, QSyntaxHighlighter, QTextCharFormat
from PySide6.QtCore import Qt, QSize, QRegularExpression, QTimer, QThread, Signal
from qfluentwidgets.common import font as qfont
import os
from copy import deepcopy
from app.models.settings import Settings
from app.models.model_registry import validate_engine_ready
from app.models.job_result import load_job, save_job, build_fresh_page_result, line_groups_to_line_map, line_map_to_line_groups, sync_live_line_groups, normalize_ocr_diagnostics
from app.views.card_style import install_frameless_window_border, place_primary_button_right
from app.views.export_dialog import choose_export_path_and_format
from app.controller.export import export_single_page_data, export_pages_data, convert_review_pages_to_export_data
from app.utils.resource_path import get_resource_path
from app.utils.ocr_integrity import result_signature
from app.utils.gpu_resource_manager import cpu_fallback_notifications, cuda_fault_reason, ocr_execution_slot
from app.utils.log_context import set_job_id, reset_job_id


class _PageReprocessWorker(QThread):
    succeeded = Signal(dict, list)
    failed = Signal(str)
    cuda_fault = Signal(str)
    waiting_for_slot = Signal(bool)

    def __init__(self, image_path, page_id, language, job_id, engine, parent=None):
        super().__init__(parent)
        self.image_path, self.page_id = image_path, page_id
        self.language, self.job_id = language, job_id
        self.engine = engine

    def _recognize_page(self):
        args = (self.image_path, self.page_id, self.language, self.isInterruptionRequested)
        if self.engine == "kosmos-2.5":
            from app.modules.kosmos import run_kosmos_processed_page
            return run_kosmos_processed_page(*args, waiting_callback=self.waiting_for_slot.emit)
        if self.engine == "churro3b":
            from app.modules.churro3b import run_churro3b_processed_page as recognize
        else:
            from app.modules.trocr import run_trocr_processed_page as recognize
        with ocr_execution_slot(
            self.isInterruptionRequested,
            self.waiting_for_slot.emit,
            model_name=self.engine,
        ) as admitted:
            if admitted:
                return recognize(*args)
            return None

    def run(self):
        token = set_job_id(self.job_id)
        notices = []
        try:
            with cpu_fallback_notifications(lambda model, reason: notices.append({"model": model, "reason": reason}),
                                             self.cuda_fault.emit):
                result = self._recognize_page()
            if not self.isInterruptionRequested():
                if result is None:
                    raise RuntimeError("OCR did not return a result for this page.")
                self.succeeded.emit(result, notices)
        except Exception as error:
            if not self.isInterruptionRequested():
                self.failed.emit(str(error) or type(error).__name__)
        finally:
            reset_job_id(token)


class EqualsHighlighter(QSyntaxHighlighter):
    def __init__(self, parent) -> None:
        super().__init__(parent)
        self.highlight_format = QTextCharFormat()
        self.highlight_format.setBackground(QColor("#fff59d"))  # material yellow
        self.pattern = QRegularExpression(r"==([^=]+)==")

    def highlightBlock(self, text: str) -> None:
        it = self.pattern.globalMatch(text)
        while it.hasNext():
            match = it.next()
            start = match.capturedStart(1)
            length = match.capturedLength(1)
            self.setFormat(start, length, self.highlight_format)


class LineNumberArea(QWidget):
    def __init__(self, editor, image_line_label_provider=None) -> None:
        super().__init__(editor)
        self.editor = editor
        # Callback owned by JobReviewWindow that resolves editor block index
        # to a mapped OCR/image line label for the blue gutter column.
        self._image_line_label_provider = image_line_label_provider
        # set font to match editor
        self.setFont(self.editor.font())

    def sizeHint(self) -> QSize:
        return QSize(self.line_number_width(), 0)

    def line_number_width(self) -> int:
        fm = self.editor.fontMetrics()
        column_width = fm.horizontalAdvance("999") + 6
        gap_width = 3
        left_padding = 3
        right_padding = 4
        return left_padding + column_width + gap_width + column_width + right_padding

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(event.rect(), QColor(245, 245, 245))
        painter.setFont(self.font())
        block = self.editor.firstVisibleBlock()
        block_number = block.blockNumber()
        # The text editor paints inside its viewport (not at widget y=0).
        # Mirror that offset here so gutter baselines stay aligned.
        viewport_top = self.editor.viewport().geometry().top()
        top = viewport_top + int(self.editor.blockBoundingGeometry(block).translated(self.editor.contentOffset()).top())
        bottom = top + int(self.editor.blockBoundingRect(block).height())
        fm = self.editor.fontMetrics()
        left_padding = 3
        right_padding = 4
        column_width = fm.horizontalAdvance("999") + 6
        gap_width = 3
        editor_column_right = left_padding + column_width
        image_column_right = editor_column_right + gap_width + column_width
        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and bottom >= event.rect().top():
                number = str(block_number + 1)
                painter.setPen(Qt.gray)
                first_line_top = top
                baseline_y = top + fm.ascent()
                layout = block.layout()
                if layout is not None and layout.lineCount() > 0:
                    # Wrapped blocks can span multiple visual lines; show the
                    # number at the first line like code editors.
                    first_line = layout.lineAt(0)
                    first_line_top = top + int(first_line.y())
                    baseline_y = first_line_top + int(first_line.ascent())
                editor_x = editor_column_right - right_padding - fm.horizontalAdvance(number)
                painter.drawText(editor_x, baseline_y, number)

                image_label = ""
                if self._image_line_label_provider is not None:
                    try:
                        image_label = self._image_line_label_provider(block_number) or ""
                    except Exception:
                        image_label = ""
                if image_label:
                    # Blue column only shows OCR line mapping.
                    painter.setPen(QColor("#1f5fa5"))
                    image_x = image_column_right - right_padding - fm.horizontalAdvance(image_label)
                    painter.drawText(image_x, baseline_y, image_label)
            block = block.next()
            top = bottom
            bottom = top + int(self.editor.blockBoundingRect(block).height())
            block_number += 1

class JobReviewWindow(FluentWindow):
    cuda_fault_changed = Signal(str)

    def __init__(self, json_path: str, image_path: str | None = None, job_name: str | None = None, parent=None,
                 *, main_language: str = "Unset", job_type: str | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Job Review: {job_name}" if job_name else "Job Review")
        self.setWindowIcon(QIcon(get_resource_path("resources/branding/textum-T-icon.png")))
        install_frameless_window_border(self)
        self.navigationInterface.hide() # hide sidebar in review window
        self.json_path = json_path
        self._main_language = main_language or "Unset"
        self._job_type = job_type
        self._reprocess_worker = None
        self._reprocess_target = None
        self._reprocess_page_order = None
        self._close_after_reprocess = False
        self.image_path = image_path
        self._images_dir: str | None = None
        self.with_regions = None
        self._base_pixmap: QPixmap | None = None
        self._overlay_pixmap: QPixmap | None = None
        self._rotation_degrees: int = 0
        self._single_page_text: list[str] = []
        self._single_page_done: bool = False
        self._done_pages: list[bool] | None = None
        # v2 schema state
        self._job: dict | None = None
        self._current_line_map: list = []
        self._current_line_groups: list = []
        self._editor_lines_snapshot: list[str] = []
        self._last_live_lines: list[str] = []  # editor lines as of last line_map update
        self._line_id_to_oa_index: dict = {}  # line_id -> index in original_annotated
        # create the review page widget
        review_page = QWidget(self)
        review_page.setObjectName("reviewJob")
        root_layout = QVBoxLayout(review_page)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(8)
        content_layout = QHBoxLayout()

        # left side: text viewer with line numbers
        self._settings = Settings()
        self.text_edit = PlainTextEdit(self)
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        try:
            font.setPointSize(int(self._settings.editor_font_size))
        except Exception:
            pass
        self.text_edit.setFont(font)
        
        # add word highlighting for ==text== patterns
        self.word_highlighter = EqualsHighlighter(self.text_edit.document())
        
        # track cursor position for selective bbox display
        self._current_line_index: int = 0
        self.text_edit.textChanged.connect(self._on_text_changed)
        self.text_edit.cursorPositionChanged.connect(self._on_cursor_position_changed)
        self.text_edit.blockCountChanged.connect(self._on_block_count_changed)
        
        self.line_number_area = LineNumberArea(self.text_edit, self._image_line_label_for_block)
        self.text_edit.updateRequest.connect(self.update_line_number_area)
        self.text_edit.verticalScrollBar().valueChanged.connect(self.line_number_area.update)

        self.left_container = QWidget(self)
        left_layout = QHBoxLayout(self.left_container)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)
        left_layout.addWidget(self.line_number_area, 0)
        left_layout.addWidget(self.text_edit, 1)

        # right side: image viewer with zoom controls
        self.right_container = QWidget(self)
        right_layout = QVBoxLayout(self.right_container)
        right_layout.setContentsMargins(0, 0, 8, 8)
        right_layout.setSpacing(8)

        controls_layout = QHBoxLayout()
        controls_layout.setContentsMargins(8, 8, 8, 0)
        controls_layout.setSpacing(6)

        self.zoom_out_btn = PushButton("Zoom Out", self)
        self.zoom_out_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.zoom_out_btn.clicked.connect(self.zoom_out)
        self.zoom_in_btn = PushButton("Zoom In", self)
        self.zoom_in_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.zoom_in_btn.clicked.connect(self.zoom_in)

        self.zoom_menu_btn = DropDownPushButton(FluentIcon.ZOOM_IN, "Zoom Level", self)
        self.zoom_menu_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        zoom_menu = RoundMenu(parent=self.zoom_menu_btn)
        zoom_menu.addAction(Action(text="Fit to View", triggered=self.fit_image_to_view))
        zoom_menu.addSeparator()
        zoom_menu.addAction(Action(text="10%", triggered=lambda: self.set_zoom_percent(10)))
        zoom_menu.addAction(Action(text="25%", triggered=lambda: self.set_zoom_percent(25)))
        zoom_menu.addAction(Action(text="50%", triggered=lambda: self.set_zoom_percent(50)))
        zoom_menu.addAction(Action(text="75%", triggered=lambda: self.set_zoom_percent(75)))
        zoom_menu.addAction(Action(text="100%", triggered=lambda: self.set_zoom_percent(100)))
        zoom_menu.addAction(Action(text="150%", triggered=lambda: self.set_zoom_percent(150)))
        zoom_menu.addAction(Action(text="250%", triggered=lambda: self.set_zoom_percent(250)))
        zoom_menu.addAction(Action(text="500%", triggered=lambda: self.set_zoom_percent(500)))
        self.zoom_menu_btn.setMenu(zoom_menu)

        controls_layout.addWidget(self.zoom_out_btn)
        controls_layout.addWidget(self.zoom_in_btn)
        controls_layout.addSpacing(12)
        controls_layout.addWidget(self.zoom_menu_btn)
        # rotate controls
        self.rotate_left_btn = PushButton("Rotate Left", self)
        self.rotate_left_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rotate_left_btn.clicked.connect(self.rotate_left)
        self.rotate_right_btn = PushButton("Rotate Right", self)
        self.rotate_right_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rotate_right_btn.clicked.connect(self.rotate_right)
        controls_layout.addSpacing(12)
        controls_layout.addWidget(self.rotate_left_btn)
        controls_layout.addWidget(self.rotate_right_btn)
        controls_layout.addStretch(1)

        self.image_view = _ImageGraphicsView(self)
        right_layout.addLayout(controls_layout)
        right_layout.addWidget(self.image_view, 1)

        # top ribbon across both sides (commandbar-like)
        self.ribbon = QWidget(self)
        ribbon_layout = QHBoxLayout(self.ribbon)
        ribbon_layout.setContentsMargins(8, 6, 8, 6)
        ribbon_layout.setSpacing(8)

        self.prev_btn = ToolButton(FluentIcon.LEFT_ARROW, self)
        self.prev_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.prev_btn.setToolTip("Previous")
        self.prev_btn.clicked.connect(self._go_prev_page)
        self.page_selector = ComboBox(self)
        self.page_selector.currentIndexChanged.connect(self._on_page_changed)
        # prevent dropdown from stretching
        self.page_selector.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.page_selector.setFixedWidth(max(self.page_selector.sizeHint().width(), 150))
        self.next_btn = ToolButton(FluentIcon.RIGHT_ARROW, self)
        self.next_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.next_btn.setToolTip("Next")
        self.next_btn.clicked.connect(self._go_next_page)
        self.save_btn = PushButton("Save Progess", self)
        self.save_btn.setIcon(FluentIcon.SAVE)
        self.save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.save_btn.clicked.connect(self._save_current_page)
        self.treat_as_text_btn = PushButton(FluentIcon.SYNC, "Re-run OCR", self)
        self.treat_as_text_btn.setToolTip(
            "Run OCR again on the selected page. Printed pages bypass automatic text screening.\n\n"
            "You will be asked to confirm. A successful run replaces this page's text,\n"
            "including manual edits, and its bounding boxes. It also clears its Done state.\n"
            "This page's editor is locked during the run; other pages remain editable.\n"
            "Processing may wait for the GPU. You can cancel while waiting or processing."
        )
        self.treat_as_text_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.treat_as_text_btn.clicked.connect(self._treat_current_page_as_text)
        self.treat_as_text_btn.setEnabled(False)
        self.cancel_reprocess_btn = PushButton(FluentIcon.CLOSE, "Cancel OCR", self)
        self.cancel_reprocess_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancel_reprocess_btn.setToolTip("Stop this page's OCR at the next safe point.")
        self.cancel_reprocess_btn.clicked.connect(self._cancel_page_reprocessing)
        self.cancel_reprocess_btn.hide()
        self.mark_done_btn = PushButton("Mark page as Done", self)
        self.mark_done_btn.setIcon(FluentIcon.ACCEPT_MEDIUM)
        self.mark_done_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mark_done_btn.clicked.connect(self._toggle_done_current_page)
        self.export_btn = DropDownPushButton(FluentIcon.DOWNLOAD, "Export", self)
        self.export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        export_menu = RoundMenu(parent=self.export_btn)
        export_menu.addAction(Action(FluentIcon.DOCUMENT, 'Export current page', triggered=self._export_current_page))
        export_menu.addAction(Action(FluentIcon.DICTIONARY, 'Export all pages', triggered=self._export_all_pages))
        self.export_btn.setMenu(export_menu)

        self.font_size_btn = DropDownPushButton(FluentIcon.FONT_SIZE, "Editor Font Size", self)
        self.font_size_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        font_menu = RoundMenu(parent=self.font_size_btn)
        font_menu.addAction(Action(text="Increase Editor Font Size", triggered=lambda: self._change_editor_font_size(2)))
        font_menu.addAction(Action(text="Decrease Editor Font Size", triggered=lambda: self._change_editor_font_size(-2)))
        self.font_size_btn.setMenu(font_menu)
        self.show_boxes_switch = SwitchButton(self)
        self.show_boxes_switch.setChecked(True)  # show bboxes by default
        self.show_boxes_label = BodyLabel("Show bounding boxes", self)
        self.show_boxes_label.setAlignment(Qt.AlignVCenter)
        self.show_boxes_switch.setToolTip("Draw a box around the current line under cursor")
        self.show_boxes_switch.checkedChanged.connect(self._apply_current_image)

        # Use consistent cross-platform pixel sizing for ribbon controls.
        self.ribbon.setFixedHeight(56)
        big_font = qfont.getFont(14)
        for b in (
            self.prev_btn,
            self.page_selector,
            self.next_btn,
            self.save_btn,
            self.treat_as_text_btn,
            self.cancel_reprocess_btn,
            self.mark_done_btn,
            self.export_btn,
            getattr(self, 'font_size_btn', None),
            self.show_boxes_switch,
            self.show_boxes_label,
        ):
            if b is not None:
                b.setFont(big_font)
                b.setFixedHeight(40)

        # Keep mark_done_btn at a stable width across "Mark page as Done" / "Unmark Done"
        # without bloating Save/Export buttons and overflowing smaller laptop screens.
        fm = QFontMetrics(big_font)
        label_targets = ["Unmark Done", "Mark page as Done"]
        text_target_width = max(fm.horizontalAdvance(t) for t in label_targets)
        self.mark_done_btn.setFixedWidth(max(self.mark_done_btn.sizeHint().width(), text_target_width + 44))

        ribbon_layout.addWidget(self.prev_btn)
        ribbon_layout.addWidget(self.page_selector)
        ribbon_layout.addWidget(self.next_btn)

        divider = QFrame(self)
        divider.setFrameShape(QFrame.VLine)
        divider.setFrameShadow(QFrame.Sunken)
        divider.setFixedHeight(32)
        ribbon_layout.addSpacing(8)
        ribbon_layout.addWidget(divider)
        ribbon_layout.addSpacing(8)

        ribbon_layout.addWidget(self.save_btn)
        ribbon_layout.addWidget(self.treat_as_text_btn)
        ribbon_layout.addWidget(self.cancel_reprocess_btn)
        ribbon_layout.addWidget(self.mark_done_btn)
        ribbon_layout.addWidget(self.export_btn)
        ribbon_layout.addWidget(self.font_size_btn)

        divider2 = QFrame(self)
        divider2.setFrameShape(QFrame.VLine)
        divider2.setFrameShadow(QFrame.Sunken)
        divider2.setFixedHeight(32)
        ribbon_layout.addSpacing(8)
        ribbon_layout.addWidget(divider2)
        ribbon_layout.addSpacing(8)

        ribbon_layout.addWidget(self.show_boxes_label)
        ribbon_layout.addWidget(self.show_boxes_switch)
        ribbon_layout.addStretch(1)

        # Size window to fit the full ribbon while remaining usable on MacBook and laptop displays.
        min_width = max(1200, self.ribbon.sizeHint().width() + 24)
        min_height = 700
        self.setMinimumSize(min_width, min_height)
        try:
            target_w, target_h = max(1400, min_width), 900
            qt_app = QApplication.instance()
            screen = qt_app.primaryScreen() if qt_app is not None else None
            if screen is not None:
                avail = screen.availableGeometry()
                if avail.width() > 0 and avail.height() > 0:
                    target_w = max(min_width, min(target_w, avail.width() - 40))
                    target_h = max(min_height, min(target_h, avail.height() - 40))
            self.resize(target_w, target_h)
        except Exception:
            pass

        self.splitter = QSplitter(Qt.Horizontal, self)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(12)
        self.splitter.addWidget(self.left_container)
        self.splitter.addWidget(self.right_container)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 1)
        # default to 50/50 split
        self.splitter.setSizes([1, 1])

        content_layout.addWidget(self.splitter)
        root_layout.addWidget(self.ribbon)
        self.cuda_restart_notice = BodyLabel("", self)
        self.cuda_restart_notice.setWordWrap(True)
        self.cuda_restart_notice.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.cuda_restart_notice.setContentsMargins(12, 4, 12, 4)
        self.cuda_restart_notice.hide()
        root_layout.addWidget(self.cuda_restart_notice)
        if cuda_fault_reason() is not None:
            self._show_cuda_restart_notice(cuda_fault_reason())
        self.ocr_output_notice = BodyLabel("", self)
        self.ocr_output_notice.setWordWrap(True)
        self.ocr_output_notice.setTextFormat(Qt.PlainText)
        self.ocr_output_notice.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.ocr_output_notice.setContentsMargins(12, 4, 12, 4)
        self.ocr_output_notice.setAccessibleName("OCR output completeness notice")
        self.ocr_output_notice.hide()
        root_layout.addWidget(self.ocr_output_notice)
        self.reprocess_notice = BodyLabel("", self)
        self.reprocess_notice.setWordWrap(True)
        self.reprocess_notice.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.reprocess_notice.setContentsMargins(12, 4, 12, 4)
        self.reprocess_notice.hide()
        root_layout.addWidget(self.reprocess_notice)
        root_layout.addLayout(content_layout, 1)
        review_page.setLayout(root_layout)
        # add as a single subinterface
        self.addSubInterface(review_page, FluentIcon.DOCUMENT, "JSON Review")
        self._pages: list[dict] | None = None
        self._current_page_index: int = 0
        self._splitter_inited: bool = False
        self._initialization_complete: bool = False
        self._initial_load_started: bool = False
        self._is_closing: bool = False
        self._fit_retry_timer = self._create_single_shot_timer(self._retry_fit_image_to_view)
        self._overlay_timer = self._create_single_shot_timer(self._compute_overlay_delayed)
        self._help_dialog_timer = self._create_single_shot_timer(self._show_review_help_dialog)
        
        # show loading message immediately
        self.text_edit.setPlainText("Loading job data...")
        self.image_view.set_placeholder_text("Loading image...")

    def _create_single_shot_timer(self, handler) -> QTimer:
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(handler)
        return timer

    def _start_initial_load(self) -> None:
        if self._is_closing or self._initialization_complete:
            return
        self._initialize_content(self.json_path)

    def _schedule_overlay_update(self, delay_ms: int = 200) -> None:
        self._overlay_timer.stop()
        self._overlay_timer.start(delay_ms)

    def _schedule_fit_image_to_view(self, delay_ms: int = 0) -> None:
        if self._is_closing:
            return
        self._fit_retry_timer.stop()
        self._fit_retry_timer.start(delay_ms)

    def _retry_fit_image_to_view(self) -> None:
        if not self._is_closing:
            self.fit_image_to_view()

    def _initialize_content(self, json_path: str) -> None:
        """initialize content in stages to improve perceived performance"""
        try:
            self.load_json_fast(json_path)
            self._initialize_ui_components()
            self._initialize_images()
        except Exception as e:
            self.text_edit.setPlainText(f"Error loading job: {e}")
            self.image_view.set_placeholder_text("Error loading image")

    def _initialize_ui_components(self) -> None:
        """setup UI components like page selector"""
        if self._pages and len(self._pages) > 0:
            self._populate_pages_selector()

    def _initialize_images(self) -> None:
        """load and display images"""
        try:
            if self._pages and len(self._pages) > 0:
                self._apply_page(0)
            else:
                self.load_images(self.image_path)
            self._initialization_complete = True
        except Exception as e:
            self.image_view.set_placeholder_text(f"Failed to load image: {e}")

    def _choose_export_path_and_format(self, scope_label: str, default_suffix: str = ""):
        return choose_export_path_and_format(self, scope_label)

    def _export_current_page(self) -> None:
        target = self._choose_export_path_and_format("current page", default_suffix=f"page{self._current_page_index + 1}")
        if not target:
            return
        path, fmt, include_markers = target
        lines = self._get_editor_lines()
        success, message = export_single_page_data(lines, path, fmt, include_markers)
        if success:
            box = MessageBox("Export complete", message, self)
            box.cancelButton.hide()
            place_primary_button_right(box)
            box.exec()
        else:
            box = MessageBox("Export failed", message, self)
            box.cancelButton.hide()
            place_primary_button_right(box)
            box.exec()

    def _export_all_pages(self) -> None:
        target = self._choose_export_path_and_format("all pages", default_suffix="all")
        if not target:
            return
        path, fmt, include_markers = target
        if self._pages:
            pages_lines = convert_review_pages_to_export_data(self._pages, self._get_editor_lines(), self._current_page_index)
        else:
            pages_lines = [list(self._get_editor_lines())]
        success, message = export_pages_data(pages_lines, path, fmt, include_markers)
        if success:
            box = MessageBox("Export complete", message, self)
            box.cancelButton.hide()
            place_primary_button_right(box)
            box.exec()
        else:
            box = MessageBox("Export failed", message, self)
            box.cancelButton.hide()
            place_primary_button_right(box)
            box.exec()

    def update_line_number_area(self, rect=None, dy: int = 0) -> None:
        if rect:
            self.line_number_area.update(0, rect.y(), self.line_number_area.width(), rect.height())
        else:
            self.line_number_area.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.line_number_area.update()
        try:
            self._update_splitter_minimums()
        except Exception:
            pass

    def load_json_fast(self, json_path: str) -> None:
        """optimized JSON loading that defers expensive operations"""
        if not json_path or not os.path.exists(json_path):
            self.text_edit.setPlainText("json file not found")
            return
        try:
            self._job = load_job(json_path)
            self._pages = self._build_pages_from_v2(json_path, self._job["pages"])
            self._done_pages = [bool(p.get("done")) for p in self._pages]
            self.with_regions = []
            if self._pages:
                self.text_edit.setPlainText("Loading page text...")
            else:
                self.text_edit.setPlainText("")
        except Exception as e:
            self.with_regions = []
            self.text_edit.setPlainText(f"error loading file: {e}")

    def _set_page_text(self, text_lines) -> None:
        """set text in the editor - can be called asynchronously for large content"""
        try:
            formatted = "\n".join(text_lines) if isinstance(text_lines, list) else str(text_lines or "")
            self.text_edit.setPlainText(formatted)
        except Exception:
            self.text_edit.setPlainText("Error formatting text content")


    def _build_pages_from_v2(self, json_path: str, page_results: list[dict]) -> list[dict]:
        """Build the internal _pages list from v2 page dicts."""
        pages: list[dict] = []
        try:
            jobs_dir = os.path.dirname(json_path)
            base_dir = os.path.dirname(jobs_dir)
            job_id = os.path.splitext(os.path.basename(json_path))[0]
            candidates = [
                os.path.join(base_dir, "processed_images", job_id),
                os.path.join(os.path.dirname(base_dir), "processed_images", job_id),
                os.path.join(Settings().working_directory, "processed_images", job_id),
            ]
            for cand in candidates:
                if os.path.isdir(cand):
                    self._images_dir = cand
                    break
        except Exception:
            self._images_dir = None

        for idx, res in enumerate(page_results):
            page_id = res.get("page_id", str(idx + 1))
            image_path = res.get("image_path", "")
            if not image_path and self._images_dir:
                candidate = os.path.join(self._images_dir, f"PAGE{page_id}.jpg")
                if os.path.isfile(candidate):
                    image_path = candidate

            if "." in page_id and len(page_id.split(".")) == 2:
                base_page, sub_page = page_id.split(".", 1)
                if sub_page == "1":
                    display_label = f"Page {base_page} (Left)"
                elif sub_page == "2":
                    display_label = f"Page {base_page} (Right)"
                else:
                    display_label = f"Page {page_id}"
            else:
                display_label = f"Page {page_id}"

            pages.append({
                "image": display_label,
                "path": image_path,
                "page_id": page_id,
                "original_annotated": res.get("original_annotated", []),
                "lines": res.get("lines", []),
                "line_map": res.get("line_map", []),
                "done": bool(res.get("done")),
            })
            if "ocr_diagnostics" in res:
                pages[-1]["ocr_diagnostics"] = normalize_ocr_diagnostics(res["ocr_diagnostics"])
        return pages

    def _populate_pages_selector(self) -> None:
        if not self._pages:
            return
        signals_were_blocked = self.page_selector.blockSignals(True)
        self.page_selector.clear()
        for idx, page in enumerate(self._pages, start=1):
            label = page.get("image") or f"Page {idx}"
            self.page_selector.addItem(label)
            # set icon if done
            try:
                page_done = None
                try:
                    page_done = bool(page.get("done"))
                except Exception:
                    page_done = None
                if page_done is None:
                    page_done = bool(self._done_pages and self._done_pages[idx-1])
                if page_done:
                    self.page_selector.setItemIcon(idx-1, FluentIcon.ACCEPT_MEDIUM.icon())
                else:
                    self.page_selector.setItemIcon(idx-1, QIcon())
            except Exception:
                pass
        if self._pages:
            self.page_selector.setCurrentIndex(min(self._current_page_index, len(self._pages) - 1))
        self.page_selector.blockSignals(signals_were_blocked)

    def _on_page_changed(self, index: int) -> None:
        if self._pages:
            if self._is_current_page_modified():
                self._prompt_save_for_current_page()
            self._apply_page(index)

    def _update_ocr_output_notice(self, page, diagnostics):
        kind = diagnostics.get("output_kind")
        if diagnostics.get("status") == "skipped":
            details = diagnostics.get("skip_details") or {}
            message = details.get("message") or "Automatic screening found no text regions to process."
            message = f"OCR skipped. {message}"
            if not self.treat_as_text_btn.isHidden():
                message += " If you can see text, select Re-run OCR."
            self.ocr_output_notice.setText(message)
            self.ocr_output_notice.show()
        elif kind in {"summary", "partial"} or diagnostics.get("truncated"):
            message = ("Truncated partial output" if kind == "partial" or diagnostics.get("truncated")
                       else "Summary output")
            message += " — not a full transcription."
            if not page.get("original_annotated"):
                message += " No bounding boxes are available."
            self.ocr_output_notice.setText(message)
            self.ocr_output_notice.show()
        else:
            self.ocr_output_notice.clear()
            self.ocr_output_notice.hide()

    def _apply_page(self, index: int) -> None:
        if not self._pages:
            return
        index = max(0, min(len(self._pages) - 1, index))
        self._overlay_timer.stop()
        self._current_page_index = index
        page = self._pages[index]
        self._update_reprocess_controls()
        oa = page.get("original_annotated") or []
        self.with_regions = oa
        # build line_id → index-in-original_annotated lookup for bbox display
        self._line_id_to_oa_index = {entry["line_id"]: i for i, entry in enumerate(oa) if isinstance(entry, dict) and "line_id" in entry}
        # Keep both representations:
        # - flat map for writing json job schema to disk
        # - grouped map for robust live combine/split tracking in review view
        self._current_line_map = list(page.get("line_map") or [])
        self._current_line_groups = line_map_to_line_groups(self._current_line_map)
        self._editor_lines_snapshot = list(page.get("lines") or [])
        self._last_live_lines = list(self._editor_lines_snapshot)
        img_path = page.get("path")
        self.load_images(img_path)
        self._set_page_text(self._editor_lines_snapshot)
        # update toggle button label
        try:
            done = bool(self._done_pages[index]) if self._done_pages is not None else False
            self._update_mark_done_button(done)
        except Exception:
            pass

    def _update_mark_done_button(self, done: bool) -> None:
        self.mark_done_btn.setText("Unmark Done" if done else "Mark page as Done")

    def _image_line_label_for_block(self, block_number: int) -> str:
        if not self._current_line_groups or not (0 <= block_number < len(self._current_line_groups)):
            return ""
        group = self._current_line_groups[block_number]
        if len(group) == 1 and isinstance(group[0], int):
            return str(group[0] + 1)
        return ""

    def _get_editor_lines(self) -> list[str]:
        """Read editor content block-by-block to preserve all blank lines."""
        doc = self.text_edit.document()
        block_count = doc.blockCount()
        return [doc.findBlockByNumber(i).text() for i in range(block_count)]

    def _is_current_page_modified(self) -> bool:
        current_lines = self._get_editor_lines()
        if self._pages:
            page = self._pages[self._current_page_index]
            original = page.get("lines", [])
            # An untouched empty Qt document has one empty block; a skipped
            # v2 page has zero lines. Do not turn that into an unsolicited edit.
            if not original and current_lines == [""]:
                return False
            return list(original) != list(current_lines)
        else:
            return list(self._single_page_text) != list(current_lines)

    def _prompt_save_for_current_page(self) -> None:
        box = MessageBox("Unsaved changes", "Do you want to save your changes to this page? Unsaved changes will be lost.", self)
        try:
            box.yesButton.setText("Save")
            box.cancelButton.setText("Don't save")
            place_primary_button_right(box)
        except Exception:
            pass
        if box.exec():
            self._save_current_page()

    def _toggle_done_current_page(self) -> None:
        if self._current_page_is_reprocessing():
            return
        # multipage
        if self._pages:
            idx = self._current_page_index
            current = bool(self._done_pages[idx]) if self._done_pages is not None else False
            new_val = not current
            if not self._save_review_page(idx, done=new_val):
                return
            if self._done_pages is not None:
                self._done_pages[idx] = new_val
            self._pages[idx]["done"] = new_val
            self._update_mark_done_button(new_val)
            try:
                if new_val:
                    self.page_selector.setItemIcon(idx, FluentIcon.ACCEPT_MEDIUM.icon())
                else:
                    self.page_selector.setItemIcon(idx, QIcon())
            except Exception:
                pass
            return
        return

    def _save_current_page(self) -> None:
        if self._current_page_is_reprocessing():
            return
        try:
            if self._pages:
                self._refresh_live_line_map(force_realign=True)
                idx = self._current_page_index
                new_lines = self._get_editor_lines()
                # Schema is intentionally flat; grouped live state must be
                # collapsed before writing to disk.
                self._current_line_map = line_groups_to_line_map(self._current_line_groups)
                if not self._save_review_page(idx, lines=new_lines, line_map=list(self._current_line_map)):
                    return
                # update in-memory state
                self._pages[idx]["lines"] = new_lines
                self._pages[idx]["line_map"] = list(self._current_line_map)
                self._editor_lines_snapshot = new_lines
                self._last_live_lines = new_lines
        except Exception as error:
            InfoBar.error(title="Could not save page", content=str(error),
                          position=InfoBarPosition.TOP, parent=self, duration=6000)

    def _save_review_page(self, index, **changes):
        if self._job is None:
            return False
        pages = list(self._job["pages"])
        pages[index] = {**pages[index], **changes}
        updated = {**self._job, "pages": pages}
        try:
            warning = save_job(self.json_path, updated)
        except Exception as error:
            InfoBar.error(title="Could not save page", content=str(error),
                          position=InfoBarPosition.TOP, parent=self, duration=6000)
            return False
        self._job = updated
        self._show_integrity_save_warning(warning)
        return True

    def _show_integrity_save_warning(self, warning):
        if warning:
            InfoBar.warning(title="Integrity metadata unavailable", content=warning,
                            position=InfoBarPosition.TOP, parent=self, duration=8000)

    def _current_page_is_reprocessing(self):
        return (self._reprocess_target is not None and bool(self._pages)
                and self._pages[self._current_page_index]["page_id"] == self._reprocess_target["page_id"])

    def _update_reprocess_controls(self):
        page = self._pages[self._current_page_index] if self._pages else {}
        diagnostics = page.get("ocr_diagnostics") or {}
        reprocessing = self._reprocess_worker is not None
        self.treat_as_text_btn.setVisible(not reprocessing)
        self.treat_as_text_btn.setEnabled(bool(page))
        self.cancel_reprocess_btn.setVisible(reprocessing)
        self._update_ocr_output_notice(page, diagnostics)
        locked = self._current_page_is_reprocessing()
        self.text_edit.setReadOnly(locked)
        self.save_btn.setEnabled(not locked)
        self.mark_done_btn.setEnabled(not locked)

    def active_reprocess_models(self) -> set[str]:
        """Return model IDs currently used by an active page reprocess worker."""
        if self._reprocess_worker is None or not self._reprocess_worker.isRunning():
            return set()
        engine = getattr(self._reprocess_worker, "engine", None)
        return ({engine, "yolo"} if engine else {"yolo"})

    def _page_ocr_engine(self, page):
        engine = (page.get("ocr_diagnostics") or {}).get("engine")
        if engine:
            return engine
        job_type = self._job_type or ((self._job or {}).get("ocr_diagnostics") or {}).get("job_type")
        if job_type == "handwritten":
            return getattr(Settings(), "selected_handwritten_model", None)
        return getattr(Settings(), "selected_printed_model", None) or "kosmos-2.5"

    def _treat_current_page_as_text(self):
        if self._reprocess_worker is not None or not self._pages:
            return
        page = self._pages[self._current_page_index]
        image_path = page.get("path")
        if not image_path or not os.path.isfile(image_path):
            self._show_reprocess_error("The processed page image could not be found.")
            return
        engine = self._page_ocr_engine(page)
        ready, fail_title, fail_msg = validate_engine_ready(engine)
        if not ready:
            self._show_reprocess_error(f"{fail_title}: {fail_msg}")
            return
        message = ("If OCR succeeds, it will replace this page's text, including any manual edits, "
                   "and its bounding boxes. It will also clear the page's Done state. "
                   "The editor for this page will be locked until the run finishes. "
                   "You can still review and edit other pages. "
                   "Cancellation or OCR failure leaves this page's text intact.")
        if engine == "kosmos-2.5":
            message += "\n\nOCR will bypass automatic text screening for this page."
        box = MessageBox("Re-run OCR on this page?", message, self)
        box.yesButton.setText("Re-run OCR")
        place_primary_button_right(box)
        if not box.exec():
            return
        try:
            saved = load_job(self.json_path)
            order = [p["page_id"] for p in saved["pages"]]
            if order != [p["page_id"] for p in self._job["pages"]]:
                raise RuntimeError("The page order changed on disk. Reload before reprocessing.")
            matches = [p for p in saved["pages"] if p["page_id"] == page["page_id"]]
            if len(matches) != 1 or matches[0] != self._job["pages"][self._current_page_index]:
                raise RuntimeError("The selected page changed on disk or has an ambiguous identity. Reload before reprocessing.")
            # Preserve manually entered text until success, but never overwrite
            # an external target edit just to establish the worker snapshot.
            if self._is_current_page_modified():
                # Keep unrelated disk edits when persisting the local target edit.
                self._job = saved
                self._save_current_page()
                saved = load_job(self.json_path)
                matches = [p for p in saved["pages"] if p["page_id"] == page["page_id"]]
                if len(matches) != 1 or matches[0] != self._job["pages"][self._current_page_index]:
                    raise RuntimeError("Could not save the current edits. OCR was not started.")
            self._reprocess_target = deepcopy(matches[0])
            self._reprocess_page_order = order
        except Exception as error:
            self._show_reprocess_error(str(error))
            return
        worker = _PageReprocessWorker(image_path, page["page_id"], self._main_language,
                                      os.path.splitext(os.path.basename(self.json_path))[0], engine, self)
        self._reprocess_worker = worker
        self.page_selector.setItemIcon(self._current_page_index, FluentIcon.SYNC.icon())
        worker.succeeded.connect(self._accept_reprocessed_page)
        worker.failed.connect(self._show_reprocess_error)
        worker.cuda_fault.connect(self._show_cuda_restart_notice)
        worker.waiting_for_slot.connect(self._show_reprocess_wait)
        worker.finished.connect(self._finish_page_reprocessing)
        self._update_reprocess_controls()
        self._show_reprocess_wait(False)
        self.reprocess_notice.show()
        worker.start()

    def _cancel_page_reprocessing(self):
        if self._reprocess_worker is not None:
            self._reprocess_worker.requestInterruption()
            self._set_reprocess_notice(f"Cancelling OCR for {self._reprocess_page_label()}…")
            self.cancel_reprocess_btn.setEnabled(False)

    def is_reprocessing(self):
        return self._reprocess_worker is not None

    def _reprocess_page_label(self):
        page_id = self._reprocess_target["page_id"]
        return next(page["image"] for page in self._pages if page["page_id"] == page_id)

    def _set_reprocess_notice(self, status):
        self.reprocess_notice.setText(
            f"{status} Its editor is locked until the run finishes. "
            "You can review and edit other pages."
        )

    def _show_reprocess_wait(self, waiting):
        if self._reprocess_worker is not None and not self._reprocess_worker.isInterruptionRequested():
            page = self._reprocess_page_label()
            self._set_reprocess_notice(f"Waiting for GPU to reprocess {page}…" if waiting
                                       else f"Reprocessing {page}…")

    def _accept_reprocessed_page(self, result, notices):
        if self._close_after_reprocess or self._reprocess_worker.isInterruptionRequested():
            return
        try:
            target = self._reprocess_target
            if result.get("error"):
                raise RuntimeError(str(result["error"]))
            if result.get("page_id") != target["page_id"]:
                raise RuntimeError("OCR returned a different page identity.")
            signature = result_signature(self.json_path)
            latest = load_job(self.json_path)
            if [p["page_id"] for p in latest["pages"]] != self._reprocess_page_order:
                raise RuntimeError("The page order changed while OCR was running. Reload before retrying.")
            matches = [i for i, p in enumerate(latest["pages"]) if p["page_id"] == target["page_id"]]
            if len(matches) != 1 or latest["pages"][matches[0]] != target:
                raise RuntimeError("The selected page changed while OCR was running. Nothing was replaced; reload before retrying.")
            replacement = build_fresh_page_result(target["page_id"], target["image_path"] or self._reprocess_worker.image_path,
                                                   result.get("lines") or [], result.get("original_annotated") or [])
            if "line_map" in result:
                replacement["line_map"] = deepcopy(result["line_map"])
            old = target.get("ocr_diagnostics") or {}
            diagnostics = normalize_ocr_diagnostics(result.get("ocr_diagnostics"))
            if diagnostics["engine"] != self._reprocess_worker.engine or diagnostics["status"] != "processed":
                raise RuntimeError("OCR did not return a processed page from the selected engine.")
            diagnostics["manual_override"] = True
            for key in ("skip_reason", "skip_details"):
                if key in old:
                    diagnostics[key] = deepcopy(old[key])
            events = deepcopy(old.get("recovery_events") or []) + diagnostics.get("recovery_events", [])
            if events:
                diagnostics["recovery_events"] = events
            replacement["ocr_diagnostics"] = diagnostics
            latest["pages"][matches[0]] = replacement
            if notices:
                latest.setdefault("ocr_diagnostics", {}).setdefault("cpu_fallbacks", []).extend(notices)
            if result_signature(self.json_path) != signature:
                raise RuntimeError("Job results changed during the save. Reload before retrying.")
            # Shared writer also refreshes the sidecar without recapturing counts.
            warning = save_job(self.json_path, latest)
            self._job = latest
            # Update only the selected page; do not replace a different page's
            # currently unsaved editor text, live maps or cursor/zoom state.
            index = next(i for i, p in enumerate(self._pages) if p["page_id"] == target["page_id"])
            updated = self._build_pages_from_v2(self.json_path, [replacement])[0]
            self._pages[index] = updated
            self._done_pages[index] = False
            if self._current_page_index == index:
                self._apply_page(index)
            self._show_integrity_save_warning(warning)
        except Exception as error:
            self._show_reprocess_error(str(error))

    def _show_reprocess_error(self, message):
        if self._close_after_reprocess:
            return
        box = MessageBox("Page OCR failed", message, self)
        box.cancelButton.hide()
        place_primary_button_right(box)
        box.exec()

    def _show_cuda_restart_notice(self, reason):
        self.cuda_restart_notice.setText(f"CUDA is disabled after a context fault. OCR continues on CPU; "
                                        f"restart the app to restore GPU use. {reason}")
        self.cuda_restart_notice.show()
        self.cuda_fault_changed.emit(reason)

    def _finish_page_reprocessing(self):
        worker = self._reprocess_worker
        target_id = self._reprocess_target["page_id"]
        for index, page in enumerate(self._pages or []):
            if page["page_id"] == target_id:
                icon = FluentIcon.ACCEPT_MEDIUM.icon() if self._done_pages[index] else QIcon()
                self.page_selector.setItemIcon(index, icon)
                break
        self._reprocess_worker = None
        self._reprocess_target = None
        self._reprocess_page_order = None
        worker.deleteLater()
        self.reprocess_notice.hide()
        self.cancel_reprocess_btn.setEnabled(True)
        self._update_reprocess_controls()
        if self._close_after_reprocess:
            self.close()

    def closeEvent(self, event) -> None:
        if self._reprocess_worker is not None:
            # Never destroy a running QThread or block the UI waiting on inference.
            self._close_after_reprocess = True
            self._cancel_page_reprocessing()
            event.ignore()
            return
        self._is_closing = True
        self._fit_retry_timer.stop()
        self._overlay_timer.stop()
        self._help_dialog_timer.stop()
        try:
            if self._is_current_page_modified():
                self._prompt_save_for_current_page()
        finally:
            super().closeEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        # ensure default 50/50 split on first show only
        if not self._splitter_inited and hasattr(self, 'splitter'):
            total = max(1, self.splitter.width())
            left = total // 2
            right = total - left
            self.splitter.setSizes([left, right])
            self._splitter_inited = True
        try:
            self._update_splitter_minimums()
        except Exception:
            pass
        if not self._initial_load_started:
            self._initial_load_started = True
            self._start_initial_load()
        
        # try to fit image to view now that window is properly shown
        if self._base_pixmap is not None and self._initialization_complete:
            self._schedule_fit_image_to_view()
            
        # show help dialog on first launch
        self._help_dialog_timer.start(100)

    def _update_splitter_minimums(self) -> None:
        if not hasattr(self, 'splitter'):
            return
        total_width = max(1, self.splitter.width())
        left_min = max(1, total_width // 3)
        right_min = max(1, int(total_width / 2.2))
        if hasattr(self, 'left_container'):
            self.left_container.setMinimumWidth(left_min)
        if hasattr(self, 'right_container'):
            self.right_container.setMinimumWidth(right_min)

    def _go_prev_page(self) -> None:
        if not self._pages:
            return
        new_index = max(0, self._current_page_index - 1)
        if new_index != self._current_page_index:
            self.page_selector.setCurrentIndex(new_index)

    def _go_next_page(self) -> None:
        if not self._pages:
            return
        new_index = min(len(self._pages) - 1, self._current_page_index + 1)
        if new_index != self._current_page_index:
            self.page_selector.setCurrentIndex(new_index)

    def load_images(self, image_path: str | None) -> None:
        """load and display the current page image"""
        self._overlay_timer.stop()
        if not image_path or not os.path.exists(image_path):
            self._base_pixmap = None
            self._overlay_pixmap = None
            self.image_view.set_placeholder_text("Image not found")
            return
        self.image_view.set_placeholder_text("Loading image...")
        self._load_image(image_path)

    def _load_image(self, image_path: str) -> None:
        """load image and refresh the view"""
        try:
            pixmap = QPixmap(image_path)
            if pixmap.isNull():
                self.image_view.set_placeholder_text("Failed to load image")
                return
                
            self._base_pixmap = pixmap
            
            # calculate fit-to-view scale immediately to avoid zoom jump
            fit_scale = self._calculate_fit_to_view_scale(pixmap)
            
            # for very large images, defer overlay and fitting
            if pixmap.width() > 3000 or pixmap.height() > 3000:
                # show image at correct scale immediately - no zoom jump
                self.image_view.set_pixmap(pixmap)
                if fit_scale is not None:
                    self.image_view.set_zoom(fit_scale)
                    
                self._finalize_large_image_loading()
            else:
                # normal sized images - process immediately with correct scale
                self._update_overlay_pixmap()
                self._apply_current_image()
                if fit_scale is not None:
                    self.image_view.set_zoom(fit_scale)
                else:
                    self.fit_image_to_view()
                
        except Exception as e:
            self.image_view.set_placeholder_text(f"Error loading image: {e}")

    def _calculate_fit_to_view_scale(self, pixmap: QPixmap) -> float | None:
        """calculate the fit-to-view scale for a pixmap - works during async loading"""
        try:
            # get current pixmap (considering rotation)
            current_pixmap = self._rotate_pixmap(pixmap)
            if current_pixmap.isNull():
                return None
                
            # get the viewport size with padding
            view_rect = self.image_view.viewport().rect()
            padding = 20
            
            # if view is not ready yet, use default window size estimation
            if view_rect.width() <= 50 or view_rect.height() <= 50:
                # estimate viewport size based on window size (accounting for UI elements)
                window_size = self.size()
                estimated_width = max(600, window_size.width() - 400)  # account for text panel
                estimated_height = max(400, window_size.height() - 200)  # account for ribbon/menus
                available_width = estimated_width - padding
                available_height = estimated_height - padding
            else:
                # use actual viewport size
                available_width = view_rect.width() - padding
                available_height = view_rect.height() - padding
            
            if available_width <= 0 or available_height <= 0:
                return None
            
            # get actual image dimensions
            img_width = current_pixmap.width()
            img_height = current_pixmap.height()
            
            if img_width <= 0 or img_height <= 0:
                return None
            
            # calculate scale factors for both dimensions
            scale_x = available_width / img_width
            scale_y = available_height / img_height
            
            # use the smaller scale to ensure complete fit
            scale = min(scale_x, scale_y)
            
            # apply size-based scale constraints (same logic as fit_image_to_view)
            if img_width > 2000 or img_height > 2000:
                # large images: allow very small scaling
                scale = max(0.005, scale)  # minimum 0.5%
            elif img_width < 500 and img_height < 500:
                # small images: allow more enlargement
                scale = min(20.0, scale)  # maximum 2000%
            else:
                # normal images: reasonable bounds
                scale = max(0.05, min(5.0, scale))  # 5% to 500%
            
            return scale
            
        except Exception:
            return None

    def _finalize_large_image_loading(self) -> None:
        """complete loading for large images - overlay and fitting"""
        try:
            self._update_overlay_pixmap()
            self._apply_current_image()
            # note: zoom was already set during initial load to avoid jump
            # but we might need to recalculate if viewport has changed
            if hasattr(self, 'image_view') and hasattr(self.image_view, 'viewport'):
                current_view_rect = self.image_view.viewport().rect()
                if current_view_rect.width() > 50 and current_view_rect.height() > 50:
                    # viewport is now available - recalculate for accuracy
                    if self._base_pixmap is not None:
                        accurate_scale = self._calculate_fit_to_view_scale(self._base_pixmap)
                        if accurate_scale is not None:
                            self.image_view.set_zoom(accurate_scale)
        except Exception:
            pass

    def zoom_in(self) -> None:
        self.image_view.adjust_zoom(1.25)

    def zoom_out(self) -> None:
        self.image_view.adjust_zoom(0.8)

    def rotate_left(self) -> None:
        self._rotation_degrees = (self._rotation_degrees - 90) % 360
        self._apply_current_image()

    def rotate_right(self) -> None:
        self._rotation_degrees = (self._rotation_degrees + 90) % 360
        self._apply_current_image()

    def set_zoom_percent(self, percent: int) -> None:
        # use the image view's actual min/max scale values
        min_scale = getattr(self.image_view, '_min_scale', 0.005)
        max_scale = getattr(self.image_view, '_max_scale', 20.0)
        min_p = int(min_scale * 100)
        max_p = int(max_scale * 100)
        scale = max(min_p, min(max_p, percent)) / 100.0
        self.image_view.set_zoom(scale)
    
    def fit_image_to_view(self) -> None:
        """fit the current image to view with some padding"""
        self._fit_retry_timer.stop()
        if self._base_pixmap is None:
            return
        
        # avoid expensive fitting during initialization
        if not getattr(self, '_initialization_complete', False):
            return
        
        # get current pixmap (considering rotation)
        current_pixmap = self._rotate_pixmap(self._base_pixmap)
        if current_pixmap.isNull():
            return
            
        # get the viewport size with padding
        view_rect = self.image_view.viewport().rect()
        padding = 20
        
        # if view is not ready yet, try again later
        if view_rect.width() <= 50 or view_rect.height() <= 50:
            self._schedule_fit_image_to_view(100)
            return
        
        # calculate available space
        available_width = view_rect.width() - padding
        available_height = view_rect.height() - padding
        
        if available_width <= 0 or available_height <= 0:
            return
        
        # get actual image dimensions
        img_width = current_pixmap.width()
        img_height = current_pixmap.height()
        
        if img_width <= 0 or img_height <= 0:
            return
        
        # calculate scale factors for both dimensions
        scale_x = available_width / img_width
        scale_y = available_height / img_height
        
        # use the smaller scale to ensure complete fit
        scale = min(scale_x, scale_y)
        
        # for very large images, don't enforce minimum scale
        # for very small images, don't enforce maximum scale
        if img_width > 2000 or img_height > 2000:
            # large images: allow very small scaling
            scale = max(0.005, scale)  # minimum 0.5%
        elif img_width < 500 and img_height < 500:
            # small images: allow more enlargement
            scale = min(20.0, scale)  # maximum 2000%
        else:
            # normal images: reasonable bounds
            scale = max(0.05, min(5.0, scale))  # 5% to 500%
        
        # apply the calculated scale
        self.image_view._scale_factor = scale
        self.image_view._apply_transform()
        
        # center the image in the view
        if self.image_view._pixmap_item:
            self.image_view.centerOn(self.image_view._pixmap_item)

    # image overlay helpers
    def _apply_current_image(self) -> None:
        if self._base_pixmap is None:
            return
        show_overlay = False
        try:
            show_overlay = bool(self.show_boxes_switch.isChecked())
        except Exception:
            show_overlay = False
        target = self._overlay_pixmap if (show_overlay and self._overlay_pixmap is not None) else self._base_pixmap
        target = self._rotate_pixmap(target)
        # use update_pixmap to preserve viewport position and zoom when zoomed in
        self.image_view.update_pixmap(target, preserve_zoom=True)

    def _update_overlay_pixmap(self) -> None:
        """update overlay pixmap - optimized for images with many regions"""
        if self._base_pixmap is None or not self.with_regions:
            self._overlay_timer.stop()
            self._overlay_pixmap = None
            return
            
        # for images with many regions, defer overlay computation
        if len(self.with_regions) > 500:
            # skip overlay for very complex images to improve performance
            self._overlay_timer.stop()
            self._overlay_pixmap = None
            return
        elif len(self.with_regions) > 100:
            self._schedule_overlay_update(200)
            return
        
        # compute overlay immediately for simple images
        self._overlay_timer.stop()
        self._overlay_pixmap = self._compose_overlay_pixmap(self._base_pixmap, self.with_regions)

    def _compute_overlay_delayed(self) -> None:
        """compute overlay with delay for performance"""
        try:
            if self._base_pixmap is not None and self.with_regions:
                self._overlay_pixmap = self._compose_overlay_pixmap(self._base_pixmap, self.with_regions)
                # refresh display if overlay toggle is on
                if hasattr(self, 'show_boxes_switch') and self.show_boxes_switch.isChecked():
                    self._apply_current_image()
        except Exception:
            pass

    def _compose_overlay_pixmap(self, base_pixmap: QPixmap, regions) -> QPixmap:
        image = QImage(base_pixmap.toImage())
        painter = QPainter()
        painter.begin(image)
        try:
            # scale pen width based on image dimensions
            img_dimension = min(image.width(), image.height())
            pen_width = max(3, int(img_dimension * 0.002))  # 0.2% of smaller dimension, min 3px
            pen = QPen(QColor(255, 0, 0))
            pen.setWidth(pen_width)
            painter.setPen(pen)
            if isinstance(regions, list):
                # only draw bounding box for the current line
                try:
                    if 0 <= self._current_line_index < len(regions):
                        item = regions[self._current_line_index]
                        bbox = item.get('bbox') if isinstance(item, dict) else None
                        if bbox and len(bbox) == 4:
                            x0, y0, x1, y1 = [int(v) for v in bbox]
                            if x1 > x0 and y1 > y0:
                                painter.drawRect(x0, y0, x1 - x0, y1 - y0)
                except Exception:
                    pass
        finally:
            painter.end()
        return QPixmap.fromImage(image)

    def _rotate_pixmap(self, pixmap: QPixmap) -> QPixmap:
        if not pixmap or self._rotation_degrees % 360 == 0:
            return pixmap
        t = QTransform()
        t.rotate(self._rotation_degrees)
        return pixmap.transformed(t, Qt.SmoothTransformation)

    def _apply_editor_font_size(self, point_size: int) -> None:
        try:
            bounded = max(8, min(32, int(point_size)))
        except Exception:
            bounded = 12
        f = self.text_edit.font()
        if f.pointSize() != bounded:
            f.setPointSize(bounded)
            self.text_edit.setFont(f)
            try:
                self.line_number_area.setFont(f)
                self.line_number_area.updateGeometry()
            except Exception:
                pass
            try:
                self.update_line_number_area()
            except Exception:
                pass
        try:
            self._settings.editor_font_size = bounded
        except Exception:
            pass

    def _change_editor_font_size(self, delta: int) -> None:
        try:
            current = self.text_edit.font().pointSize()
            if current <= 0:
                current = int(self._settings.editor_font_size)
        except Exception:
            current = 12
        self._apply_editor_font_size(current + int(delta))

    def _refresh_live_line_map(self, force_realign: bool = False) -> None:
        """Keep the live editor line_map aligned with the current document state.

        Text edits that do not change the number of lines should not affect bbox
        ownership, but we still update _last_live_lines so later insert/delete
        operations diff against the latest text rather than stale content.
        """
        if not self._pages:
            return
        new_lines = self._get_editor_lines()
        # textChanged/blockCountChanged/cursorPositionChanged can fire in an
        # unknown order. Re-sync from current document state each time.
        self._current_line_groups, self._last_live_lines = sync_live_line_groups(
            self._last_live_lines,
            self._current_line_groups,
            new_lines,
            force_realign=force_realign,
        )
        self._current_line_map = line_groups_to_line_map(self._current_line_groups)
        try:
            self.line_number_area.update()
        except Exception:
            pass

    def _on_text_changed(self) -> None:
        try:
            self._refresh_live_line_map(force_realign=False)
        except Exception:
            pass

    def _on_block_count_changed(self, _new_count: int = 0) -> None:
        """Keep _current_line_map in sync with the editor as lines are inserted/deleted."""
        try:
            self._refresh_live_line_map(force_realign=True)
        except Exception:
            pass

    def _on_cursor_position_changed(self) -> None:
        """update current line index and refresh overlay if bounding boxes are shown"""
        try:
            self._refresh_live_line_map(force_realign=True)
            cursor = self.text_edit.textCursor()
            block_number = cursor.blockNumber()
            # Resolve editor block → original_annotated index via live line groups.
            if self._current_line_groups and 0 <= block_number < len(self._current_line_groups):
                group = self._current_line_groups[block_number]
                # Draw a bbox only when this editor line maps to exactly one
                # source OCR line_id. If multiple OCR lines were merged into
                # one editor line, there is no single unambiguous bbox to use.
                line_id = group[0] if len(group) == 1 and group[0] is not None else None
                new_line_index = self._line_id_to_oa_index.get(line_id, -1) if line_id is not None else -1
            else:
                new_line_index = -1  # no OCR bbox for this line
            if new_line_index != self._current_line_index:
                self._current_line_index = new_line_index
                # only refresh overlay if bounding boxes are currently being shown
                if self.show_boxes_switch.isChecked() and self._base_pixmap is not None:
                    self._update_overlay_pixmap()
                    self._apply_current_image()
        except Exception:
            pass

    def _show_review_help_dialog(self) -> None:
        """show first launch info dialog about yellow marked words"""
        if not self._settings.show_review_help_dialog:
            return
            
        message = (
            "If you selected a language during job creation, a dictionary post-processing was applied.\n"
            "The yellow marked words were not recognized by the language dictionary.\n"
            "They can be removed by removing the enclosing equal signs (==).\n\n"
            "Example: ==unknownword== becomes unknownword\n\n"
            "Line number columns:\n"
            "- Left gray column: text editor line number.\n"
            "- Right blue column: mapped image/OCR line number."
        )
        
        box = MessageBox("Review Help", message, self)
        box.cancelButton.setText("Don't show this again")
        box.yesButton.setText("OK")
        place_primary_button_right(box)

        # connect the cancel button to disable future dialogs
        def on_dont_show_again():
            self._settings.show_review_help_dialog = False
            
        box.cancelButton.clicked.connect(on_dont_show_again)
        box.exec()


class _ImageGraphicsView(QGraphicsView):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = None
        self._scale_factor = 1.0
        self._wheel_step = 1.05
        self._min_scale = 0.005  # 0.5% minimum for very large images
        self._max_scale = 20.0   # 2000% maximum for very small images
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setRenderHints(self.renderHints() | QPainter.Antialiasing | QPainter.SmoothPixmapTransform)

        # create checkered background pattern
        self._create_checkered_background()

        self._placeholder = BodyLabel("", self)
        self._placeholder.setAlignment(Qt.AlignCenter)
        self._placeholder.hide()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._placeholder.isVisible():
            self._placeholder.setGeometry(self.viewport().rect())

    def _create_checkered_background(self) -> None:
        """create a grey checkered background pattern for transparent-like appearance"""
        # create a small checkered pattern (8x8 pixels)
        checker_size = 32
        pattern_size = checker_size * 2

        # create image for the pattern
        pattern_image = QImage(pattern_size, pattern_size, QImage.Format_RGB32)

        # colors for the checker pattern
        light_grey = QColor(200, 200, 200)  # light grey
        dark_grey = QColor(150, 150, 150)   # darker grey

        painter = QPainter(pattern_image)
        painter.fillRect(0, 0, checker_size, checker_size, light_grey)
        painter.fillRect(checker_size, 0, checker_size, checker_size, dark_grey)
        painter.fillRect(0, checker_size, checker_size, checker_size, dark_grey)
        painter.fillRect(checker_size, checker_size, checker_size, checker_size, light_grey)
        painter.end()

        # create brush from the pattern
        pattern_brush = QPixmap.fromImage(pattern_image)

        # set the scene background
        self._scene.setBackgroundBrush(pattern_brush)

    def set_placeholder_text(self, text: str) -> None:
        self._scene.clear()
        self._pixmap_item = None
        self._placeholder.setText(text)
        self._placeholder.setGeometry(self.viewport().rect())
        self._placeholder.show()

    def set_pixmap(self, pixmap: QPixmap) -> None:
        self._placeholder.hide()
        self._scene.clear()
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._pixmap_item.setTransformationMode(Qt.SmoothTransformation)
        self.set_zoom(1.0)
        self.centerOn(self._pixmap_item)

    def update_pixmap(self, pixmap: QPixmap, preserve_zoom: bool = True) -> None:
        """update pixmap without centering - preserves current viewport position"""
        if self._pixmap_item is None:
            self.set_pixmap(pixmap)
            return
        # save scrollbar positions and scale
        h_scroll = self.horizontalScrollBar().value()
        v_scroll = self.verticalScrollBar().value()
        saved_scale = self._scale_factor if preserve_zoom else 1.0
        self._placeholder.hide()
        self._scene.clear()
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._pixmap_item.setTransformationMode(Qt.SmoothTransformation)
        # apply transform
        self._scale_factor = saved_scale
        self._apply_transform()
        # restore scrollbar positions
        self.horizontalScrollBar().setValue(h_scroll)
        self.verticalScrollBar().setValue(v_scroll)

    def set_zoom(self, scale: float) -> None:
        self._scale_factor = max(self._min_scale, min(self._max_scale, scale))
        self._apply_transform()

    def adjust_zoom(self, factor: float) -> None:
        self.set_zoom(self._scale_factor * factor)

    def wheelEvent(self, event) -> None:
        delta_steps = event.angleDelta().y() / 120.0
        if delta_steps != 0:
            self.adjust_zoom(self._wheel_step ** delta_steps)
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:
        # find parent window with fit_image_to_view method
        parent = self.parent()
        while parent and not hasattr(parent, 'fit_image_to_view'):
            parent = parent.parent()
        if parent:
            parent.fit_image_to_view()
        else:
            self.set_zoom(1.0)  # fallback to 100%
        event.accept()

    def _apply_transform(self) -> None:
        self.resetTransform()
        self.scale(self._scale_factor, self._scale_factor)

    # properties for configuring zoom bounds in percent
    @property
    def max_zoom_percent(self) -> int:
        return int(round(self._max_scale * 100))

    @max_zoom_percent.setter
    def max_zoom_percent(self, value: int):
        value = max(1, value)
        self._max_scale = max(self._min_scale, value / 100.0)
        if self._scale_factor > self._max_scale:
            self.set_zoom(self._max_scale)

    @property
    def min_zoom_percent(self) -> int:
        return max(1, int(round(self._min_scale * 100)))  # ensure minimum 1%

    @min_zoom_percent.setter
    def min_zoom_percent(self, value: int):
        value = max(1, value)  # enforce minimum 1%
        self._min_scale = min(self._max_scale, value / 100.0)
        if self._scale_factor < self._min_scale:
            self.set_zoom(self._min_scale)
