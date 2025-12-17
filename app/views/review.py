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
)
from PySide6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QGraphicsView, QGraphicsScene, QFrame, QSizePolicy, QSplitter
from PySide6.QtGui import QFont, QColor, QPainter, QPixmap, QImage, QPen, QIcon, QFontMetrics, QTransform, QSyntaxHighlighter, QTextCharFormat
from PySide6.QtCore import Qt, QSize, QRegularExpression, QTimer
import os
import json
from app.models.settings import Settings
from app.views.export_dialog import choose_export_path_and_format
from app.controller.export import export_single_page_data, export_pages_data, convert_review_pages_to_export_data
from app.utils.resource_path import get_resource_path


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
    def __init__(self, editor) -> None:
        super().__init__(editor)
        self.editor = editor
        # set font to match editor
        self.setFont(self.editor.font())

    def sizeHint(self) -> QSize:
        return QSize(self.line_number_width(), 0)

    def line_number_width(self) -> float:
        digits = 3.5
        # .5 for padding. up to 1k lines should be enough
        return self.editor.fontMetrics().horizontalAdvance('9') * digits

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(event.rect(), QColor(245, 245, 245))
        painter.setFont(self.font())
        block = self.editor.firstVisibleBlock()
        block_number = block.blockNumber()
        top = int(self.editor.blockBoundingGeometry(block).translated(self.editor.contentOffset()).top())
        bottom = top + int(self.editor.blockBoundingRect(block).height())
        fm = self.editor.fontMetrics()
        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and bottom >= event.rect().top():
                number = str(block_number + 1)
                painter.setPen(Qt.gray)
                # add left and right padding
                painter.drawText(0, top + 4, self.width(), self.editor.fontMetrics().height() + 12 , Qt.AlignRight, number)
                #painter.drawText(4, top + fm.ascent() + 1, self.width() - 8, fm.height(), Qt.AlignRight, number)
            block = block.next()
            top = bottom
            bottom = top + int(self.editor.blockBoundingRect(block).height())
            block_number += 1

class JobReviewWindow(FluentWindow):
    def __init__(self, json_path: str, image_path: str | None = None, job_name: str | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Job Review: {job_name}" if job_name else "Job Review")
        self.setWindowIcon(QIcon(get_resource_path("resources/branding/textum-T-icon.png")))
        self.setMinimumSize(1400, 900)
        try:
            self.resize(1400, 900)
        except Exception:
            pass
        self.navigationInterface.hide() # hide sidebar in review window
        self.json_path = json_path
        self.image_path = image_path
        self._images_dir: str | None = None
        self.with_regions = None
        self._base_pixmap: QPixmap | None = None
        self._overlay_pixmap: QPixmap | None = None
        self._rotation_degrees: int = 0
        self._single_page_text: list[str] = []
        self._single_page_done: bool = False
        self._done_pages: list[bool] | None = None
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
        font = QFont("monospace")
        font.setStyleHint(QFont.Monospace)
        try:
            font.setPointSize(int(self._settings.editor_font_size))
        except Exception:
            pass
        self.text_edit.setFont(font)
        
        # add word highlighting for ==text== patterns
        self.word_highlighter = EqualsHighlighter(self.text_edit.document())
        
        # track cursor position for selective bbox display
        self._current_line_index: int = 0
        self.text_edit.cursorPositionChanged.connect(self._on_cursor_position_changed)
        
        self.line_number_area = LineNumberArea(self.text_edit)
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

        # make ribbon taller and fonts bigger
        self.ribbon.setFixedHeight(56)
        big_font = self.ribbon.font()
        big_font.setPointSize(max(big_font.pointSize(), 12))
        for b in (
            self.prev_btn,
            self.page_selector,
            self.next_btn,
            self.save_btn,
            self.mark_done_btn,
            self.export_btn,
            getattr(self, 'font_size_btn', None),
            self.show_boxes_switch,
            self.show_boxes_label,
        ):
            if b is not None:
                b.setFont(big_font)
                b.setFixedHeight(44)

        # make all buttons the same width (based on natural size) without stretching to fill
        uniform_buttons = [self.save_btn, self.mark_done_btn, self.export_btn]
        max_btn_width = max(b.sizeHint().width() for b in uniform_buttons)
        fm = QFontMetrics(big_font)
        # ensure enough width for the longest potential label
        label_targets = ["Unmark Done", "Mark page as Done"]
        text_target_width = max(fm.horizontalAdvance(t) for t in label_targets)
        # add padding for icon and margins
        desired_width = max(max_btn_width, text_target_width + 48)
        for b in uniform_buttons:
            b.setFixedWidth(desired_width)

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
        root_layout.addLayout(content_layout)
        review_page.setLayout(root_layout)
        # add as a single subinterface
        self.addSubInterface(review_page, FluentIcon.DOCUMENT, "JSON Review")
        self._pages: list[dict] | None = None
        self._current_page_index: int = 0
        self._splitter_inited: bool = False
        self._initialization_complete: bool = False
        
        # show loading message immediately
        self.text_edit.setPlainText("Loading job data...")
        self.image_view.set_placeholder_text("Loading image...")
        
        # defer heavy initialization to prevent blocking
        QTimer.singleShot(50, lambda: self._initialize_content(json_path))

    def _initialize_content(self, json_path: str) -> None:
        """initialize content in stages to improve perceived performance"""
        try:
            # stage 1: load and parse JSON (can be slow for large files)
            self.load_json_fast(json_path)
            
            # stage 2: setup UI components after a brief delay
            QTimer.singleShot(10, self._initialize_ui_components)
            
            # stage 3: load image after UI is ready
            QTimer.singleShot(20, self._initialize_images)
            
        except Exception as e:
            self.text_edit.setPlainText(f"Error loading job: {e}")
            self.image_view.set_placeholder_text("Error loading image")

    def _initialize_ui_components(self) -> None:
        """setup UI components like page selector"""
        try:
            if self._pages and len(self._pages) > 0:
                self._populate_pages_selector()
        except Exception:
            pass

    def _initialize_images(self) -> None:
        """load and display images"""
        try:
            if self._pages and len(self._pages) > 0:
                self._apply_page(0)
            else:
                # single-image fallback
                self.load_images(self.image_path)
            self._initialization_complete = True
        except Exception:
            self.image_view.set_placeholder_text("Failed to load image")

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
            box.exec()
        else:
            box = MessageBox("Export failed", message, self)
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
            box.exec()
        else:
            box = MessageBox("Export failed", message, self)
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
            with open(json_path, 'r', encoding='utf-8') as f:
                content = f.read()
                
            # parse JSON data
            try:
                data = json.loads(content)
                
                # handle different data formats
                if isinstance(data, list):
                    self._pages = self._build_pages_from_sequential_list(json_path, data)
                    self._done_pages = [bool(p.get('done')) for p in self._pages]
                    self.with_regions = []
                    
                    # show first page text (defer formatting for large text)
                    if len(self._pages) > 0:
                        first_text = self._pages[0].get("text", [])
                        if len(first_text) > 1000:  # large text - show loading first
                            self.text_edit.setPlainText("Loading large text content...")
                            QTimer.singleShot(50, lambda: self._set_page_text(first_text))
                        else:
                            formatted = "\n".join(first_text) if isinstance(first_text, list) else str(first_text or "")
                            self.text_edit.setPlainText(formatted)
                    else:
                        self.text_edit.setPlainText("")
                else:
                    # single page data
                    self._pages = None
                    self._done_pages = None
                    self.with_regions = data.get("with_regions") or []
                    page_text = data.get("text", [])
                    self._single_page_done = bool(data.get("done"))
                    self._single_page_text = page_text if isinstance(page_text, list) else [str(page_text)]
                    
                    # defer large text formatting
                    if len(page_text) > 1000:
                        self.text_edit.setPlainText("Loading large text content...")
                        QTimer.singleShot(50, lambda: self._set_page_text(page_text))
                    else:
                        formatted = "\n".join(page_text) if isinstance(page_text, list) else str(page_text or "")
                        self.text_edit.setPlainText(formatted)
                    
                    # update mark button state for single-page documents
                    self._update_mark_done_button(self._single_page_done)
                    
            except Exception:
                self.with_regions = []
                self.text_edit.setPlainText(content)
                
        except Exception as e:
            self.text_edit.setPlainText(f"error loading file: {e}")

    def _set_page_text(self, text_lines) -> None:
        """set text in the editor - can be called asynchronously for large content"""
        try:
            formatted = "\n".join(text_lines) if isinstance(text_lines, list) else str(text_lines or "")
            self.text_edit.setPlainText(formatted)
        except Exception:
            self.text_edit.setPlainText("Error formatting text content")


    def _build_pages_from_sequential_list(self, json_path: str, page_results: list[dict]) -> list[dict]:
        pages: list[dict] = []
        # images in ~/.cache/textum-data/processed_images/<job_id>/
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
            # get page identifier from result or fallback to index
            page_id = res.get("page_id", str(idx + 1))
            
            # get image path from result or construct fallback
            image_path = res.get("image_path", "")
            if not image_path and self._images_dir:
                # fallback to old naming convention
                candidate = os.path.join(self._images_dir, f"PAGE{idx + 1}.jpg")
                if os.path.isfile(candidate):
                    image_path = candidate
            
            # create display label
            if "." in page_id and len(page_id.split(".")) == 2:
                # split page format like "1.1" or "1.2"
                base_page, sub_page = page_id.split(".", 1)
                if sub_page == "1":
                    display_label = f"Page {base_page} (Left)"
                elif sub_page == "2":
                    display_label = f"Page {base_page} (Right)"
                else:
                    display_label = f"Page {page_id}"
            else:
                # single page format (could be single page mode or failed split)
                display_label = f"Page {page_id}"
            
            pages.append({
                "image": display_label,
                "path": image_path,
                "page_id": page_id,
                "with_regions": res.get("with_regions", []),
                "text": res.get("text", []),
                "done": bool(res.get("done")),
            })
        return pages

    def _populate_pages_selector(self) -> None:
        if not self._pages:
            return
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

    def _on_page_changed(self, index: int) -> None:
        if self._pages:
            if self._is_current_page_modified():
                self._prompt_save_for_current_page()
            self._apply_page(index)

    def _apply_page(self, index: int) -> None:
        if not self._pages:
            return
        index = max(0, min(len(self._pages) - 1, index))
        self._current_page_index = index
        page = self._pages[index]
        self.with_regions = page.get("with_regions") or []
        img_path = page.get("path")
        self.load_images(img_path)
        # note: load_images now handles async loading with proper zoom scale
        # update overlay based on page (handled in load_images async workflow)
        # update text editor with page text
        page_text = page.get("text", [])
        if len(page_text) > 1000:  # large text - defer formatting
            self.text_edit.setPlainText("Loading page text...")
            QTimer.singleShot(50, lambda: self._set_page_text(page_text))
        else:
            formatted = "\n".join(page_text) if isinstance(page_text, list) else str(page_text or "")
            self.text_edit.setPlainText(formatted)
        # update toggle button label
        try:
            done = bool(self._done_pages[index]) if self._done_pages is not None else False
            self._update_mark_done_button(done)
        except Exception:
            pass

    def _update_mark_done_button(self, done: bool) -> None:
        self.mark_done_btn.setText("Unmark Done" if done else "Mark page as Done")

    def _get_editor_lines(self) -> list[str]:
        text = self.text_edit.toPlainText()
        return text.splitlines()

    def _is_current_page_modified(self) -> bool:
        current_lines = self._get_editor_lines()
        if self._pages:
            page = self._pages[self._current_page_index]
            original = page.get("text", [])
            return list(original) != list(current_lines)
        else:
            return list(self._single_page_text) != list(current_lines)

    def _prompt_save_for_current_page(self) -> None:
        box = MessageBox("Unsaved changes", "Do you want to save your changes to this page? Unsaved changes will be lost.", self)
        try:
            box.yesButton.setText("Save")
            box.cancelButton.setText("Don't save")
        except Exception:
            pass
        if box.exec():
            self._save_current_page()

    def _toggle_done_current_page(self) -> None:
        # multipage
        if self._pages:
            idx = self._current_page_index
            # prefer page dict key if present, fallback to list
            page_done_flag = None
            try:
                page_done_flag = bool(self._pages[idx].get('done'))
            except Exception:
                page_done_flag = None
            current = bool(self._done_pages[idx]) if (page_done_flag is None and self._done_pages is not None) else bool(page_done_flag)
            new_val = not current
            if self._done_pages is not None:
                self._done_pages[idx] = new_val
            # mirror to page dict so future reads use it
            try:
                self._pages[idx]['done'] = True if new_val else False
            except Exception:
                pass
            try:
                with open(self.json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if isinstance(data, list) and 0 <= idx < len(data):
                    if new_val:
                        data[idx]['done'] = True
                    else:
                        if 'done' in data[idx]:
                            del data[idx]['done']
                    with open(self.json_path, 'w', encoding='utf-8') as f:
                        json.dump(data, f, indent=4)
            except Exception:
                pass
            self._update_mark_done_button(new_val)
            try:
                if new_val:
                    self.page_selector.setItemIcon(idx, FluentIcon.ACCEPT_MEDIUM.icon())
                else:
                    self.page_selector.setItemIcon(idx, QIcon())
            except Exception:
                pass
            return
        # single page
        current = bool(self._single_page_done)
        new_val = not current
        self._single_page_done = new_val
        try:
            with open(self.json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, dict):
                if new_val:
                    data['done'] = True
                else:
                    if 'done' in data:
                        del data['done']
                with open(self.json_path, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=4)
        except Exception:
            pass
        self._update_mark_done_button(new_val)

    def _save_current_page(self) -> None:
        try:
            if self._pages:
                with open(self.json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if not isinstance(data, list):
                    return
                idx = self._current_page_index
                if 0 <= idx < len(data):
                    data[idx]['text'] = self._get_editor_lines()
                with open(self.json_path, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=4)
                # update in-memory page snapshot
                self._pages[idx]['text'] = list(self._get_editor_lines())
            else:
                with open(self.json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    data['text'] = self._get_editor_lines()
                    with open(self.json_path, 'w', encoding='utf-8') as f:
                        json.dump(data, f, indent=4)
                    self._single_page_text = list(self._get_editor_lines())
        except Exception:
            pass

    def closeEvent(self, event) -> None:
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
        
        # try to fit image to view now that window is properly shown
        if self._base_pixmap is not None and self._initialization_complete:
            # use a small delay to ensure layout is complete
            QTimer.singleShot(50, self.fit_image_to_view)
            
        # show help dialog on first launch
        QTimer.singleShot(100, self._show_review_help_dialog)

    def _update_splitter_minimums(self) -> None:
        if not hasattr(self, 'splitter'):
            return
        total_width = max(1, self.splitter.width())
        left_min = max(1, total_width // 3)
        right_min = max(1, total_width // 2.2)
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
        """optimized image loading that defers expensive operations"""
        if not image_path or not os.path.exists(image_path):
            self.image_view.set_placeholder_text("Image not found")
            return
            
        # show loading message for large images
        self.image_view.set_placeholder_text("Loading image...")
        
        # defer image loading slightly to let UI update
        QTimer.singleShot(10, lambda: self._load_image_async(image_path))

    def _load_image_async(self, image_path: str) -> None:
        """load image asynchronously to prevent blocking"""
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
                    
                # defer expensive operations
                QTimer.singleShot(100, self._finalize_large_image_loading)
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
            QTimer.singleShot(100, self.fit_image_to_view)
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
            self._overlay_pixmap = None
            return
            
        # for images with many regions, defer overlay computation
        if len(self.with_regions) > 500:
            # skip overlay for very complex images to improve performance
            self._overlay_pixmap = None
            return
        elif len(self.with_regions) > 100:
            # defer overlay for moderately complex images
            QTimer.singleShot(200, self._compute_overlay_delayed)
            return
        
        # compute overlay immediately for simple images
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

    def _on_cursor_position_changed(self) -> None:
        """update current line index and refresh overlay if bounding boxes are shown"""
        try:
            cursor = self.text_edit.textCursor()
            new_line_index = cursor.blockNumber()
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
            
        message = ("If you selected a language during job creation, a dictionary post-processing was applied.\n"
                   "The yellow marked words were not recognized by the language dictionary.\n"
                   "They can be removed by removing the enclosing equal signs (==).\n\n"
                   "Example: ==unknownword== becomes unknownword")
        
        box = MessageBox("Review Help", message, self)
        box.cancelButton.setText("Don't show this again")
        box.yesButton.setText("OK")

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