from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSizePolicy
from PySide6.QtCore import Qt, QRectF, QSize, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from qfluentwidgets import (
    CardWidget,
    PushButton,
    ComboBox,
    CaptionLabel,
)
import cv2
import numpy as np
from PIL import Image as PIL_Image
from pathlib import Path
import os
import logging
import pypdfium2 as pdfium

from app.views.card_style import create_card_meta, create_card_title, style_card

logger = logging.getLogger("PreviewWidget")

_CHECKER_TILE_SIZE = 10
_CHECKER_LIGHT = QColor(255, 255, 255)
_CHECKER_DARK = QColor(230, 230, 234)
_PREVIEW_BORDER_COLOR = QColor(0, 0, 0, 28)
_PREVIEW_RADIUS = 6.0


def _build_checker_brush(tile_size: int = _CHECKER_TILE_SIZE) -> QBrush:
    """Create a tiled checkerboard brush indicating transparency."""
    tile = QPixmap(tile_size * 2, tile_size * 2)
    tile.fill(_CHECKER_LIGHT)
    painter = QPainter(tile)
    painter.fillRect(tile_size, 0, tile_size, tile_size, _CHECKER_DARK)
    painter.fillRect(0, tile_size, tile_size, tile_size, _CHECKER_DARK)
    painter.end()
    return QBrush(tile)


class _CheckeredPreviewLabel(QLabel):
    """QLabel that paints a transparency checkerboard behind the preview image."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._checker_brush = _build_checker_brush()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet(
            "QLabel { background: transparent; border: none; color: rgb(92, 92, 98); }"
        )

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        clip_path = QPainterPath()
        clip_path.addRoundedRect(rect, _PREVIEW_RADIUS, _PREVIEW_RADIUS)
        painter.setClipPath(clip_path)
        painter.fillRect(rect, self._checker_brush)
        painter.end()

        super().paintEvent(event)

        border_painter = QPainter(self)
        border_painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        border_painter.setPen(QPen(_PREVIEW_BORDER_COLOR, 1.0))
        border_painter.setBrush(Qt.BrushStyle.NoBrush)
        border_painter.drawRoundedRect(rect, _PREVIEW_RADIUS, _PREVIEW_RADIUS)
        border_painter.end()


class ImagePreviewWidget(CardWidget):
    """Widget for previewing and rotating images before processing."""
    
    rotation_changed = Signal(int)  # emits rotation in degrees
    
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.current_rotation = 0  # degrees: 0, 90, 180, 270
        self.input_type = None
        self.input_path = None
        self.original_image = None  # original image as numpy array
        self.available_pages = []  # for pdf/folder inputs, None entries are not yet loaded
        self._folder_image_files = []  # file paths for lazy folder loading
        
        style_card(self)
        self.setMinimumHeight(400)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        
        self._setup_ui()
        
    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        
        # title
        title_label = create_card_title("Preview & Orientation", self)
        layout.addWidget(title_label)

        # explanatory text
        explanation_label = create_card_meta(
            "Your orientation correction will be applied to the whole document. If it contains outliers, please fix them manually before.",
            self,
        )
        explanation_label.setWordWrap(True)
        layout.addWidget(explanation_label)

        # page selection (hidden by default)
        page_layout = QHBoxLayout()
        page_layout.setContentsMargins(0, 0, 0, 0)
        self.page_label = create_card_meta("Select page:", self)
        self.page_combo = ComboBox(self)
        self.page_combo.currentIndexChanged.connect(self._on_page_changed)
        self.page_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        
        page_layout.addWidget(self.page_label)
        page_layout.addWidget(self.page_combo)
        page_layout.addStretch()
        
        self.page_widget = QWidget(self)
        self.page_widget.setLayout(page_layout)
        self.page_widget.hide()
        layout.addWidget(self.page_widget)
        
        # image preview with checkered transparency background
        self.image_label = _CheckeredPreviewLabel(self)
        self.image_label.setMinimumHeight(300)
        self.image_label.setText("No image selected")
        layout.addWidget(self.image_label)
        
        # rotation controls
        controls_layout = QHBoxLayout()
        controls_layout.addStretch()
        
        self.rotate_left_btn = PushButton("Rotate Left", self)
        self.rotate_left_btn.clicked.connect(self._rotate_left)
        self.rotate_left_btn.setEnabled(False)
        self.rotate_left_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        
        self.rotate_right_btn = PushButton("Rotate Right", self)
        self.rotate_right_btn.clicked.connect(self._rotate_right)
        self.rotate_right_btn.setEnabled(False)
        self.rotate_right_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        
        controls_layout.addWidget(self.rotate_left_btn)
        controls_layout.addSpacing(10)
        controls_layout.addWidget(self.rotate_right_btn)
        controls_layout.addStretch()
        
        layout.addLayout(controls_layout)
        
        # rotation info
        self.rotation_info = CaptionLabel("Current rotation: 0°", self)
        self.rotation_info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.rotation_info)
        
    def set_input(self, input_type: str, input_path: str) -> None:
        self.input_type = input_type
        self.input_path = input_path
        self.current_rotation = 0
        
        try:
            if input_type == "single_image":
                self._load_single_image()
                self.page_widget.hide()
            elif input_type == "pdf":
                self._load_pdf_pages()
                self.page_widget.show()
            elif input_type == "folder":
                self._load_folder_images()
                self.page_widget.show()
            
            self.rotate_left_btn.setEnabled(True)
            self.rotate_right_btn.setEnabled(True)
            self._update_rotation_display()
            
        except Exception as e:
            logger.error(f"Failed to load preview for {input_path}: {str(e)}")
            self.original_image = None
            self._show_preview_message(f"Error loading preview: {str(e)}")
            self.rotate_left_btn.setEnabled(False)
            self.rotate_right_btn.setEnabled(False)

    def _show_preview_message(self, message: str) -> None:
        self.image_label.clear()
        self.image_label.setText(message)

    def _set_page_combo_empty_state(self, message: str) -> None:
        self.page_combo.clear()
        self.page_combo.setPlaceholderText(message)
        self.page_combo.setCurrentIndex(-1)
        self.page_combo.setEnabled(False)

    def _set_page_combo_ready_state(self) -> None:
        self.page_combo.setEnabled(True)
        self.page_combo.setPlaceholderText("Select page")
            
    @staticmethod
    def _load_image_rgba(path: str) -> np.ndarray:
        """Open an image file and return its first frame as an RGBA numpy array."""
        with PIL_Image.open(path) as img:
            if getattr(img, "is_animated", False):
                try:
                    img.seek(0)
                except Exception:
                    pass
            return np.array(img.convert("RGBA"))

    def _load_single_image(self) -> None:
        self.original_image = self._load_image_rgba(self.input_path)
        self._update_preview()
        
    @staticmethod
    def _render_pdf_page_rgb(doc: pdfium.PdfDocument, index: int, dpi: int = 200) -> np.ndarray:
        page = doc[index]
        bitmap = None
        try:
            bitmap = page.render(scale=dpi / 72.0, rev_byteorder=True)
            return bitmap.to_numpy().copy()
        finally:
            if bitmap is not None:
                bitmap.close()
            page.close()

    def _load_pdf_pages(self) -> None:
        self.available_pages = []
        
        try:
            with pdfium.PdfDocument(self.input_path) as doc:
                page_count = len(doc)
                if page_count == 0:
                    self.original_image = None
                    self._set_page_combo_empty_state("PDF contains no pages")
                    self._show_preview_message("PDF contains no pages")
                    return
                # preload first page only
                self.available_pages.append(self._render_pdf_page_rgb(doc, 0, dpi=200))
        except pdfium.PdfiumError as error:
            if getattr(error, "err_code", None) == 0:
                self.original_image = None
                self._set_page_combo_empty_state("PDF contains no pages")
                self._show_preview_message("PDF contains no pages")
                return
            raise
        
        # fill remaining slots with None for lazy loading
        self.available_pages.extend([None] * (page_count - len(self.available_pages)))
                
        # populate page dropdown
        self.page_combo.clear()
        self._set_page_combo_ready_state()
        for i in range(page_count):
            self.page_combo.addItem(f"Page {i + 1}")
            
        # show first page
        if self.available_pages:
            self.original_image = self.available_pages[0]
            self._update_preview()
            
    def _load_folder_images(self) -> None:
        supported_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
        self._folder_image_files = []
        
        for name in sorted(os.listdir(self.input_path)):
            path = os.path.join(self.input_path, name)
            if os.path.isfile(path) and Path(name).suffix.lower() in supported_exts:
                self._folder_image_files.append(path)
        
        # initialise all slots as unloaded
        self.available_pages = [None] * len(self._folder_image_files)

        if not self._folder_image_files:
            self.original_image = None
            self._set_page_combo_empty_state("No images found")
            self._show_preview_message("No images found")
            return
        
        # preload first image only
        if self._folder_image_files:
            try:
                self.available_pages[0] = self._load_image_rgba(self._folder_image_files[0])
            except Exception as e:
                logger.warning(f"Failed to load image {self._folder_image_files[0]}: {e}")
                
        # populate page dropdown with all file names
        self.page_combo.clear()
        self._set_page_combo_ready_state()
        for img_path in self._folder_image_files:
            self.page_combo.addItem(Path(img_path).name)
            
        # show first image
        if self.available_pages:
            self.original_image = self.available_pages[0]
            if self.original_image is None:
                self._show_preview_message("Failed to load the first image")
            else:
                self._update_preview()
            
    def _load_page_on_demand(self, index: int) -> None:
        """Load a page/image that was skipped during initial preload."""
        if self.input_type == "pdf":
            try:
                with pdfium.PdfDocument(self.input_path) as doc:
                    self.available_pages[index] = self._render_pdf_page_rgb(doc, index, dpi=200)
            except Exception as e:
                logger.error(f"Failed to load PDF page {index}: {e}")
        elif self.input_type == "folder" and index < len(self._folder_image_files):
            try:
                self.available_pages[index] = self._load_image_rgba(self._folder_image_files[index])
            except Exception as e:
                logger.error(f"Failed to load image {self._folder_image_files[index]}: {e}")

    def _on_page_changed(self, index: int) -> None:
        if 0 <= index < len(self.available_pages):
            if self.available_pages[index] is None:
                self._load_page_on_demand(index)
            if self.available_pages[index] is None:
                self.original_image = None
                self._show_preview_message("Failed to load the selected page")
                self._update_rotation_display()
                return
            self.original_image = self.available_pages[index]
            # keep current rotation when changing pages
            self._update_preview()
            self._update_rotation_display()
            
    def _rotate_left(self) -> None:
        """Rotate image 90 degrees counter-clockwise."""
        self.current_rotation = (self.current_rotation + 90) % 360
        self._update_preview()
        self._update_rotation_display()
        self.rotation_changed.emit(self.current_rotation)
        
    def _rotate_right(self) -> None:
        """Rotate image 90 degrees clockwise."""
        self.current_rotation = (self.current_rotation - 90) % 360
        self._update_preview()
        self._update_rotation_display()
        self.rotation_changed.emit(self.current_rotation)
        
    def _update_preview(self) -> None:
        if self.original_image is None:
            return
            
        # apply rotation
        img = self.original_image.copy()
        if self.current_rotation == 90:
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif self.current_rotation == 180:
            img = cv2.rotate(img, cv2.ROTATE_180)
        elif self.current_rotation == 270:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            
        # convert to QPixmap and scale to fit
        img = np.ascontiguousarray(img)
        h, w = img.shape[:2]
        channels = img.shape[2] if img.ndim == 3 else 1
        if channels == 4:
            q_img = QImage(img.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
        else:
            q_img = QImage(img.data, w, h, 3 * w, QImage.Format.Format_RGB888)

        # scale to fit preview area while maintaining aspect ratio
        preview_w = max(480, min(620, self.image_label.width() - 16))
        preview_size = QSize(preview_w, 280)
        pixmap = QPixmap.fromImage(q_img)
        scaled_pixmap = pixmap.scaled(
            preview_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

        self.image_label.setPixmap(scaled_pixmap)
        
    def _update_rotation_display(self) -> None:
        self.rotation_info.setText(f"Current rotation: {self.current_rotation}°")
