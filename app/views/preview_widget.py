from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSizePolicy
from PySide6.QtCore import Qt, QSize, Signal
from PySide6.QtGui import QPixmap, QImage
from qfluentwidgets import (
    CardWidget,
    PushButton,
    ComboBox,
    StrongBodyLabel,
    CaptionLabel,
    CaptionLabel
)
import cv2
import numpy as np
from PIL import Image as PIL_Image
from pathlib import Path
import os
import logging
from fitz import open as fitz_open, csRGB as fitz_csRGB

logger = logging.getLogger("PreviewWidget")


class ImagePreviewWidget(CardWidget):
    """Widget for previewing and rotating images before processing."""
    
    rotation_changed = Signal(int)  # emits rotation in degrees
    
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.current_rotation = 0  # degrees: 0, 90, 180, 270
        self.input_type = None
        self.input_path = None
        self.original_image = None  # original image as numpy array
        self.available_pages = []  # for pdf/folder inputs; None entries are not yet loaded
        self._folder_image_files = []  # file paths for lazy folder loading
        
        self.setMinimumHeight(400)  # reduced to work better with scroll area
        self.setMinimumWidth(600)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        
        self._setup_ui()
        
    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        
        # title
        title_label = StrongBodyLabel("Preview & Orientation", self)
        layout.addWidget(title_label)

        # explanatory text
        explanation_label = CaptionLabel("Your orientation correction will be applied to the whole document. If it contains outliers, please fix them manually before.", self)
        explanation_label.setWordWrap(True)
        layout.addWidget(explanation_label)

        # page selection (hidden by default)
        page_layout = QHBoxLayout()
        self.page_label = CaptionLabel("Select page:", self)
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
        
        # image preview
        self.image_label = QLabel(self)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("QLabel { border: 1px solid #e0e0e0; background-color: white; }")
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
            
    def _load_single_image(self) -> None:
        img = PIL_Image.open(self.input_path)
        if getattr(img, "is_animated", False):
            try:
                img.seek(0)
            except Exception:
                pass
        img = img.convert("RGB")
        self.original_image = np.array(img)
        self._update_preview()
        
    def _load_pdf_pages(self) -> None:
        self.available_pages = []
        
        with fitz_open(self.input_path) as doc:
            page_count = len(doc)
            if page_count == 0:
                self.original_image = None
                self._set_page_combo_empty_state("PDF contains no pages")
                self._show_preview_message("PDF contains no pages")
                return
            # preload first page only
            pix = doc[0].get_pixmap(dpi=200, colorspace=fitz_csRGB, alpha=False)
            image = PIL_Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            self.available_pages.append(np.array(image))
        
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
                img = PIL_Image.open(self._folder_image_files[0])
                if getattr(img, "is_animated", False):
                    try:
                        img.seek(0)
                    except Exception:
                        pass
                img = img.convert("RGB")
                self.available_pages[0] = np.array(img)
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
                with fitz_open(self.input_path) as doc:
                    pix = doc[index].get_pixmap(dpi=200, colorspace=fitz_csRGB, alpha=False)
                    image = PIL_Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    self.available_pages[index] = np.array(image)
            except Exception as e:
                logger.error(f"Failed to load PDF page {index}: {e}")
        elif self.input_type == "folder" and index < len(self._folder_image_files):
            try:
                img = PIL_Image.open(self._folder_image_files[index])
                if getattr(img, "is_animated", False):
                    try:
                        img.seek(0)
                    except Exception:
                        pass
                img = img.convert("RGB")
                self.available_pages[index] = np.array(img)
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
        h, w = img.shape[:2]
        bytes_per_line = 3 * w
        q_img = QImage(img.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        
        # scale to fit preview area while maintaining aspect ratio
        preview_size = QSize(500, 280)
        pixmap = QPixmap.fromImage(q_img)
        scaled_pixmap = pixmap.scaled(preview_size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        
        self.image_label.setPixmap(scaled_pixmap)
        
    def _update_rotation_display(self) -> None:
        self.rotation_info.setText(f"Current rotation: {self.current_rotation}°")
