# Architecture

## Technology Stack

- **PySide6 / QFluentWidgets** - Desktop interface and dialogs
- **PyTorch / Transformers** - Recognition model loading and inference
- **ONNX Runtime / YOLOv9** - CPU region and line segmentation
- **pypdfium2** - PDF rasterization
- **OpenCV / scikit-image / Pillow** - Image preprocessing
- **python-docx / Qt PDF** - DOCX and PDF export
- **SQLAlchemy / SQLite** - Job database
- **Nuitka / GitHub Actions** - Standalone Windows and Linux distributions

## Recognition Pipeline

Input images or PDF pages are preprocessed, optionally rotated and split, then
passed to the selected recognition engine. Handwritten jobs use YOLO region and
line segmentation. Churro3B reads whole pages and TrOCR reads segmented lines.
Printed jobs use Kosmos-2.5, with optional text screening when YOLO is installed.

Dictionary postprocessing adds unknown-word markers. Results and processed
images are saved in the working directory for Review and export.

## Results and Review

SQLite stores job metadata and status. Each completed job has a JSON object
with `_version: 2` and a `pages` array. Each page contains its ID, image path,
Done state, editable lines, line map and original OCR annotations. Optional
diagnostics record the engine, screening outcome and output completeness.

The line map connects edited text with original annotations for image highlighting.
Review saves preserve diagnostic fields. A page OCR rerun replaces the selected
page after confirmation and preserves the other pages.

The schema and normalization rules live in `app/models/job_result.py`.
Older v1 job files require the migration script before opening them in Review.

## Model Delivery

The Model Hub registry and downloader manage model installation in the user's
application data directory. Model readiness is checked before job processing.
The packaged runtime and downloaded model files are delivered separately.

See [Machine Learning Models](models.md) for the registry and engine details.
