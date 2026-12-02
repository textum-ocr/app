# Architecture

## Technology Stack

- **PySide6** - Cross-platform GUI
- **PySide6-Fluent-Widgets** - Fluent UI styling and dialogs (with bundled Inter v4.1 fonts)
- **Transformers / PyTorch** - Kosmos-2.5, Churro3B, and TrOCR model loading and inference
- **ONNX Runtime / YOLOv9** - Region and line segmentation
- **pypdfium2** - PDF rasterization
- **OpenCV (headless) / scikit-image / Pillow** - Image preprocessing
- **python-docx / Qt PDF** - Export to DOCX and PDF
- **SQLAlchemy / SQLite** - Job database
- **requests / certifi** - Model Hub HTTPS downloads and checksum verification
- **Nuitka** - Compilation to native standalone executables (built via GitHub Actions)

## Recognition Pipeline

<figure style="margin-bottom: 0;">
  <img src="/resources/screens/pipeline-arch.png" alt="Pipeline architecture diagram" style="border: 1px solid #ccc;">
  <figcaption style="text-align: center; font-style: italic; color: #666; margin-top: 0.5em; margin-bottom: 0;">Textum OCR/HTR processing pipeline architecture with TrOCR</figcaption>
</figure>

## Internal Data Representation

All runtime data is stored in the platform working directory (`~/.local/share/textum-data` on Linux, `%LOCALAPPDATA%\textum-data` on Windows, `~/Library/Application Support/textum-data` on macOS):

- `jobs.db` - SQLite database tracking jobs, statuses, and metadata
- `jobs/<job_id>.json` - Schema v2 job result file containing per-page recognized text, immutable raw annotations, line maps, and OCR diagnostics
- `jobs/<job_id>.integrity.json` - Metadata-only integrity sidecar bound to the result file
- `processed_images/<job_id>/` - Preprocessed page images used during OCR and Review
- `models/` - Downloaded and checksum-verified weights managed by Model Hub
- `settings.json` & `log.txt` - Application preferences and rotating logs

### Job JSON Representation (Schema v2)

```json
{
  "_version": 2,
  "pages": [
    {
      "page_id": "1",
      "image_path": "<working dir>/processed_images/<job_id>/PAGE1.jpg",
      "lines": ["line 1", "line 2"],
      "original_annotated": [
        {"line_id": 0, "text": "line 1", "bbox": [x0, y0, x1, y1]},
        {"line_id": 1, "text": "line 2", "bbox": [x0, y0, x1, y1]}
      ],
      "line_map": [[0], [1]],
      "done": false,
      "ocr_diagnostics": {
        "engine": "kosmos-2.5",
        "status": "processed"
      }
    }
  ],
  "ocr_diagnostics": {
    "job_type": "printed",
    "input_type": "pdf"
  }
}
```
