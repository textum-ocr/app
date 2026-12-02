---
hide:
  - navigation
---

# **Textum**

<figure style="text-align: center; margin-bottom: 0;">
  <img src="/resources/screens/review-header.png" alt="Textum Review interface preview" style="border: 1px solid #ccc;">
  <figcaption style="text-align: center; font-style: italic; color: #666; margin-top: 0.5em; margin-bottom: 0; max-width: unset;">Textum review interface with a side-by-side view of the editable transcription (left) and the original document (right). Dictionary-based highlighting marks unrecognized words (yellow), while the active transcription line is simultaneously highlighted in the document image (red). The blue line numbers indicate the line numbers recognized in the image.
</figcaption>
</figure>

Textum is a desktop application for handwritten and printed text recognition. It contains a sophisticated review interface and handles all steps of the workflow: from input files, to text recognition, manual review and exporting to various formats. Textum works fully offline and doesn't send any data to external services. The application is provided free of charge.

🛠️ The Source Code can be found here: [github.com/textum-ocr/app](https://github.com/textum-ocr/app).

🖼️ If you want to see more of the interface, visit the [Gallery](getting-started/gallery.md).

## Features

- Easy and portable installation. Download the Windows or Linux archive, extract, and launch
- Built-in [Model Hub](user-guide/model-hub.md) to download and verify only the models you need, then run fully offline
- Process single images, PDFs, or folders of images
- Printed text recognition with [Kosmos-2.5](https://huggingface.co/microsoft/kosmos-2.5), primarily for Latin scripts, with automatic blank-page screening and truncation recovery
- Handwritten text recognition with [Churro3B](https://huggingface.co/stanford-oval/churro-3B) or [TrOCR](https://huggingface.co/microsoft/trocr-base-handwritten) (fine-tuned on German/Dutch diaries), paired with YOLO line segmentation
- Intuitive side-by-side review interface with single-page OCR reruns
- Automated highlighting of likely OCR errors via dictionaries (currently German, English, Dutch)
- Export to plain text, DOCX, or PDF. ALTO or PAGE XML are currently not yet supported
- Works fully offline once models are downloaded. No document data is sent anywhere.

## ▶️ Next Steps

- 😀 Users: proceed to the [Installation](getting-started/installation.md)
- 🛠️ Developers: see [Development & Building](development/building.md)

## System Requirements

- CUDA-capable GPU (recommended, but not required)
- 8GB RAM should work, but 16GB is better
- ~10–20GB disk space depending on which models you download
- Windows 10/11 or Linux (macOS is only used for development and is not officially distributed)

## How It Works

1. **Download Models** - Fetch the models you need once in [Model Hub](user-guide/model-hub.md)
2. **Preprocess** - Image enhancement, rotation, and optional double-page splitting
3. **Segment** - ONNX YOLOv9 region and line detection (required for handwritten, optional blank-page screening for printed)
4. **Recognize** - Kosmos-2.5 (printed) or Churro3B / TrOCR (handwritten)
5. **Postprocess** - Dictionary-based unknown-word highlighting
6. **Review & Export** - Side-by-side verification, single-page OCR reruns, and export to text, DOCX, or PDF

