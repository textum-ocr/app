# Quick Start

This quick start guide is the abridged version to get you running quickly. Please also see the more detailed documentation for each step in the workflow:

- [User Guide: Overview](../user-guide/overview.md)
- [Model Hub](../user-guide/model-hub.md)
- [Creating Jobs](../user-guide/creating-jobs.md)
- [Job Control](../user-guide/job-control.md)
- [Review Interface](../user-guide/review-interface.md)
- [Export Options](../user-guide/export-options.md)
- [Settings](../user-guide/settings.md)

## Download models

Run the Textum executable from the extracted folder (see [Installation](installation.md)).

1. Open the [Model Hub](../user-guide/model-hub.md) tab in the sidebar
2. Download the models you need:
   - **Printed documents**: Kosmos-2.5 (plus YOLO Segmentation if you want automatic blank-page skipping)
   - **Handwritten documents**: YOLO Segmentation plus either Churro3B (higher accuracy) or TrOCR (lightweight)
3. Return to [Home](../user-guide/overview.md#home) and select your downloaded model under **Model to use**

## Create your first recognition job

1. **Choose job type**

   - Printed Text - Kosmos-2.5 for printed documents, primarily for Latin scripts
   - Handwritten Text - Churro3B or TrOCR for handwritten documents

2. **Select input**

   - Single image (PNG, JPG, TIFF, etc.)
   - PDF document (processes all pages)
   - Folder of images

3. **Configure settings**

   - Job name
   - Language (German, English, Dutch), used for detecting possibly unknown words / OCR mistakes
   - Double page splitting (if needed)
   - Rotation (if needed)

4. **Start processing** - Monitor job progress in the [Job Control](../user-guide/job-control.md) view

## Review Results

1. Go to the [Job Control](../user-guide/job-control.md) view
2. Click the `Review` button on a completed job, the [Review Interface](../user-guide/review-interface.md) will open
3. Switch pages with arrow buttons or dropdown in the top-left
4. If a page was skipped or needs another pass, use `Re-run OCR` in the toolbar
5. Save your progress before switching pages
6. Mark pages as Done (progress is indicated in the page dropdown selector)

## Export

1. From the [Review Interface](../user-guide/review-interface.md) or the [Job Control](../user-guide/job-control.md) View, click the `Export` button. Select if only current page or all pages should be exported
2. Choose format: Plain Text, Word Document (DOCX), or PDF
3. If you selected a language during job creation, unknown words were highlighted using word lists. Per default, highlight markers (`==this text will be highlighted==`) are not exported.
4. Select destination
5. Export complete

## ▶️ Next Steps

Again, if anything is unclear, please see the more detailed pages:

- [Creating Jobs](../user-guide/creating-jobs.md)
- [Job Control](../user-guide/job-control.md)
- [Review Interface](../user-guide/review-interface.md)
- [Export Options](../user-guide/export-options.md)
- [Settings](../user-guide/settings.md)
