# User Guide

Learn how to create jobs, review results, configure settings, and export your work.

## Workflow

1. **Download Models** - Fetch the models you need in [Model Hub](model-hub.md)
2. **Create** - Select your model and input (image/PDF/folder) and configure the job. See [Creating Jobs](creating-jobs.md)
3. **Process** - Monitor progress in [Job Control](job-control.md)
4. **Review** - Correct recognition errors or re-run OCR on individual pages in a side-by-side interface. See [Review Interface](review-interface.md)
5. **Export** - Save as text, DOCX, or PDF. See [Export Options](export-options.md)

## Main Interfaces

### Home

Create new recognition jobs with configurable settings for printed or handwritten text, and select which downloaded model to use for each job type under **Model to use**. From this screen you choose the job type, select images or PDFs as input, and define options like language, rotation, and page splitting before processing starts. See [Creating Jobs](creating-jobs.md) for detailed instructions.

<figure style="margin-bottom: 0;">
	<img src="/resources/screens/home.png" alt="Home view with job setup options" style="border: 1px solid #ccc;">
	<figcaption style="text-align: center; font-style: italic; color: #666; margin-top: 0.5em; margin-bottom: 0;">Home view for creating and configuring new recognition jobs</figcaption>
</figure>

### Job Control

Monitor and manage all jobs with status indicators and queue controls. This interface shows pending, running, failed, and completed jobs at a glance, and provides actions for review, rename, cancellation, and export. See [Job Control](job-control.md) for details.

<figure style="margin-bottom: 0;">
	<img src="/resources/screens/jobs.png" alt="Job Control view listing OCR jobs" style="border: 1px solid #ccc;">
	<figcaption style="text-align: center; font-style: italic; color: #666; margin-top: 0.5em; margin-bottom: 0;">Job Control view with queue status and management actions</figcaption>
</figure>

### Review Interface

This is where you review and edit recognized text page by page. The source image and OCR result are shown side by side so you can quickly compare, correct mistakes, mark pages as done, and save progress as you work. See [Review Interface](review-interface.md) for detailed guidance.

<figure style="margin-bottom: 0;">
	<img src="/resources/screens/review.png" alt="Review interface with source image and recognized text" style="border: 1px solid #ccc;">
	<figcaption style="text-align: center; font-style: italic; color: #666; margin-top: 0.5em; margin-bottom: 0;">Review interface for side-by-side page checking and text correction</figcaption>
</figure>

### Model Hub

Download, verify, and manage OCR and segmentation models inside Textum without bundling them in the app archive. See [Model Hub](model-hub.md) for available models and storage details.

### Settings

Configure auto-start, notifications, concurrent jobs, debug logging, and inspect your working directory. See [Settings](settings.md) for all available options.

<figure style="margin-bottom: 0;">
	<img src="/resources/screens/settings.png" alt="Settings view with application preferences" style="border: 1px solid #ccc;">
	<figcaption style="text-align: center; font-style: italic; color: #666; margin-top: 0.5em; margin-bottom: 0;">Settings view for runtime behavior and workspace preferences</figcaption>
</figure>
