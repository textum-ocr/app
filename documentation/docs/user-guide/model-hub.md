# Model Hub

Download and manage the models used for text recognition from **Model Hub**
in the sidebar. Application distributions contain the runtime and interface;
download your chosen models separately before starting OCR.

## Choosing Models

| Model | Use | Approximate download | GPU memory guidance |
| --- | --- | --- | --- |
| Kosmos-2.5 | Printed books, newspapers and typed documents | 5.1 GB | About 6.5 GB |
| Churro3B | Historical handwriting across languages and complex scripts | 7.0 GB | About 9 GB |
| TrOCR | Handwriting similar to its German/Dutch diary training data | 1.4 GB | About 2 GB |
| YOLO Segmentation | Detecting regions and lines for handwritten recognition | 456 MB | Used alongside the handwritten model |

These are approximate values from the model catalog. Memory use also depends
on the document. The recognition models can run on CPU, with slower processing.

Churro3B reads whole pages. TrOCR recognizes individual segmented lines and is
a smaller option, with limited generalization beyond its training material.
Try representative pages and review the transcription carefully.

**YOLO Segmentation** is required for both handwritten models. Printed jobs
can run with Kosmos-2.5 alone. Installing YOLO also enables automatic screening
of printed pages for blank pages or pages without valid text regions.

## Downloading

1. Click **Download** on the required model cards
2. Follow the progress, transfer speed and estimated remaining time
3. Wait for checksum verification and the installed state
4. Choose the recognition model under **Model to use** on Home, or in Settings

Downloads come from Textum's Hugging Face model repositories. Model Hub checks
file checksums before completing an installation. If a download is interrupted
or incomplete, use **Resume / Repair**. **Cancel** stops a queued or active download.

Textum checks that the selected model and its required segmentation model are
installed before accepting or starting a job. Downloading a model and selecting
it are separate steps. Fresh installations start with no recognition model selected.

## Managing Storage

Use **Open Models Folder** to locate the downloaded files. Model Hub shows
the storage used by installed models. **Delete** removes a model from disk;
you can download it again later. Models in active use are protected from deletion.

Model downloads are stored in the application data directory's `models/`
folder. See [Settings](settings.md) for the platform paths.
