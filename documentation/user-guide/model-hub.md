# Model Hub

Textum no longer bundles large machine learning models inside the application archive. Instead, you download only the models you need from inside the app using the Model Hub tab in the sidebar.

<figure style="margin-bottom: 0;">
  <img src="/resources/screens/model-hub.png" alt="Model Hub view showing downloadable models" style="border: 1px solid #ccc;">
  <figcaption style="text-align: center; font-style: italic; color: #666; margin-top: 0.5em; margin-bottom: 0;">Model Hub view for downloading, verifying, and managing OCR models</figcaption>
</figure>

Once your chosen models are downloaded, Textum runs completely offline and never sends your documents to external services.

## Available Models

| Model | Type | Size | Notes |
| --- | --- | --- | --- |
| **YOLO Segmentation** | Required for Handwritten | ~456 MB | Finds text regions and individual lines on scanned pages. Required for all handwritten models. Optional for printed jobs, where it helps detect and skip blank pages automatically. |
| **Kosmos-2.5** | Printed | ~5.1 GB | Best choice for printed books, newspapers, and typed documents. Recommended: ~6.5 GB GPU memory (also runs on CPU, slower). |
| **Churro3B** | Handwritten | ~7.0 GB | Best choice for historical handwritten documents across many languages and scripts. Recommended: ~9 GB GPU memory (slow on CPU). Requires YOLO Segmentation. |
| **TrOCR** | Handwritten | ~1.4 GB | Lightweight handwritten option for computers with less memory (~2 GB GPU memory, works well on CPU). Trained on a small dataset of German/Dutch diaries and does not generalize well. Requires YOLO Segmentation. |

## Downloading and Managing Models

1. Open **Model Hub** from the left sidebar
2. Click **Download** on the models you need:
   - For **printed** documents, download **Kosmos-2.5** (and optionally **YOLO Segmentation** for automatic blank-page skipping)
   - For **handwritten** documents, download **YOLO Segmentation** plus either **Churro3B** or **TrOCR**
3. Downloads show live progress, speed, and estimated time remaining, and can be queued, cancelled, and resumed later
4. Every downloaded file is verified with cryptographic checksums (SHA-256 / SHA-1) before installation completes

### Other Controls

- **Download notification sound**: Toggle at the top of Model Hub to play a chime when a download finishes
- **Model Storage**: Shows total disk usage, free disk space, and an **Open Models Folder** button
- **Delete**: Removes a downloaded model from disk to free space (blocked while the model is actively used by a running job or review rerun)

## Selecting Models for Jobs

After downloading models, return to the [Home](overview.md#home) screen and choose which model to use under **Model to use** below the handwritten and printed job buttons. If a selected model (or YOLO Segmentation for handwritten jobs) is not yet downloaded, Textum will prompt you to open Model Hub before starting the job.
