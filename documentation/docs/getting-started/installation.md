# Installation

## 😀 Downloading Textum

Download the Windows ZIP or Linux TAR.GZ distribution from the
[Textum releases on Hugging Face](https://huggingface.co/datasets/textum-org/releases/tree/main).
The `windows` and `linux` folders contain the archives and their SHA-256 checksum files.

Extract the entire archive and run `textum.exe` on Windows or `textum` on Linux.
Keep the executable together with the other files in the extracted folder.
Python installation and compilation are handled by the distribution build.

On Windows, you can create a desktop shortcut by right-clicking `textum.exe`
and choosing `Send to > Desktop (create shortcut)`.

## Downloading Models

Open **Model Hub** before starting your first job. Download the recognition
model you want to use, plus **YOLO Segmentation** for handwritten jobs.
Wait for the download and checksum verification to finish, then choose the
model under **Model to use** on Home.

Internet access is needed to download the application and models. Recognition,
review and export run locally. Your documents are processed on your computer.
Once the required models are installed, you can work offline.

See [Model Hub](../user-guide/model-hub.md) for model sizes and selection.

## System Requirements

- Windows 10/11 or Linux for the provided distributions
- A CUDA-capable GPU is recommended for faster recognition
- Enough RAM for the selected model and your documents, especially when using CPU recognition
- Free disk space for the extracted application, downloaded models and job results

Model Hub shows approximate model download sizes and GPU memory guidance.
Churro3B uses substantially more memory than TrOCR. CPU recognition is available
when a compatible GPU is unavailable, though large models can be slow.

## ▶️ Next Steps

Continue to [Quick Start](quick-start.md) to create and review your first job.
