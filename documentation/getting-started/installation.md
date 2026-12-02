# Installation

## 😀 For Users

### Downloading Textum

Pre-built **Windows** and **Linux** distribution archives are hosted on Hugging Face:

- [Hugging Face Releases (textum-org/releases)](https://huggingface.co/datasets/textum-org/releases)
- Release notes and version tags are also published on [GitHub Releases](https://github.com/textum-ocr/app/releases)

Download the archive for your operating system (`.zip` for Windows, `.tar.gz` for Linux).

Model weights are **not** bundled in the archive to keep downloads smaller. After starting Textum for the first time, open the [Model Hub](../user-guide/model-hub.md) tab to download the models you need. Once downloaded, Textum runs fully offline and sends no document data to external services.

### Starting Textum

Extract the zip file and run the executable file named `textum`.

Note that the executable has to be run from inside the folder, otherwise it cannot find its application files.

#### Creating a desktop shortcut (Windows)

Creating a desktop shortcut is possible though:

- In the extracted folder, right-click on `textum.exe`
- Select `Send to > Desktop (create shortcut)`
- This will create a desktop shortcut, allowing you to start the application from the desktop
- Notably, starting Textum from the Windows start menu is **not supported**

## ▶️ Next Steps

- Continue to [Quick Start](quick-start.md) to run your first recognition job
- Or have a look at the [User Guide](../user-guide/overview.md) to learn about all the features

## System Requirements

- CUDA-capable GPU (recommended, but not required)
- 8GB RAM should work, but 16GB is better
- ~10–20GB disk space depending on which models you download
- Windows 10/11 or Linux (macOS is not officially distributed)

## 🛠️ For Developers

For local development setup and CI builds, see [Development & Building](../development/building.md).
