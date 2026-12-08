# Textum

- Documentation: <https://textum-ocr.github.io/>
- Pre-built Windows & Linux downloads: <https://huggingface.co/datasets/textum-org/releases>

Handwritten and printed text recognition desktop application built with PySide6, PySide6-Fluent-Widgets, Transformers, and ONNX Runtime.

---

## Try It Out

Download the pre-built **Windows** (`.zip`) or **Linux** (`.AppImage` recommended, or portable `.tar.gz`) package from [Hugging Face](https://huggingface.co/datasets/textum-org/releases) (also linked from [GitHub Releases](https://github.com/textum-ocr/app/releases)). On Windows, extract the `.zip` and run `textum.exe`. On Linux, make the `.AppImage` executable (`chmod +x`) and run it, or extract the `.tar.gz` and run `./textum` (plus optional `./install-desktop.sh`).

Model weights are not bundled in the archive. After launching Textum, open **Model Hub** in the sidebar to download only the models you need. Once downloaded, Textum runs completely offline and sends no document data anywhere.

If you want to run from source instead, follow the [Development Setup](#development-setup) instructions below.

---

## What It Does

- Processes single images, PDFs, or folders of images (with rotation and optional double-page splitting)
- Recognizes printed text using **Kosmos-2.5** (primarily Latin scripts), with automatic blank-page screening and truncation recovery
- Recognizes handwritten text using **Churro3B** or **TrOCR**, paired with **ONNX YOLOv9** region and line segmentation
- Includes a built-in **Model Hub** with checksum-verified downloads, resume support, and offline inference
- Highlights likely OCR mistakes using German, English, and Dutch word lists
- Provides an interactive side-by-side **Review** interface with bounding-box tracking, progress tracking, and single-page **Re-run OCR**
- Exports results as plain text (`.txt`), Word (`.docx`), or PDF (`.pdf`)

## System Requirements

- Windows 10/11 or Linux (macOS works for local development, no pre-built binaries)
- CUDA-capable NVIDIA GPU strongly recommended for heavy use (CUDA 12.8 is bundled in compiled releases)
- Minimum 8 GB RAM, 16 GB recommended
- ~10–20 GB disk space depending on which models you download
- Python 3.12 when running from a development environment (Python 3.14 is untested)

## Development Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first. We use standard `python -m venv` virtual environments (not `uv venv`) for Nuitka compatibility, and `uv pip sync` to install exact pinned dependencies.

### Linux / macOS

- Create a vanilla venv: `python3.12 -m venv .venv-linux` (or `.venv-macos` on macOS)
- Activate it: `source .venv-linux/bin/activate`
- Sync dependencies: `uv pip sync requirements.txt`
- Run the app: `python textum.py`

### Windows

A helper script handles environment setup and running (requires Python 3.12 and `uv` on `PATH`):

- `.\build_and_run.ps1 -Install` to create `.venv-windows` and sync dependencies via `uv pip sync`
- `.\build_and_run.ps1 -Run` to launch Textum in the dev environment

### Running Tests

```bash
python -m unittest discover -s tests
```

For headless runs, set `QT_QPA_PLATFORM=offscreen` before running Python.

## Models

Models are downloaded inside Textum via **Model Hub** into the platform app data directory (`~/.local/share/textum-data/models` on Linux, `%LOCALAPPDATA%\textum-data\models` on Windows, `~/Library/Application Support/textum-data/models` on macOS) and verified with SHA-256 / SHA-1 checksums.

- **YOLO Segmentation** (`textum-org/yolo-riksarkivet-onnx`, ~456 MB): ONNX YOLOv9 region and line detectors trained by the Swedish National Archives (Riksarkivet). Required for handwritten models, optional blank-page screening for printed jobs.
- **Kosmos-2.5** (`textum-org/kosmos2.5`, ~5.1 GB): Multimodal printed document OCR.
- **Churro3B** (`textum-org/churro3b`, ~7.0 GB): Full-page historical handwritten transcription (`stanford-oval/churro-3B`, `qwen-research` license). Requires YOLO.
- **TrOCR** (`textum-org/trocr-diaries-poc`, ~1.4 GB): Lightweight handwritten line recognition fine-tuned on German/Dutch diaries. Requires YOLO.

## Building

Local developer builds are no longer necessary. Standalone Windows and Linux executables are built automatically with [Nuitka](https://nuitka.net) via GitHub Actions (`.github/workflows/build.yml`, ~4 hours uncached) and uploaded to [Hugging Face](https://huggingface.co/datasets/textum-org/releases).

If you still want to build locally (16 GB+ RAM recommended), see [Development & Building](https://textum-ocr.github.io/development/building/):

- Linux: `bash build.sh` (creates `dist/textum.dist/` and `dist/textum-dist-linux.tar.gz`, pass `--appimage` with `appimagetool` installed to also build `dist/textum-dist-linux.AppImage`)
- Windows: `.\build_and_run.ps1 -Build` (creates `dist/textum.dist/` and `dist/textum-dist-windows-<VERSION>.zip`)

## Project Structure

### `app/`

- `controller/`: Job scheduling, model downloads (`model_downloader.py`), and exports
- `models/`: SQLite job database, schema v2 results, settings, and Model Hub registry
- `modules/`: OCR pipeline (`kosmos.py`, `churro3b.py`, `trocr.py`, `yolo_segmentation.py`, `preprocessing.py`, `postprocessing.py`)
- `utils/`: Platform paths, GPU resource management, integrity sidecars, logging, sound, and bundled fonts
- `views/`: PySide6 Fluent UI views (`home_view.py`, `model_hub_view.py`, `job_control_view.py`, `review.py`, `settings_view.py`, `export_dialog.py`, `preview_widget.py`, `migration_dialog.py`)

### `scripts/`

Development, migration, and diagnostic scripts (such as `seed_jobs.py`, `audit_broken_jobs.py`, `check_ocr_resources.py`, `block-imports.py`, and smoke probes).

### `resources/`

- `branding/`: Application icons and splash screen
- `fonts/`: Bundled Inter v4.1 fonts and SIL OFL 1.1 license
- `sfx/`: Notification sound effect
- `words/`: Plain-text spell-check word lists (`ws_DE.txt`, `ws_EN.txt`, `ws_NL.txt`)

### `documentation/`

MkDocs Material source for the online documentation at <https://textum-ocr.github.io/>, including user guides, developer docs, and internal developer notes.

Preview the docs locally:

```bash
uvx --with mkdocs-material --with pymdown-extensions mkdocs serve
```

## Notes

- Running multiple Textum instances at the same time is untested and may corrupt job data.
- On Linux, if you build locally and hit `No space left on device`, check `/tmp` tmpfs size (Nuitka uses `/tmp` heavily).
- On Windows, if a local build fails with missing files under `AppData\Local\Temp`, Windows Defender may be quarantining Scons intermediate files.
