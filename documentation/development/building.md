# Development & Building

## Automated Builds (GitHub Actions)

Local developer builds are no longer necessary. Standalone Windows and Linux executables are built with [Nuitka](https://nuitka.net) via GitHub Actions (`.github/workflows/build.yml`).

- **Build time**: ~4 hours uncached (faster with ccache and Nuitka caches enabled)
- **Distribution**: Approved builds are uploaded to [Hugging Face (textum-org/releases)](https://huggingface.co/datasets/textum-org/releases) with SHA-256 checksums and paired with a draft [GitHub Release](https://github.com/textum-ocr/app/releases)
- **Weights**: Model weights are excluded from distribution archives and downloaded on demand in the app's [Model Hub](../user-guide/model-hub.md)

## Local Development Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first. We use standard `python -m venv` virtual environments (not `uv venv`) for Nuitka compatibility, and `uv pip sync` to install exact pinned dependencies.

### Linux / macOS

```bash
python3.12 -m venv .venv-linux   # or .venv-macos on macOS
source .venv-linux/bin/activate
uv pip sync requirements.txt
python textum.py
```

### Windows

A helper script handles environment setup and running (requires Python 3.12 and `uv` on `PATH`):

```powershell
.\build_and_run.ps1 -Install
.\build_and_run.ps1 -Run
```

Once the app starts, open [Model Hub](../user-guide/model-hub.md) in the sidebar to download the models you want to test.

## Running the Test Suite

From the repository root with your virtual environment activated:

```bash
python -m unittest discover -s tests
```

For headless runs, set `QT_QPA_PLATFORM=offscreen` before running Python.

## Optional Local Builds

If you still need to build a standalone package locally (requires 16GB+ RAM, ~20GB disk space, and ~4 hours uncached, depending on your specs):

- **Linux**: install `ccache` and GCC, then run `bash build.sh` (outputs `dist/textum.dist/` and `dist/textum-dist-linux.tar.gz`, pass `--appimage` with `appimagetool` installed to also build `dist/textum-dist-linux.AppImage`)
- **Windows**: install Python 3.12 and Microsoft C++ Runtime, then run `.\build_and_run.ps1 -Build` (outputs `dist/textum.dist/` and `dist/textum-dist-windows-<VERSION>.zip`)

### Common Local Build Pitfalls

- **Linux (`No space left on device`)**: Nuitka uses `/tmp` heavily during compilation. Check `df -h /tmp` if `/tmp` is a small `tmpfs`.
- **Windows (Windows Defender / Scons failures)**: Real-time scanning can delete intermediate assembly files in `%LOCALAPPDATA%\Temp`. Exclude the build and temp directories if Scons fails unexpectedly.
