# Textum

- documentation: https://textum.codeberg.page/

handwritten and printed text recognition application using PySide6 and transformers.

---

## 🛠️ try it out

right now, the simplest way to try Textum is to clone this repo locally, install the dev dependencies via the commands described [here](#setup-environment), download the required model weights with `python scripts/fetch_models.py -p resources`, and then run `python textum.py` from the venv.

sadly, we do not have hosting for the compiled binaries yet, because it's quite difficult to find a place that will host tens of gigabyte for free.

---

## what it does

- processes single images, PDFs, or folders of images
- recognizes printed text using Kosmos2.5 (tested on latin scripts)
- recognizes handwritten text using TrOCR (after segmenting with YOLO)
- supports German, English, Dutch languages for unkown words highlighting
- provides interactive side-by-side review interface for corrections
- exports results as plain text, DOCX, PDF

### extension

- detects potential transcription errors using a locally running LLM (Gemma 3 12B)
- generates multiple context-aware correction suggestions with confidence scores
- visualizes errors and suggestions in an interactive text-flow view based on TRAViz
- distinguishes between word-list and LLM-based error detection
- allows users to select suggestions or enter manual corrections
- is optimized for German-language historical transcriptions

### how to use the extension

- select a text page in Textum and click the LLM button to start the LLM-based post-correction
- potential transcription errors are detected in the first step, followed by the generation of correction suggestions for the detected errors
- once processing is complete, the guidance view opens automatically in a browser window
- error markers indicate whether an error was identified by the word-list validation (red) or the LLM (orange)
- correction suggestions display their confidence values and can be inspected by hovering over the corresponding word
- select a suggested correction in the tooltip or enter a manual correction
- click Speichern to apply the changes and return to Textum's review view, where the transcription can be further edited


## system requirements

- python to run app in dev environment. 3.13 should be fine on linux. on windows prefer 3.12.x (like 3.12.10). python 3.14 is untested.
- CUDA-capable GPU strongly recommended for heavy use (CUDA 12.8 is bundled in compiled executable)
- minimum 16GB RAM
- ~25GB disk space for dependencies and models
- linux or windows 10/11
- for building for windows, more than 16GB of RAM is strongly recommended! past builds have failed because 16 GB was not enough.
- system requirements may vary depending on the model selected for the extension

## setup environment

### extension requirements

The extension requires [Ollama](https://ollama.com/download) to be installed.

To install the model (size: ~8.1 GB) used by the extension, run `ollama pull gemma3:12b`

### linux

- create a new venv: `python -m venv .venv-linux` with python 3.13
- activate venv: `source .venv-linux/bin/activate`
- install deps: `pip install -r requirements.txt`
- download models: `python scripts/fetch_models.py -p resources`
- run app: `python textum.py` in dev env

### windows

for windows a script is provided that handles setup:

- make sure your system python is 3.12 or override the relevant section in the script.
- `.\build_and_run.ps1 -Install` to setup venv and install dependencies
- `python scripts/fetch_models.py -p resources` to download the required models into `resources/models/`
- `.\build_and_run.ps1 -Run` to run in dev env

## models

pretrained models are required, are not included in this repository, and must be placed in `resources/models/`.

from the repository root, run `python scripts/fetch_models.py -p resources` to download all required model files from Hugging Face into the expected directories.

### kosmos-2.5

- https://huggingface.co/microsoft/kosmos-2.5
- location: `resources/models/kosmos-2.5/`
- size: ~5GB
- used for: multimodal printed document understanding

### TrOCR

- custom model finetuned on 105 diary pages from concentration camps
- location: `resources/models/trocr/`
- size: ~1.5GB
- used for: in-domain handwritten text recognition

### YOLO

- custom trained yolov9 models for line and region segmentation. trained by swedish national archives
- https://huggingface.co/Riksarkivet/yolov9-regions-1
- https://huggingface.co/Riksarkivet/yolov9-lines-within-regions-1
- location: `resources/models/yolo/`
- files: `yolov9-lines.pt`, `yolov9-regions.pt`
- size: ~120MB each

## building

building takes a long time due to complex dependency trees and large packages (torch, transformers). nuitka compiles python to C then to native machine code.

installing ccache can help with build time. consider using the cluster build scripts if available.

! The build process currently does not include the extension components.

### linux build

- run `bash build.sh`
- uses nuitka to compile python to standalone executable
- requires torch_shm_manager binary from torch package
- excludes unused transformers models via `--nofollow-import-to` flags
- generates `dist/textum.dist/` folder with executable and dependencies
- creates `dist/textum-dist-linux.tar.gz` archive

### windows build

- install python 3.12.10 via powershell:
    - `Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe" -OutFile "python-installer.exe"`
    - `Start-Process -FilePath .\python-installer.exe -ArgumentList "/quiet InstallAllUsers=1 PrependPath=1" -NoNewWindow -Wait`
- install microsoft's cpp runtime:
    - `Invoke-WebRequest "https://aka.ms/vs/16/release/vc_redist.x64.exe" -OutFile "vc_redist.x64.exe"; Start-Process .\vc_redist.x64.exe "/install /quiet /norestart" -Wait`
- run `.\build_and_run.ps1 -Install` to setup venv
- run `.\build_and_run.ps1 -Build` to build executable
- uses nuitka with mingw64 compiler (gcc for windows)
- prompts for version confirmation before build
- generates `dist/textum.dist/` folder
- creates versioned zip archive: `dist/textum-dist-windows-<VERSION>.zip`

### build scripts

- `build.sh`: linux build script using nuitka with gcc
- `build_and_run.ps1`: windows all-in-one script for install/build/run operations
- `build.slurm`: slurm batch script for building on university cluster
- `exec_build.sh`: syncs code to cluster via rsync and submits slurm job
- `get_results.sh`: downloads built binaries from cluster via rsync

### a note on uv

using a regular `python -m venv venv` is recommended because the build tool nuitka works best with it. there were some issues with nuitka + uv in the past.

## project structure

### app/

- `controller/`: business logic for jobs and exports
- `models/`: database models (jobs, settings)
- `modules/`: text recognition pipeline components
    - `kosmos.py`: kosmos-2.5 multimodal model
    - `trocr.py`: TrOCR handwriting recognition model
    - `yolo_segmentation.py`: YOLO-based line and region detection
    - `preprocessing.py`: image preprocessing and stroke enhancement
    - `postprocessing.py`: text postprocessing and spell checking. bounding box fixups
- `utils/`: helper utilities (resource path resolution)
- `views/`: PySide6 UI components
    - `home_view.py`: main landing page
    - `job_control_view.py`: job queue and execution view
    - `review.py`: results review and correction interface
    - `settings_view.py`: app settings configuration
    - `export_dialog.py`: export format selection
    - `preview_widget.py`: image preview component

### scripts/

development and debugging utilities:

- `block-imports.py`: runs python scripts with blocked module imports for dependency testing (used to evaluate which nuitka python module excludes work)
- `blocklist.conf`: configuration file for module import blocklist
- `debug_htr.py`: debug full HTR pipeline with visualization and detailed logging
- `seed_jobs.py`: populates database with test jobs for UI dev
- `test_stroke_enhancement.py`: tests stroke enhancement preprocessing
- `txt2pickle.py`: converts text wordlists to pickle format for spell checking

### resources/

- `models/`: pretrained model weights
    - `kosmos-2.5/`: layout detection model
    - `trocr/`: handwriting recognition model
    - `yolo/`: line and region segmentation models
- `words/`: spell check wordlist pickles (DE, EN, NL)
- `branding/`: application icons and splash screen
- `sfx/`: notification sound effects
- `TEST_HTR/`: sample test images for development

## running

- development: `python textum.py` (linux) or `.\build_and_run.ps1 -Run` (windows)
- production: run the compiled executable from `dist/textum.dist/`

## notes

- multiple instances running at the same time are untested, you may lose all data!
- if building on linux and you get "no space left on device" errors, your tmpfs partition might be too small. nuitka uses /tmp extensively during compilation.
- if building on windows and you get errors like `...\AppData\Local\Temp\1` file not found etc., this might be due to windows defender deleting the assembly files produced by Scons during build
