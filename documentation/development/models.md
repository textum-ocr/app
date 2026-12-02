# Machine Learning Models

Model weights are not stored in the repository and are not bundled into distribution builds. Both end users and developers download models into the app data directory (`<working_directory>/models/`) through Textum's built-in [Model Hub](../user-guide/model-hub.md).

The catalog, required file checks, and download metadata live in `app/models/model_registry.py`. Downloads are handled by `app/controller/model_downloader.py` over plain HTTPS (`requests` + `certifi`), keeping `HF_HUB_OFFLINE=1` active for offline OCR inference.

## Pipeline

**Printed Text**:
Input → optional YOLO blank-page screening → Kosmos-2.5 (with adaptive tiling recovery) → Recognized text

**Handwritten Text**:
Input → ONNX YOLOv9 (regions/lines) → Churro3B or TrOCR → Recognized text

## Models

### YOLO Segmentation (`yolo`)
- Source: <https://huggingface.co/textum-org/yolo-riksarkivet-onnx> (ONNX export of Riksarkivet's [yolov9-regions-1](https://huggingface.co/Riksarkivet/yolov9-regions-1) and [yolov9-lines-within-regions-1](https://huggingface.co/Riksarkivet/yolov9-lines-within-regions-1))
- Runtime: ONNX Runtime (no Ultralytics dependency)
- Files: `yolov9-regions.onnx`, `yolov9-lines.onnx`
- Size: ~456 MB
- Used for: region and line segmentation (required for handwritten jobs, optional blank-page screening for printed jobs)

### Kosmos-2.5 (`kosmos-2.5`)
- Source: <https://huggingface.co/textum-org/kosmos2.5> (mirror of [microsoft/kosmos-2.5](https://huggingface.co/microsoft/kosmos-2.5), MIT)
- Size: ~5.1 GB
- Used for: printed document OCR with layout and reading order

### Churro3B (`churro3b`)
- Source: <https://huggingface.co/textum-org/churro3b> (pinned revision `2e9b52d8d8456f86f7b431e54e9a4f873d1ab773`, based on [stanford-oval/churro-3B](https://huggingface.co/stanford-oval/churro-3B) / `Qwen/Qwen2.5-VL-3B-Instruct`, `qwen-research` license)
- Size: ~7.0 GB
- Used for: full-page historical handwritten transcription paired with YOLO line boxes

### TrOCR (`trocr`)
- Source: <https://huggingface.co/textum-org/trocr-diaries-poc> (derived from [microsoft/trocr-base-handwritten](https://huggingface.co/microsoft/trocr-base-handwritten), MIT)
- Size: ~1.4 GB
- Used for: lightweight handwritten line recognition (fine-tuned on German/Dutch diaries, does not generalize well)

## Verification

- **Download integrity**: Model Hub verifies every downloaded file against Hugging Face metadata (LFS SHA-256 or Git blob SHA-1) in a staging directory before promoting it into `<working_directory>/models/<model_id>/` with a `.modelhub_complete.json` manifest.
- **Installation check**: On launch, Textum verifies `resources/check.txt` (`e44a9f90e4ffd4c8ea40`) to confirm the app is launched from its installation directory.
