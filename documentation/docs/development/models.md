# Machine Learning Models

The [Model Hub guide](../user-guide/model-hub.md) covers model selection, download
sizes and installation. This page describes how the application resolves models.

## Registry and Downloads

`app/models/model_registry.py` defines each model's identifier, Hugging Face
repository, revision, required files and approximate resource requirements.
`app/controller/model_downloader.py` downloads and verifies model files before
marking an installation complete. Downloaded models are kept in the application
data directory, separately from the executable.

| Identifier | Textum repository |
| --- | --- |
| `kosmos-2.5` | `textum-org/kosmos2.5` |
| `churro3b` | `textum-org/churro3b` |
| `trocr` | `textum-org/trocr-diaries-poc` |
| `yolo` | `textum-org/yolo-riksarkivet-onnx` |

The Churro revision is pinned in the registry. Read the registry for current
revisions and filenames when changing or testing model delivery.

## Recognition

- **Kosmos-2.5** recognizes printed pages and can retry dense pages using adaptive tiling
- **Churro3B** transcribes whole handwritten pages, using the handwritten segmentation pipeline
- **TrOCR** recognizes handwritten lines produced by segmentation
- **YOLO Segmentation** uses ONNX Runtime for region and line detection

The ONNX segmentation models run on CPU. Transformer recognition uses supported
CUDA hardware when available and memory permits, or CPU otherwise. Resource
estimates guide device selection and do not guarantee peak memory use.

Printed-page screening is available when YOLO is installed. Skipped pages retain
their image and reason for inspection in Review. **Re-run OCR** bypasses screening
for a selected printed page.

## Updating Models

Update the registry and required-file contract together when changing a model
repository or revision. Check download and repair behavior, offline loading,
and transcription quality on representative pages before distributing the change.
See [GUI Testing](../internal/GUI-TESTING.md) for the end-to-end checks.
