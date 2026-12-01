"""Model Hub catalog, installation checks, and pre-job model validation."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

from app.utils.app_paths import get_models_dir

CHURRO_REVISION = "2e9b52d8d8456f86f7b431e54e9a4f873d1ab773"
MODEL_COMPLETION_MARKER = ".modelhub_complete.json"
DOWNLOAD_STAGING_DIRNAME = ".downloads"
IGNORE_PATTERNS = ("*.msgpack", "flax_model*", "tf_model*", "rust_model*", ".gitattributes")

ModelCategory = Literal["required", "printed", "handwritten"]


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    display_name: str
    repo_id: str
    revision: str
    category: ModelCategory
    category_label: str
    approx_size_bytes: int
    size_label: str
    description: str
    required_files: tuple[str, ...]


MODEL_CATALOG: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="yolo",
        display_name="YOLO Layout & Line Segmentation",
        repo_id="textum-org/yolo-riksarkivet",
        revision="main",
        category="required",
        category_label="Required for Handwritten",
        approx_size_bytes=233 * 1024 * 1024,
        size_label="~233 MB",
        description=(
            "Finds text regions and individual lines on scanned pages. Required for all "
            "handwritten models (Churro3B and TrOCR). Not required for printed jobs (Kosmos-2.5), "
            "though if installed it also helps detect and skip blank pages automatically."
        ),
        required_files=("yolov9-regions.pt", "yolov9-lines.pt"),
    ),
    ModelSpec(
        model_id="kosmos-2.5",
        display_name="Kosmos-2.5",
        repo_id="textum-org/kosmos2.5",
        revision="main",
        category="printed",
        category_label="Printed",
        approx_size_bytes=int(5.1 * 1024**3),
        size_label="~5.1 GB",
        description=(
            "Best choice for printed books, newspapers, and typed documents (historical or modern). "
            "Reads whole pages while preserving layout and reading order. "
            "Recommended: ~6.5 GB GPU memory (also runs on CPU, slower)."
        ),
        required_files=(
            "config.json",
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "tokenizer.json",
            "preprocessor_config.json",
        ),
    ),
    ModelSpec(
        model_id="churro3b",
        display_name="Churro3B",
        repo_id="textum-org/churro3b",
        revision=CHURRO_REVISION,
        category="handwritten",
        category_label="Handwritten",
        approx_size_bytes=int(7.0 * 1024**3),
        size_label="~7.0 GB",
        description=(
            "Best choice for historical handwritten documents across many languages and complex scripts. "
            "Reads full pages for higher accuracy, but needs a stronger computer "
            "(~9 GB GPU memory recommended, slow on CPU). Requires YOLO."
        ),
        required_files=(
            "config.json",
            "model.safetensors",
            "processor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ),
    ),
    ModelSpec(
        model_id="trocr",
        display_name="TrOCR",
        repo_id="textum-org/trocr-diaries-poc",
        revision="main",
        category="handwritten",
        category_label="Handwritten",
        approx_size_bytes=int(1.4 * 1024**3),
        size_label="~1.4 GB",
        description=(
            "Fast, lightweight option for handwritten pages on computers with less memory "
            "(~2 GB GPU memory, works well on CPU). "
            "Trained on small dataset of german/dutch diaries, does not generalize well. Requires YOLO."
        ),
        required_files=(
            "config.json",
            "model.safetensors",
            "preprocessor_config.json",
            "tokenizer.json",
            "vocab.json",
            "merges.txt",
        ),
    ),
)

MODEL_BY_ID: dict[str, ModelSpec] = {spec.model_id: spec for spec in MODEL_CATALOG}


def get_model_spec(model_id: str | None) -> ModelSpec | None:
    """Return the ModelSpec for *model_id*, or None if unknown."""
    if not model_id:
        return None
    return MODEL_BY_ID.get(model_id)


def list_models(category: ModelCategory | None = None) -> list[ModelSpec]:
    """Return all catalog models, optionally filtered by category."""
    if category is None:
        return list(MODEL_CATALOG)
    return [spec for spec in MODEL_CATALOG if spec.category == category]


def get_models_for_job_type(job_type: str) -> list[ModelSpec]:
    """Return selectable OCR models for a job_type ('printed' or 'handwritten')."""
    if job_type not in ("printed", "handwritten"):
        return []
    return [spec for spec in MODEL_CATALOG if spec.category == job_type]


def get_model_dir(model_id: str, models_root: Path | None = None) -> Path:
    """Return the filesystem directory where *model_id* is installed."""
    root = models_root if models_root is not None else get_models_dir()
    return root / model_id


def get_model_staging_dir(model_id: str, models_root: Path | None = None) -> Path:
    """Return the temporary download staging directory for *model_id*."""
    root = models_root if models_root is not None else get_models_dir()
    return root / DOWNLOAD_STAGING_DIRNAME / model_id


def is_model_installed(model_id: str, models_root: Path | None = None) -> bool:
    """Return True if *model_id* is completely installed and valid on disk."""
    spec = get_model_spec(model_id)
    if spec is None:
        return False

    model_dir = get_model_dir(model_id, models_root=models_root)
    if not model_dir.is_dir() or model_dir.is_symlink():
        return False

    # Any leftover partial download files indicate an incomplete state.
    if any(model_dir.rglob("*.part")):
        return False

    for rel_path in spec.required_files:
        candidate = model_dir / rel_path
        if not candidate.is_file() or candidate.stat().st_size <= 0:
            return False

    # If a completion manifest exists, verify every recorded file & size.
    marker_path = model_dir / MODEL_COMPLETION_MARKER
    if marker_path.exists():
        try:
            manifest = json.loads(marker_path.read_text(encoding="utf-8"))
            files = manifest.get("files")
            if not isinstance(files, dict) or not files:
                return False
            for rel_path, meta in files.items():
                target = model_dir / rel_path
                if not target.is_file():
                    return False
                expected_size = meta.get("size") if isinstance(meta, dict) else None
                if isinstance(expected_size, int) and target.stat().st_size != expected_size:
                    return False
        except (OSError, ValueError, TypeError):
            return False

    return True


def get_model_install_status(model_id: str, models_root: Path | None = None) -> str:
    """Return 'installed', 'incomplete', or 'not_installed'."""
    if is_model_installed(model_id, models_root=models_root):
        return "installed"

    model_dir = get_model_dir(model_id, models_root=models_root)
    staging_dir = get_model_staging_dir(model_id, models_root=models_root)
    if (model_dir.is_dir() and any(model_dir.iterdir())) or (staging_dir.is_dir() and any(staging_dir.iterdir())):
        return "incomplete"
    return "not_installed"


def get_installed_model_size(model_id: str, models_root: Path | None = None) -> int:
    """Return total bytes occupied by *model_id* on disk (0 if not present)."""
    model_dir = get_model_dir(model_id, models_root=models_root)
    if not model_dir.is_dir():
        return 0
    total = 0
    for path in model_dir.rglob("*"):
        if path.is_file() and not path.is_symlink():
            try:
                total += path.stat().st_size
            except OSError:
                pass
    return total


def get_total_installed_models_size(models_root: Path | None = None) -> int:
    """Return total bytes occupied by all catalog models on disk."""
    return sum(get_installed_model_size(spec.model_id, models_root=models_root) for spec in MODEL_CATALOG)


def format_bytes(num_bytes: int | float) -> str:
    """Format byte count into a readable string (e.g. '5.10 GB', '233 MB')."""
    value = max(0.0, float(num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            if unit in ("B", "KB"):
                return f"{int(value)} {unit}"
            if unit == "MB":
                return f"{value:.0f} {unit}" if value >= 100 else f"{value:.1f} {unit}"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return "0 B"


def validate_engine_ready(engine: str | None, models_root: Path | None = None) -> tuple[bool, str | None, str | None]:
    """Check whether a specific OCR engine and required YOLO segmentation weights exist."""
    spec = get_model_spec(engine)
    if spec is None or spec.category not in ("printed", "handwritten"):
        return (
            False,
            "No Model Selected",
            "No valid OCR model is selected. Please choose a model on the Home screen.",
        )

    if not is_model_installed(spec.model_id, models_root=models_root):
        return (
            False,
            "Model Not Found",
            f"The selected model '{spec.display_name}' could not be found on disk.\n\n"
            "Please download it in the Model Hub before starting OCR.",
        )

    if spec.category == "handwritten" and not is_model_installed("yolo", models_root=models_root):
        yolo_spec = MODEL_BY_ID["yolo"]
        return (
            False,
            "Required Segmentation Model Missing",
            f"The required '{yolo_spec.display_name}' model could not be found on disk.\n\n"
            "Handwritten OCR models (Churro3B and TrOCR) require it to detect text lines. "
            "Please download it in the Model Hub.",
        )

    return True, None, None


def validate_job_models(
    job_type: str,
    model_id: str | None,
    models_root: Path | None = None,
) -> tuple[bool, str | None, str | None]:
    """Validate that a model is selected for *job_type*, installed on disk, and YOLO is installed."""
    if job_type not in ("printed", "handwritten"):
        return False, "Invalid Job Type", f"Unsupported job type: {job_type}"

    spec = get_model_spec(model_id)
    if spec is None or spec.category != job_type:
        return (
            False,
            "No Model Selected",
            f"No {job_type} model is selected.\n\n"
            f"Please select a {job_type} model under 'Model to use' on the Home screen "
            "(and download it in the Model Hub if needed).",
        )

    return validate_engine_ready(spec.model_id, models_root=models_root)
