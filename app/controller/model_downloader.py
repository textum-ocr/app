"""Checksum-verified Hugging Face HTTPS model downloader and Model Hub controller.

Downloads directly over standard HTTPS via ``requests`` + ``certifi`` without
using ``hf_xet`` and without disabling ``HF_HUB_OFFLINE=1`` (so transformers
and huggingface_hub stay strictly offline during OCR inference).
"""

from collections import deque
from datetime import datetime, timezone
import fnmatch
import hashlib
import logging
from pathlib import Path, PurePosixPath
import shutil
import time
from typing import Callable, Iterable
from urllib.parse import quote

import certifi
import requests
from PySide6.QtCore import QObject, QThread, Signal

from app.models.model_registry import (
    IGNORE_PATTERNS,
    MODEL_COMPLETION_MARKER,
    ModelSpec,
    format_bytes,
    get_model_dir,
    get_model_install_status,
    get_model_spec,
    get_model_staging_dir,
)
from app.models.settings import Settings
from app.utils.app_paths import get_models_dir
from app.utils.file_io import atomic_write_json
from app.utils.sound import play_notification_sound

logger = logging.getLogger("ModelHub")

HF_BASE_URL = "https://huggingface.co"
CHUNK_SIZE = 256 * 1024
DISK_HEADROOM_BYTES = 200 * 1024 * 1024  # 200 MiB safety margin
PROGRESS_EMIT_INTERVAL_SEC = 0.12
REQUEST_TIMEOUT = (15, 60)


class DownloadCancelledError(Exception):
    """Raised internally when a model download is cancelled by the user."""


class ChecksumVerificationError(RuntimeError):
    """Raised when a downloaded file fails cryptographic integrity validation."""


def _is_ignored(rel_path: str) -> bool:
    name = PurePosixPath(rel_path).name
    for pattern in IGNORE_PATTERNS:
        if fnmatch.fnmatch(rel_path, pattern) or fnmatch.fnmatch(name, pattern):
            return True
    return False


def _validate_relative_repo_path(rel_path: str) -> PurePosixPath:
    """Reject unsafe remote paths (absolute paths, traversal, backslashes)."""
    if not isinstance(rel_path, str) or not rel_path or "\\" in rel_path:
        raise ValueError(f"Unsafe remote file path: {rel_path!r}")
    parsed = PurePosixPath(rel_path)
    if parsed.is_absolute() or any(part in ("", ".", "..") for part in parsed.parts):
        raise ValueError(f"Unsafe remote file path: {rel_path!r}")
    return parsed


def _compute_file_hashes(file_path: Path, *, compute_git_blob_sha1: bool = False) -> tuple[int, str, str | None]:
    """Compute (size, sha256_hex, optional git_blob_sha1_hex) for a file on disk."""
    size = file_path.stat().st_size
    sha256_hasher = hashlib.sha256()
    git_sha1_hasher = None
    if compute_git_blob_sha1:
        git_sha1_hasher = hashlib.sha1()
        git_sha1_hasher.update(f"blob {size}\0".encode("ascii"))

    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(CHUNK_SIZE)
            if not chunk:
                break
            sha256_hasher.update(chunk)
            if git_sha1_hasher is not None:
                git_sha1_hasher.update(chunk)

    return size, sha256_hasher.hexdigest(), (git_sha1_hasher.hexdigest() if git_sha1_hasher is not None else None)


def fetch_repo_file_manifest(
    session: requests.Session,
    spec: ModelSpec,
    *,
    base_url: str = HF_BASE_URL,
) -> list[dict]:
    """Fetch the recursive file listing with sizes and checksums from Hugging Face API."""
    url = f"{base_url.rstrip('/')}/api/models/{spec.repo_id}/tree/{quote(spec.revision, safe='')}?recursive=true"
    response = session.get(url, timeout=REQUEST_TIMEOUT, verify=certifi.where())
    response.raise_for_status()
    entries = response.json()
    if not isinstance(entries, list):
        raise RuntimeError(f"Unexpected Hugging Face API response for {spec.repo_id}")

    files: list[dict] = []
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("type") != "file":
            continue
        rel_path = entry.get("path")
        if not isinstance(rel_path, str) or _is_ignored(rel_path):
            continue
        _validate_relative_repo_path(rel_path)

        lfs = entry.get("lfs") if isinstance(entry.get("lfs"), dict) else None
        if lfs and isinstance(lfs.get("oid"), str):
            expected_size = int(lfs.get("size") if lfs.get("size") is not None else entry.get("size", 0))
            expected_sha256 = str(lfs["oid"]).lower()
            expected_git_sha1 = None
        else:
            expected_size = int(entry.get("size", 0))
            expected_sha256 = None
            oid = entry.get("oid")
            expected_git_sha1 = str(oid).lower() if isinstance(oid, str) and len(oid) == 40 else None

        files.append(
            {
                "path": rel_path,
                "size": expected_size,
                "sha256": expected_sha256,
                "git_sha1": expected_git_sha1,
            }
        )

    if not files:
        raise RuntimeError(f"No downloadable files found in repository {spec.repo_id}")
    return files


def verify_downloaded_file(file_path: Path, file_meta: dict) -> str:
    """Validate file size and cryptographic checksum, returning the verified SHA-256 hex digest."""
    rel_path = file_meta["path"]
    expected_size = file_meta.get("size")
    expected_sha256 = file_meta.get("sha256")
    expected_git_sha1 = file_meta.get("git_sha1")

    if not expected_sha256 and not expected_git_sha1:
        raise ChecksumVerificationError(
            f"Security error: no checksum metadata provided by server for '{rel_path}'."
        )

    actual_size, actual_sha256, actual_git_sha1 = _compute_file_hashes(
        file_path,
        compute_git_blob_sha1=bool(expected_git_sha1 and not expected_sha256),
    )

    if isinstance(expected_size, int) and expected_size > 0 and actual_size != expected_size:
        raise ChecksumVerificationError(
            f"Size mismatch for '{rel_path}': expected {expected_size} bytes, got {actual_size} bytes."
        )

    if expected_sha256:
        if actual_sha256 != expected_sha256.lower():
            raise ChecksumVerificationError(
                f"SHA-256 checksum mismatch for '{rel_path}': "
                f"expected {expected_sha256}, got {actual_sha256}."
            )
    elif expected_git_sha1:
        if actual_git_sha1 != expected_git_sha1.lower():
            raise ChecksumVerificationError(
                f"Git blob SHA-1 checksum mismatch for '{rel_path}': "
                f"expected {expected_git_sha1}, got {actual_git_sha1}."
            )

    return actual_sha256


def _promote_staging_dir(staging_dir: Path, target_dir: Path) -> None:
    """Atomically replace *target_dir* with verified *staging_dir*."""
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    backup_dir: Path | None = None
    try:
        if target_dir.exists() or target_dir.is_symlink():
            backup_dir = target_dir.parent / f".{target_dir.name}.old-{int(time.time() * 1000)}"
            target_dir.rename(backup_dir)
        staging_dir.rename(target_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            try:
                backup_dir.rename(target_dir)
            except OSError:
                pass
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def download_model(
    spec: ModelSpec,
    *,
    models_root: Path | None = None,
    session: requests.Session | None = None,
    should_cancel: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, int, float, float | None, str, str], None] | None = None,
    base_url: str = HF_BASE_URL,
) -> Path:
    """Download, checksum-verify, and atomically install *spec* into *models_root*.

    progress_callback signature:
        (downloaded_bytes, total_bytes, speed_bps, eta_seconds, phase, current_file)
    """
    root = models_root if models_root is not None else get_models_dir()
    root.mkdir(parents=True, exist_ok=True)
    staging_dir = get_model_staging_dir(spec.model_id, models_root=root)
    staging_dir.mkdir(parents=True, exist_ok=True)
    target_dir = get_model_dir(spec.model_id, models_root=root)

    def check_cancelled() -> None:
        if should_cancel is not None and should_cancel():
            raise DownloadCancelledError("Download cancelled by user.")

    owns_session = session is None
    http = session if session is not None else requests.Session()
    http.headers.setdefault("User-Agent", "textum-modelhub/1.0")

    try:
        check_cancelled()
        if progress_callback:
            progress_callback(0, spec.approx_size_bytes, 0.0, None, "fetching_metadata", "")

        files = fetch_repo_file_manifest(http, spec, base_url=base_url)
        check_cancelled()

        # Verify all required files are present in remote manifest before downloading gigabytes.
        remote_paths = {item["path"] for item in files}
        missing_required = [req for req in spec.required_files if req not in remote_paths]
        if missing_required:
            raise RuntimeError(
                f"Repository '{spec.repo_id}' is missing required file(s): {', '.join(missing_required)}"
            )

        total_bytes = sum(max(0, int(item.get("size", 0))) for item in files)

        # Calculate already-staged bytes so disk check accounts for resumable parts.
        already_downloaded = 0
        for item in files:
            rel = _validate_relative_repo_path(item["path"])
            final_file = staging_dir.joinpath(*rel.parts)
            part_file = staging_dir.joinpath(*rel.parts[:-1], rel.name + ".part")
            if final_file.is_file() and final_file.stat().st_size == item["size"]:
                already_downloaded += item["size"]
            elif part_file.is_file() and part_file.stat().st_size < item["size"]:
                already_downloaded += part_file.stat().st_size

        remaining_bytes = max(0, total_bytes - already_downloaded)
        free_bytes = shutil.disk_usage(root).free
        required_free = remaining_bytes + DISK_HEADROOM_BYTES
        if free_bytes < required_free:
            raise RuntimeError(
                f"Insufficient free disk space to download {spec.display_name}. "
                f"Need {format_bytes(required_free)}, only {format_bytes(free_bytes)} available."
            )

        downloaded_bytes = already_downloaded
        session_downloaded = 0
        start_time = time.monotonic()
        last_emit = 0.0

        def emit_progress(phase: str, current_file: str, *, force: bool = False) -> None:
            nonlocal last_emit
            if not progress_callback:
                return
            now = time.monotonic()
            if not force and (now - last_emit) < PROGRESS_EMIT_INTERVAL_SEC:
                return
            last_emit = now
            elapsed = max(0.001, now - start_time)
            speed_bps = session_downloaded / elapsed if session_downloaded > 0 else 0.0
            remaining = max(0, total_bytes - downloaded_bytes)
            eta = (remaining / speed_bps) if speed_bps > 0 and phase == "downloading" else None
            progress_callback(downloaded_bytes, total_bytes, speed_bps, eta, phase, current_file)

        emit_progress("downloading", "", force=True)

        verified_files: dict[str, dict] = {}
        for item in files:
            check_cancelled()
            rel = _validate_relative_repo_path(item["path"])
            final_file = staging_dir.joinpath(*rel.parts)
            part_file = staging_dir.joinpath(*rel.parts[:-1], rel.name + ".part")
            final_file.parent.mkdir(parents=True, exist_ok=True)

            # Reuse already-completed staged file only if it passes checksum verification.
            if final_file.is_file() and final_file.stat().st_size == item["size"]:
                try:
                    emit_progress("verifying", item["path"], force=True)
                    verified_sha256 = verify_downloaded_file(final_file, item)
                    verified_files[item["path"]] = {"size": item["size"], "sha256": verified_sha256}
                    continue
                except ChecksumVerificationError:
                    logger.warning("Staged file failed verification, re-downloading: %s", item["path"])
                    downloaded_bytes = max(0, downloaded_bytes - final_file.stat().st_size)
                    final_file.unlink(missing_ok=True)

            resume_offset = 0
            if part_file.is_file():
                part_size = part_file.stat().st_size
                if 0 < part_size < item["size"]:
                    resume_offset = part_size
                else:
                    if part_size > 0:
                        downloaded_bytes = max(0, downloaded_bytes - min(part_size, item["size"]))
                    part_file.unlink(missing_ok=True)

            encoded_path = "/".join(quote(p, safe="") for p in rel.parts)
            file_url = f"{base_url.rstrip('/')}/{spec.repo_id}/resolve/{quote(spec.revision, safe='')}/{encoded_path}"
            headers = {}
            if resume_offset > 0:
                headers["Range"] = f"bytes={resume_offset}-"

            with http.get(
                file_url,
                headers=headers,
                stream=True,
                timeout=REQUEST_TIMEOUT,
                verify=certifi.where(),
                allow_redirects=True,
            ) as resp:
                resp.raise_for_status()
                if resume_offset > 0 and resp.status_code == 206:
                    mode = "ab"
                else:
                    # Server ignored Range and returned full file; reset offset cleanly.
                    if resume_offset > 0:
                        downloaded_bytes = max(0, downloaded_bytes - resume_offset)
                        resume_offset = 0
                    mode = "wb"

                with part_file.open(mode) as out_handle:
                    for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                        check_cancelled()
                        if not chunk:
                            continue
                        out_handle.write(chunk)
                        chunk_len = len(chunk)
                        downloaded_bytes += chunk_len
                        session_downloaded += chunk_len
                        emit_progress("downloading", item["path"])

            check_cancelled()
            emit_progress("verifying", item["path"], force=True)
            try:
                verified_sha256 = verify_downloaded_file(part_file, item)
            except ChecksumVerificationError:
                part_file.unlink(missing_ok=True)
                raise

            part_file.replace(final_file)
            verified_files[item["path"]] = {"size": final_file.stat().st_size, "sha256": verified_sha256}

        check_cancelled()

        manifest_payload = {
            "model_id": spec.model_id,
            "repo_id": spec.repo_id,
            "revision": spec.revision,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "files": verified_files,
        }
        atomic_write_json(str(staging_dir / MODEL_COMPLETION_MARKER), manifest_payload)

        _promote_staging_dir(staging_dir, target_dir)
        emit_progress("completed", "", force=True)
        logger.info("Successfully downloaded and verified model '%s' to %s", spec.model_id, target_dir)
        return target_dir
    finally:
        if owns_session:
            http.close()


class ModelDownloadWorker(QThread):
    """Background worker thread downloading and verifying a single model."""

    progress = Signal(str, object, object, float, object, str, str)
    completed = Signal(str)
    failed = Signal(str, str)
    cancelled = Signal(str)

    def __init__(self, spec: ModelSpec, models_root: Path | None = None, parent=None) -> None:
        super().__init__(parent)
        self.spec = spec
        self.models_root = models_root
        self._cancel_requested = False

    def cancel(self) -> None:
        self._cancel_requested = True

    def is_cancelled(self) -> bool:
        return self._cancel_requested

    def run(self) -> None:
        def on_progress(downloaded: int, total: int, speed_bps: float, eta: float | None, phase: str, filename: str) -> None:
            self.progress.emit(self.spec.model_id, downloaded, total, speed_bps, eta, phase, filename)

        try:
            download_model(
                self.spec,
                models_root=self.models_root,
                should_cancel=self.is_cancelled,
                progress_callback=on_progress,
            )
        except DownloadCancelledError:
            logger.info("Model download cancelled: %s", self.spec.model_id)
            self.cancelled.emit(self.spec.model_id)
        except Exception as exc:
            logger.exception("Model download failed for %s", self.spec.model_id)
            self.failed.emit(self.spec.model_id, str(exc))
        else:
            self.completed.emit(self.spec.model_id)


class ModelHubController(QObject):
    """Coordinates queued model downloads, cancellation, deletion, and state notifications."""

    model_state_changed = Signal(str)
    download_progress = Signal(str, object, object, float, object, str, str)
    download_finished = Signal(str)
    download_failed = Signal(str, str)
    download_cancelled = Signal(str)
    models_changed = Signal()

    def __init__(
        self,
        settings: Settings | None = None,
        models_root: Path | None = None,
        active_models_provider: Callable[[], Iterable[str]] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.settings = settings or Settings()
        self.models_root = models_root
        self._active_models_provider = active_models_provider
        self._queue: deque[str] = deque()
        self._active_worker: ModelDownloadWorker | None = None
        self._active_model_id: str | None = None
        self._active_phase: str | None = None
        self._last_error: dict[str, str] = {}
        self._shutting_down = False

    def set_active_models_provider(self, provider: Callable[[], Iterable[str]] | None) -> None:
        self._active_models_provider = provider

    def get_models_root(self) -> Path:
        return self.models_root if self.models_root is not None else get_models_dir()

    def get_state(self, model_id: str) -> str:
        """Return live state: 'downloading', 'verifying', 'queued', 'installed', 'incomplete', or 'not_installed'."""
        if self._active_model_id == model_id and self._active_worker is not None:
            return "verifying" if self._active_phase == "verifying" else "downloading"
        if model_id in self._queue:
            return "queued"
        return get_model_install_status(model_id, models_root=self.get_models_root())

    def get_last_error(self, model_id: str) -> str | None:
        return self._last_error.get(model_id)

    def has_active_downloads(self) -> bool:
        return (self._active_worker is not None and self._active_worker.isRunning()) or bool(self._queue)

    def start_download(self, model_id: str) -> bool:
        """Queue or start downloading *model_id*."""
        spec = get_model_spec(model_id)
        if spec is None or self._shutting_down:
            return False
        if self._active_model_id == model_id or model_id in self._queue:
            return False

        self._last_error.pop(model_id, None)
        self._queue.append(model_id)
        self.model_state_changed.emit(model_id)
        self._start_next_if_idle()
        return True

    def cancel_download(self, model_id: str) -> bool:
        """Cancel a queued or actively running download."""
        if model_id in self._queue:
            self._queue.remove(model_id)
            self.model_state_changed.emit(model_id)
            self.download_cancelled.emit(model_id)
            return True

        if self._active_model_id == model_id and self._active_worker is not None:
            self._active_worker.cancel()
            return True

        return False

    def cancel_all_downloads(self) -> None:
        """Stop all queued and active downloads (e.g., on app exit)."""
        self._shutting_down = True
        queued = list(self._queue)
        self._queue.clear()
        for model_id in queued:
            self.model_state_changed.emit(model_id)
        if self._active_worker is not None:
            self._active_worker.cancel()

    def delete_model(self, model_id: str) -> tuple[bool, str]:
        """Delete an installed or partially downloaded model after safety checks."""
        spec = get_model_spec(model_id)
        if spec is None:
            return False, f"Unknown model: {model_id}"

        if self._active_model_id == model_id or model_id in self._queue:
            return False, f"Cannot delete '{spec.display_name}' while a download is active or queued."

        if self._active_models_provider is not None:
            active_models = set(self._active_models_provider())
            if model_id in active_models:
                return (
                    False,
                    f"Cannot delete '{spec.display_name}' while an active OCR job or review rerun is using it.",
                )

        root = self.get_models_root()
        target_dir = get_model_dir(model_id, models_root=root)
        staging_dir = get_model_staging_dir(model_id, models_root=root)
        try:
            if target_dir.exists():
                shutil.rmtree(target_dir)
            if staging_dir.exists():
                shutil.rmtree(staging_dir)
            self._last_error.pop(model_id, None)
            self.model_state_changed.emit(model_id)
            self.models_changed.emit()
            return True, f"Deleted '{spec.display_name}'."
        except OSError as exc:
            return False, f"Could not delete '{spec.display_name}': {exc}"

    def _start_next_if_idle(self) -> None:
        if self._shutting_down or self._active_worker is not None or not self._queue:
            return

        model_id = self._queue.popleft()
        spec = get_model_spec(model_id)
        if spec is None:
            self._start_next_if_idle()
            return

        worker = ModelDownloadWorker(spec, models_root=self.get_models_root(), parent=self)
        self._active_worker = worker
        self._active_model_id = model_id
        self._active_phase = "downloading"
        worker.progress.connect(self._on_worker_progress)
        worker.completed.connect(self._on_worker_completed)
        worker.failed.connect(self._on_worker_failed)
        worker.cancelled.connect(self._on_worker_cancelled)
        worker.finished.connect(self._on_worker_finished)
        self.model_state_changed.emit(model_id)
        worker.start()

    def _on_worker_progress(
        self,
        model_id: str,
        downloaded: int,
        total: int,
        speed_bps: float,
        eta: float | None,
        phase: str,
        filename: str,
    ) -> None:
        if self._active_model_id == model_id and self._active_phase != phase:
            self._active_phase = phase
            self.model_state_changed.emit(model_id)
        self.download_progress.emit(model_id, downloaded, total, speed_bps, eta, phase, filename)

    def _on_worker_completed(self, model_id: str) -> None:
        self._last_error.pop(model_id, None)
        try:
            self.settings.reload()
        except Exception:
            pass
        if getattr(self.settings, "enable_download_notification_sound", True):
            play_notification_sound()
        self.download_finished.emit(model_id)
        self.models_changed.emit()

    def _on_worker_failed(self, model_id: str, error: str) -> None:
        self._last_error[model_id] = error
        self.download_failed.emit(model_id, error)

    def _on_worker_cancelled(self, model_id: str) -> None:
        self.download_cancelled.emit(model_id)

    def _on_worker_finished(self) -> None:
        worker = self.sender()
        if worker is not self._active_worker:
            return
        finished_id = self._active_model_id
        self._active_worker = None
        self._active_model_id = None
        self._active_phase = None
        worker.deleteLater()
        if finished_id is not None:
            self.model_state_changed.emit(finished_id)
        self._start_next_if_idle()
