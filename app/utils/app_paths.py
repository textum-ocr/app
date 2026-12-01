"""Platform application data paths and legacy Linux/macOS cache migration."""

import json
import logging
import os
import platform
import shutil
import sqlite3
from pathlib import Path

from app.utils.file_io import atomic_write_json
from app.utils.ocr_integrity import write_integrity

logger = logging.getLogger("AppPaths")


def get_app_data_dir() -> Path:
    """Return the persistent per-user application data directory for Textum.

    - Windows: %LOCALAPPDATA%\\textum-data (fallback: ~/.textum-data)
    - macOS:   ~/Library/Application Support/textum-data
    - Linux:   $XDG_DATA_HOME/textum-data (default: ~/.local/share/textum-data)
    """
    system = platform.system()
    if system == "Windows":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return Path(local_app_data) / "textum-data"
        return Path.home() / ".textum-data"
    if system == "Darwin":
        return Path.home() / "Library" / "Application Support" / "textum-data"

    xdg_data_home = os.environ.get("XDG_DATA_HOME")
    if xdg_data_home:
        candidate = Path(xdg_data_home).expanduser()
        if candidate.is_absolute():
            return candidate / "textum-data"
    return Path.home() / ".local" / "share" / "textum-data"


def get_legacy_cache_data_dir() -> Path | None:
    """Return the legacy ~/.cache/textum-data directory on Linux/macOS, or None on Windows."""
    if platform.system() == "Windows":
        return None
    return Path.home() / ".cache" / "textum-data"


def get_models_dir() -> Path:
    """Return the directory where Model Hub stores downloaded models."""
    return get_app_data_dir() / "models"


def _has_populated_data(directory: Path) -> bool:
    """Return True if *directory* looks like an already-initialized Textum data root."""
    if not directory.is_dir():
        return False
    markers = ("settings.json", "jobs.db", "jobs", "models")
    return any((directory / name).exists() for name in markers)


def needs_legacy_data_migration(
    old_dir: Path | None = None,
    new_dir: Path | None = None,
) -> bool:
    """Return True if legacy ~/.cache/textum-data should be migrated to the new data dir."""
    resolved_old = old_dir if old_dir is not None else get_legacy_cache_data_dir()
    if resolved_old is None:
        return False
    resolved_new = new_dir if new_dir is not None else get_app_data_dir()

    if resolved_old.is_symlink() or not resolved_old.is_dir():
        return False
    try:
        if resolved_old.resolve() == resolved_new.resolve():
            return False
    except OSError:
        return False

    try:
        has_legacy_entries = any(resolved_old.iterdir())
    except OSError:
        return False
    if not has_legacy_entries:
        return False

    # Do not trigger migration if the new directory already holds initialized data.
    if _has_populated_data(resolved_new):
        return False
    return True


def _rewrite_settings_working_directory(settings_path: Path, old_dir: Path, new_dir: Path) -> None:
    """Update working_directory in settings.json when it pointed to the legacy data root."""
    if not settings_path.is_file() or settings_path.is_symlink():
        return
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not parse settings.json during migration: %s", exc)
        return
    if not isinstance(data, dict):
        return

    current_wd = data.get("working_directory")
    if not isinstance(current_wd, str) or not current_wd:
        return

    old_candidates = {str(old_dir), str(old_dir.resolve())}
    try:
        current_resolved = str(Path(current_wd).expanduser().resolve())
    except OSError:
        current_resolved = current_wd

    if current_wd in old_candidates or current_resolved in old_candidates:
        data["working_directory"] = str(new_dir)
        atomic_write_json(str(settings_path), data)


def _build_old_prefixes(old_dir: Path, old_dir_resolved: Path) -> list[str]:
    prefixes: list[str] = []
    for candidate in (str(old_dir), str(old_dir_resolved)):
        normalized = candidate.rstrip(os.sep) + os.sep
        if normalized not in prefixes:
            prefixes.append(normalized)
    return prefixes


def _replace_path_prefix(value: object, old_prefixes: list[str], new_prefix: str) -> tuple[object, bool]:
    if not isinstance(value, str) or not value:
        return value, False
    for prefix in old_prefixes:
        if value.startswith(prefix):
            return new_prefix + value[len(prefix):], True
    return value, False


def _rewrite_job_db_paths(db_path: Path, old_prefixes: list[str], new_prefix: str) -> None:
    """Rewrite stored json_path and input_path prefixes in jobs.db that referenced the legacy root."""
    if not db_path.is_file() or db_path.is_symlink():
        return

    conn = sqlite3.connect(str(db_path))
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(jobs)")}
        target_columns = [col for col in ("json_path", "input_path") if col in columns]
        if not target_columns:
            return
        for col in target_columns:
            rows = conn.execute(f"SELECT id, {col} FROM jobs WHERE {col} IS NOT NULL").fetchall()
            updates = []
            for job_id, current_val in rows:
                updated_val, changed = _replace_path_prefix(current_val, old_prefixes, new_prefix)
                if changed:
                    updates.append((updated_val, job_id))
            if updates:
                conn.executemany(f"UPDATE jobs SET {col} = ? WHERE id = ?", updates)
        conn.commit()
    finally:
        conn.close()


def _rewrite_job_json_paths(jobs_dir: Path, old_prefixes: list[str], new_prefix: str) -> None:
    """Rewrite image_path prefixes inside migrated jobs/*.json files and refresh integrity sidecars."""
    if not jobs_dir.is_dir() or jobs_dir.is_symlink():
        return

    for json_file in sorted(jobs_dir.glob("*.json")):
        if json_file.name.endswith(".integrity.json") or json_file.is_symlink() or not json_file.is_file():
            continue
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not parse job JSON during migration (%s): %s", json_file.name, exc)
            continue

        changed = False
        is_v2 = isinstance(data, dict) and data.get("_version") == 2 and isinstance(data.get("pages"), list)
        if is_v2:
            for page in data["pages"]:
                if not isinstance(page, dict):
                    continue
                for key in ("image_path", "path"):
                    if key in page:
                        updated, did_change = _replace_path_prefix(page[key], old_prefixes, new_prefix)
                        if did_change:
                            page[key] = updated
                            changed = True
        elif isinstance(data, list):
            for entry in data:
                if not isinstance(entry, dict):
                    continue
                for key in ("image_path", "path"):
                    if key in entry:
                        updated, did_change = _replace_path_prefix(entry[key], old_prefixes, new_prefix)
                        if did_change:
                            entry[key] = updated
                            changed = True
        elif isinstance(data, dict):
            for key in ("image_path", "path"):
                if key in data:
                    updated, did_change = _replace_path_prefix(data[key], old_prefixes, new_prefix)
                    if did_change:
                        data[key] = updated
                        changed = True

        sidecar = json_file.with_suffix(".integrity.json")
        if changed:
            atomic_write_json(str(json_file), data)
            if is_v2 and sidecar.is_file() and not sidecar.is_symlink():
                try:
                    write_integrity(json_file, data)
                except Exception as exc:
                    logger.warning("Could not refresh integrity sidecar for %s: %s", json_file.name, exc)
        elif is_v2 and sidecar.is_file() and not sidecar.is_symlink():
            # Cross-filesystem moves can alter inode/ctime; refresh sidecar only if digest still matches.
            try:
                existing_sidecar = json.loads(sidecar.read_text(encoding="utf-8"))
                from app.utils.ocr_integrity import _result_digest
                if existing_sidecar.get("result_sha256") == _result_digest(json_file):
                    write_integrity(json_file, data)
            except Exception as exc:
                logger.warning("Could not refresh integrity signature for %s: %s", json_file.name, exc)


def migrate_legacy_data_dir(
    old_dir: Path | None = None,
    new_dir: Path | None = None,
) -> tuple[bool, str]:
    """Move legacy ~/.cache/textum-data contents into the new persistent app data directory.

    Preserves any custom working_directory, rewrites default working_directory,
    jobs.db path prefixes, and jobs/*.json image_path prefixes (refreshing
    matching integrity sidecars) that pointed inside old_dir.
    """
    resolved_old = old_dir if old_dir is not None else get_legacy_cache_data_dir()
    if resolved_old is None:
        return True, "No legacy data directory on this platform."
    resolved_new = new_dir if new_dir is not None else get_app_data_dir()

    if not resolved_old.is_dir() or resolved_old.is_symlink():
        return True, "Legacy data directory not found, nothing to migrate."

    try:
        logger.info("Starting legacy data directory migration: %s -> %s", resolved_old, resolved_new)
        old_dir_resolved = resolved_old.resolve()
        resolved_new.mkdir(parents=True, exist_ok=True)
        for entry in sorted(resolved_old.iterdir()):
            target = resolved_new / entry.name
            if target.exists() or target.is_symlink():
                logger.info("Skipping already existing migration target: %s", target)
                continue
            shutil.move(str(entry), str(target))

        old_prefixes = _build_old_prefixes(resolved_old, old_dir_resolved)
        new_prefix = str(resolved_new).rstrip(os.sep) + os.sep
        _rewrite_settings_working_directory(resolved_new / "settings.json", resolved_old, resolved_new)
        _rewrite_job_db_paths(resolved_new / "jobs.db", old_prefixes, new_prefix)
        _rewrite_job_json_paths(resolved_new / "jobs", old_prefixes, new_prefix)

        # Remove old_dir only if completely empty after moving everything.
        try:
            resolved_old.rmdir()
        except OSError:
            pass

        logger.info("Finished legacy data directory migration: %s -> %s", resolved_old, resolved_new)
        return True, f"Migrated Textum data from {resolved_old} to {resolved_new}."
    except Exception as exc:
        logger.exception("Failed migrating legacy data directory from %s to %s", resolved_old, resolved_new)
        return False, f"Failed to migrate data from {resolved_old} to {resolved_new}: {exc}"
