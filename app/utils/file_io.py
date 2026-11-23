import json
import os
import tempfile
from pathlib import Path


def atomic_write_json(path, data: object, indent: int = 4) -> None:
    """Write *data* as JSON to *path* atomically.

    Writes to a temporary file in the same directory, then replaces the
    target with os.replace() so a crash mid-write never produces a
    truncated or empty file.
    """
    path = Path(path)
    dir_ = path.parent
    dir_.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=dir_, suffix=".tmp")
    try:
        # The integrity digest uses LF JSON bytes on every platform.
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=indent)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
