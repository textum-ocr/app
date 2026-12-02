#!/usr/bin/env bash
# Create standard Python 3.12 venv and sync dependencies via uv on Linux CI
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
PYTHON_EXE="${PYTHON_EXE:-python3}"

if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv is not installed. Install uv from https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

cd "$REPO_ROOT"
"$PYTHON_EXE" --version

# Always use standard python -m venv (not uv venv) for full Nuitka compatibility
"$PYTHON_EXE" -m venv .venv-linux
VENV_PYTHON="$REPO_ROOT/.venv-linux/bin/python"

echo "Syncing .venv-linux to requirements.txt via uv pip sync..."
uv pip sync --python "$VENV_PYTHON" --no-cache "$REPO_ROOT/requirements.txt"

"$VENV_PYTHON" -c "import torch, pypdfium2; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)"
df -h / /mnt 2>/dev/null || df -h /
