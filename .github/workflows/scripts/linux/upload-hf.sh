#!/usr/bin/env bash
# Upload a built Linux release archive to Hugging Face (datasets/textum-org/releases/linux/)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
ARCHIVE_PATH="${ARCHIVE_PATH:-${1:-}}"
HF_REPO_ID="${HF_REPO_ID:-textum-org/releases}"
RUN_URL="${RUN_URL:-}"

if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv is not installed. Install uv from https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi
if [[ -z "$ARCHIVE_PATH" ]]; then
  echo "error: ARCHIVE_PATH (or first positional argument) is required" >&2
  exit 1
fi
if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "error: HF_TOKEN secret is not set for datasets/$HF_REPO_ID" >&2
  exit 1
fi

uv_args=(
  run
  --no-project
  --with "huggingface-hub>=1.0.0"
  --with "hf-xet>=1.0.0"
  python "$REPO_ROOT/.github/workflows/scripts/upload_hf_release.py"
  --repo-id "$HF_REPO_ID"
  --platform linux
  --file "$ARCHIVE_PATH"
)
if [[ -n "$RUN_URL" ]]; then
  uv_args+=(--run-url "$RUN_URL")
fi

uv "${uv_args[@]}"
