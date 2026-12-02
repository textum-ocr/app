"""
fetch_models.py — Download textum model weights from Hugging Face.

Run this script once before launching the application to populate
resources/models/ with the required model files.

Usage:
    python scripts/fetch_models.py -p /path/to/resources

The script downloads four model families from the textum-org organisation on
Hugging Face and places them in the directories the application expects:

    textum-org/trocr-diaries-poc      →  resources/models/trocr/
    textum-org/kosmos2.5              →  resources/models/kosmos-2.5/
    textum-org/yolo-riksarkivet-onnx  →  resources/models/yolo/
    textum-org/churro3b               →  resources/models/churro3b/

Churro is pinned to the inspected revision for reproducible offline delivery.
Its upstream snapshot currently lacks license/provenance information; confirm
redistribution rights before shipping a bundle containing those weights.
"""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

CHURRO_REVISION = "2e9b52d8d8456f86f7b431e54e9a4f873d1ab773"


def fetch_all(resources_dir: Path) -> None:

    models = [
        {
            "repo_id": "textum-org/trocr-diaries-poc",
            "local_dir": resources_dir / "models" / "trocr",
        },
        {
            "repo_id": "textum-org/kosmos2.5",
            "local_dir": resources_dir / "models" / "kosmos-2.5",
        },
        {
            "repo_id": "textum-org/yolo-riksarkivet-onnx",
            "local_dir": resources_dir / "models" / "yolo",
        },
        {
            "repo_id": "textum-org/churro3b",
            "local_dir": resources_dir / "models" / "churro3b",
            "revision": CHURRO_REVISION,
        },
    ]

    for m in models:
        repo_id = m["repo_id"]
        local_dir = m["local_dir"]
        local_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {repo_id} → {local_dir} ...")
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "rust_model*"],
            **({"revision": m["revision"]} if "revision" in m else {}),
        )
        print(f"  done.")

    print("\nAll models downloaded successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download textum model weights from Hugging Face."
    )
    parser.add_argument(
        "-p", "--path",
        required=True,
        type=Path,
        metavar="RESOURCES_DIR",
        help="Path to the resources/ folder.",
    )
    args = parser.parse_args()
    fetch_all(resources_dir=args.path)
