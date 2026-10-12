"""Offline delivery contracts; never download pretrained weights in tests."""

import contextlib
import io
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from scripts import fetch_models


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_QWEN = {"qwen2", "qwen2_vl", "qwen2_5_vl"}


class ModelDeliveryTests(unittest.TestCase):
    def test_fetch_preserves_existing_models_and_pins_churro(self):
        with tempfile.TemporaryDirectory() as directory:
            resources = Path(directory) / "resources with spaces"
            with patch.object(fetch_models, "snapshot_download") as download:
                with contextlib.redirect_stdout(io.StringIO()):
                    fetch_models.fetch_all(resources)
            expected = [
                ("trocr-diaries-poc", "trocr"),
                ("kosmos2.5", "kosmos-2.5"),
                ("yolo-riksarkivet", "yolo"),
                ("churro3b", "churro3b"),
            ]
            self.assertEqual(len(download.call_args_list), len(expected))
            for call, (repo, folder) in zip(download.call_args_list, expected):
                self.assertEqual(call.kwargs["repo_id"], f"textum-org/{repo}")
                target = resources / "models" / folder
                self.assertEqual(call.kwargs["local_dir"], str(target))
                self.assertTrue(target.is_dir())
                self.assertEqual(call.kwargs["ignore_patterns"],
                                 ["*.msgpack", "flax_model*", "tf_model*", "rust_model*"])
                if folder == "churro3b":
                    self.assertEqual(call.kwargs["revision"], fetch_models.CHURRO_REVISION)
                    self.assertRegex(fetch_models.CHURRO_REVISION, r"^[0-9a-f]{40}$")
                else:
                    self.assertNotIn("revision", call.kwargs)

    def test_failed_download_is_not_reported_as_success(self):
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(fetch_models, "snapshot_download", side_effect=OSError("offline")):
                with contextlib.redirect_stdout(output), self.assertRaisesRegex(OSError, "offline"):
                    fetch_models.fetch_all(Path(directory))
        self.assertNotIn("All models downloaded successfully", output.getvalue())

    def test_builds_include_required_qwen_and_resources_without_conflicting_exclusions(self):
        for filename in ("build.sh", "build_and_run.ps1"):
            with self.subTest(filename=filename):
                source = (ROOT / filename).read_text()
                included = set(re.findall(r"--include-package=transformers.models.(\w+)", source))
                excluded = set(re.findall(r"--nofollow-import-to=transformers.models.(\w+)", source))
                # PowerShell exclusions are declared in an array before conversion.
                if filename.endswith("ps1"):
                    excluded |= set(re.findall(r"^\s*'transformers.models.(\w+)',?\s*$", source, re.M))
                self.assertTrue(REQUIRED_QWEN <= included)
                self.assertFalse(REQUIRED_QWEN & excluded)
                self.assertIn("--include-data-dir=./resources/=./resources/", source)
                self.assertIn("qwen3", excluded)

    def test_blocklist_retains_unneeded_families_only(self):
        excluded = set((ROOT / "scripts/blocklist.conf").read_text().splitlines())
        self.assertFalse({f"transformers.models.{name}" for name in REQUIRED_QWEN} & excluded)
        self.assertIn("transformers.models.qwen3", excluded)
        self.assertIn("transformers.models.qwen2_5_omni", excluded)


if __name__ == "__main__":
    unittest.main()
