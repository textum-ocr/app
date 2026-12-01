"""Offline delivery contracts; never download pretrained weights in tests."""

import contextlib
import io
import os
from pathlib import Path
import re
import subprocess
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

    def test_builds_include_required_qwen_and_non_model_resources_without_conflicting_exclusions(self):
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
                # Model weights are downloaded via Model Hub, never bundled in dist archives.
                self.assertNotIn("--include-data-dir=./resources/=./resources/", source)
                self.assertNotIn("resources/models", source)
                self.assertIn("--include-data-dir=./resources/branding=./resources/branding", source)
                self.assertIn("--include-data-dir=./resources/fonts=./resources/fonts", source)
                self.assertIn("--include-data-dir=./resources/sfx=./resources/sfx", source)
                self.assertIn("--include-data-dir=./resources/words=./resources/words", source)
                self.assertIn("--include-data-files=./resources/check.txt=./resources/check.txt", source)
                self.assertIn("--include-package-data=certifi", source)
                self.assertIn("hf_xet", source)
                self.assertIn("qwen3", excluded)

    def test_blocklist_retains_unneeded_families_only(self):
        excluded = set((ROOT / "scripts/blocklist.conf").read_text().splitlines())
        self.assertFalse({f"transformers.models.{name}" for name in REQUIRED_QWEN} & excluded)
        self.assertIn("transformers.models.qwen3", excluded)
        self.assertIn("transformers.models.qwen2_5_omni", excluded)


class ModelAttributesTests(unittest.TestCase):
    """Exercise Git itself in disposable repos, with no LFS/network dependency."""

    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory(prefix="textum-attributes-"))
        self.repository = Path(directory)
        self.environment = dict(os.environ)
        for key in tuple(self.environment):
            if key.startswith("GIT_"):
                self.environment.pop(key)
        self.environment.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                                GIT_TERMINAL_PROMPT="0")
        self.git("init", "--quiet")
        for name in (".gitattributes", ".gitignore"):
            (self.repository / name).write_text((ROOT / name).read_text(), encoding="utf-8")

    def git(self, *arguments, input=None, cwd=None):
        return subprocess.run(["git", "-c", f"core.attributesFile={os.devnull}", *arguments],
                              cwd=cwd or self.repository, env=self.environment,
                              input=input, text=True, capture_output=True, check=True).stdout

    def attributes(self, paths):
        fields = self.git("check-attr", "-z", "--stdin", "filter", "diff", "merge", "text",
                          input="\0".join(paths) + "\0").split("\0")[:-1]
        result = {}
        for index in range(0, len(fields), 3):
            path, name, value = fields[index:index + 3]
            result.setdefault(path, {})[name] = value
        return result

    def test_all_eight_source_formats_have_effective_lfs_attributes_at_any_depth(self):
        extensions = ("onnx", "pb", "h5", "safetensors", "pt", "pth", "bin", "ckpt")
        paths = [f"{prefix}weights.{extension}" for prefix in ("", "nested/models/", "path with spaces/")
                 for extension in extensions]
        actual = self.attributes(paths)
        expected = {"filter": "lfs", "diff": "lfs", "merge": "lfs", "text": "unset"}
        self.assertEqual(set(actual), set(paths))
        for path in paths:
            self.assertEqual(actual[path], expected, path)
        rules = {line for line in (ROOT / ".gitattributes").read_text().splitlines()
                 if line.strip() and not line.startswith("#")}
        self.assertEqual(rules, {f"*.{extension} filter=lfs diff=lfs merge=lfs -text" for extension in extensions})

    def test_source_configs_plaintext_code_and_images_are_not_lfs(self):
        paths = ["README.md", "app/module.py", "dictionary.txt", "dictionary.pkl", "config.json",
                 "tokenizer.json", "fixture.jpg", "fixture.png", "weights.bin.json"]
        for path, values in self.attributes(paths).items():
            self.assertEqual(values, {name: "unspecified" for name in ("filter", "diff", "merge", "text")}, path)

    def test_download_destinations_stay_ignored_and_no_model_checkout_is_added(self):
        paths = [f"resources/models/{family}/{filename}"
                 for family in ("kosmos-2.5", "trocr", "yolo", "churro3b")
                 for filename in ("model.safetensors", "weights.pt", "config.json")]
        ignored = self.git("check-ignore", "--no-index", "-z", "--stdin", input="\0".join(paths) + "\0")
        self.assertEqual(set(ignored.split("\0")[:-1]), set(paths))
        # Read-only query of the real index; no adding, filters, hooks or migration.
        self.assertEqual(self.git("ls-files", "-z", "--", "resources/models/", cwd=ROOT), "")


if __name__ == "__main__":
    unittest.main()
