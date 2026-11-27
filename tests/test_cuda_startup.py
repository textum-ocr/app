"""Run the real startup prefix in child processes; never import Qt/CUDA/models."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
KEYS = ("CUDA_LAUNCH_BLOCKING", "CUDA_DEVICE_ORDER", "PYTORCH_CUDA_ALLOC_CONF",
        "PYTORCH_ALLOC_CONF", "PYTORCH_JIT", "HF_HUB_OFFLINE", "YOLO_OFFLINE")
PROBE = """
import builtins, json, os, sys
with open(sys.argv[1], encoding='utf-8') as stream:
    source = compile(stream.read(), sys.argv[1], 'exec')
class ImportBoundary(Exception):
    pass
def before_import(name, *args, **kwargs):
    if name == 'os':
        return os
    if name == 'sys':
        return sys
    keys = json.loads(sys.argv[2])
    print(json.dumps({'first_import': name, 'values': {key: os.environ.get(key) for key in keys},
                      'torch_loaded': 'torch' in sys.modules, 'qt_loaded': 'PySide6' in sys.modules}))
    raise ImportBoundary()
builtins.__import__ = before_import
try:
    exec(source, {'__name__': '__main__'})
except ImportBoundary:
    pass
"""


class CUDAStartupTests(unittest.TestCase):
    def startup(self, overrides=None):
        environment = {key: value for key, value in os.environ.items() if key not in KEYS}
        environment.update(overrides or {})
        process = subprocess.run([sys.executable, "-c", PROBE, str(ROOT / "textum.py"), json.dumps(KEYS)],
                                 env=environment, text=True, capture_output=True, check=True, timeout=15)
        result = json.loads(process.stdout)
        self.assertEqual(result["first_import"], "ultralytics")
        self.assertFalse(result["torch_loaded"])
        self.assertFalse(result["qt_loaded"])
        return result["values"]

    def test_defaults_are_set_before_first_third_party_import(self):
        values = self.startup()
        self.assertEqual(values["CUDA_LAUNCH_BLOCKING"], "1")
        self.assertEqual(values["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")

    def test_explicit_cuda_overrides_preserved(self):
        values = self.startup({"CUDA_LAUNCH_BLOCKING": "0", "CUDA_DEVICE_ORDER": "FASTEST_FIRST"})
        self.assertEqual(values["CUDA_LAUNCH_BLOCKING"], "0")
        self.assertEqual(values["CUDA_DEVICE_ORDER"], "FASTEST_FIRST")

    def test_each_missing_setting_defaults_independently(self):
        values = self.startup({"CUDA_LAUNCH_BLOCKING": "0"})
        self.assertEqual(values["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        values = self.startup({"CUDA_DEVICE_ORDER": "FASTEST_FIRST"})
        self.assertEqual(values["CUDA_LAUNCH_BLOCKING"], "1")

    def test_explicit_empty_values_not_replaced(self):
        values = self.startup({"CUDA_LAUNCH_BLOCKING": "", "CUDA_DEVICE_ORDER": ""})
        self.assertEqual(values["CUDA_LAUNCH_BLOCKING"], "")
        self.assertEqual(values["CUDA_DEVICE_ORDER"], "")

    def test_allocator_tuning_stays_unset_by_default(self):
        values = self.startup()
        self.assertIsNone(values["PYTORCH_CUDA_ALLOC_CONF"])
        self.assertIsNone(values["PYTORCH_ALLOC_CONF"])

    def test_explicit_allocator_settings_preserved(self):
        expected = {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128", "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
        values = self.startup(expected)
        for key, value in expected.items():
            self.assertEqual(values[key], value)

    def test_existing_offline_and_jit_defaults_preserved(self):
        values = self.startup()
        self.assertEqual(values["PYTORCH_JIT"], "0")
        self.assertEqual(values["HF_HUB_OFFLINE"], "1")
        self.assertEqual(values["YOLO_OFFLINE"], "true")
        expected = {"PYTORCH_JIT": "1", "HF_HUB_OFFLINE": "0", "YOLO_OFFLINE": "false"}
        values = self.startup(expected)
        for key, value in expected.items():
            self.assertEqual(values[key], value)

    def test_child_startup_does_not_change_test_process_environment(self):
        before = dict(os.environ)
        self.startup()
        self.assertEqual(dict(os.environ), before)


if __name__ == "__main__":
    unittest.main()
