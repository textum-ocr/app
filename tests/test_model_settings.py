"""Saved handwritten model selection, UI and actual worker/controller routing."""
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.models.settings import Settings
from app.utils import gpu_resource_manager as resources


class ModelSettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = tempfile.TemporaryDirectory(prefix="textum-settings-import-")
        cls.addClassCleanup(config.cleanup)
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen", "YOLO_CONFIG_DIR": config.name,
                                     "YOLO_OFFLINE": "true", "HF_HUB_OFFLINE": "1"}):
            cls.app = QApplication.instance() or QApplication([])
            cls.view_module = importlib.import_module("app.views.settings_view")
            cls.jobs = importlib.import_module("app.controller.job")

    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory(prefix="textum-model-settings-"))
        self.path = Path(self.directory) / "settings.json"
        self.enterContext(patch.object(Settings, "_get_settings_path", return_value=self.path))
        self.enterContext(patch.object(resources, "_cuda_fault_reason", None))
        self.enterContext(patch.object(resources.torch.cuda, "is_available", return_value=False))

    def test_new_install_defaults_to_unselected_models_and_retains_existing_settings(self):
        settings = Settings()
        self.assertIsNone(settings.selected_handwritten_model)
        self.assertIsNone(settings.selected_printed_model)
        self.assertFalse(settings.use_churro3b)
        saved = json.loads(self.path.read_text())
        self.assertIsNone(saved["selected_handwritten_model"])
        self.assertIsNone(saved["selected_printed_model"])
        self.assertEqual(saved["max_concurrent_jobs"], 3)
        self.assertIs(saved["auto_start_jobs"], True)

    def test_legacy_use_churro3b_maps_to_handwritten_model_without_rewriting_preferences(self):
        before = {"working_directory": self.directory, "max_concurrent_jobs": 7, "use_churro3b": True, "custom": "retained"}
        self.path.write_text(json.dumps(before))
        settings = Settings()
        self.assertEqual(settings.selected_handwritten_model, "churro3b")
        self.assertTrue(settings.use_churro3b)
        self.assertEqual(json.loads(self.path.read_text()), before)
        self.assertEqual(settings.max_concurrent_jobs, 7)

        before["use_churro3b"] = False
        self.path.write_text(json.dumps(before))
        self.assertEqual(Settings().selected_handwritten_model, "trocr")

    def test_selected_models_round_trip_and_generalize_boolean(self):
        settings = Settings()
        settings.selected_handwritten_model = "trocr"
        settings.selected_printed_model = "kosmos-2.5"
        self.assertEqual(Settings().selected_handwritten_model, "trocr")
        self.assertEqual(Settings().selected_printed_model, "kosmos-2.5")
        self.assertFalse(Settings().use_churro3b)

        settings.selected_handwritten_model = "churro3b"
        self.assertEqual(Settings().selected_handwritten_model, "churro3b")
        self.assertTrue(Settings().use_churro3b)

        settings.selected_handwritten_model = None
        settings.selected_printed_model = None
        reloaded = Settings()
        settings.reload()
        self.assertIsNone(reloaded.selected_handwritten_model)
        self.assertIsNone(reloaded.selected_printed_model)
        self.assertIsNone(settings.selected_handwritten_model)

    def test_dropdown_shows_saved_model_and_saves_changes(self):
        settings = Settings()
        settings.use_churro3b = False
        with patch.object(self.view_module.InfoBar, "success"):
            view = self.view_module.SettingsView()
            try:
                self.assertIn("handwritten_model", view.cards)
                self.assertEqual(view.ocr_model_switch.count(), 2)
                self.assertEqual(view.ocr_model_switch.currentText(), "TrOCR")
                view.ocr_model_switch.setCurrentText("Churro3B")
                self.assertTrue(Settings().use_churro3b)
                view.ocr_model_switch.setCurrentText("TrOCR")
                self.assertFalse(Settings().use_churro3b)
                self.assertIn("Running jobs keep their model", view.ocr_model_switch.toolTip())
            finally:
                view.close()
                view.deleteLater()

    def test_dropdown_missing_key_leaves_preferences_unchanged_on_construction(self):
        Settings()
        data = json.loads(self.path.read_text())
        data.pop("selected_handwritten_model", None)
        data["use_churro3b"] = True
        self.path.write_text(json.dumps(data))
        view = self.view_module.SettingsView()
        try:
            self.assertEqual(view.ocr_model_switch.currentText(), "Churro3B")
            self.assertEqual(json.loads(self.path.read_text()), data)
        finally:
            view.close()
            view.deleteLater()

    def test_settings_scrolls_without_compressing_lower_cards(self):
        view = self.view_module.SettingsView()
        try:
            view.resize(1000, 500)
            view.show()
            self.app.processEvents()
            scrollbar = view.scroll_area.verticalScrollBar()
            self.assertGreater(scrollbar.maximum(), 0)
            scrollbar.setValue(scrollbar.maximum())
            self.app.processEvents()
            for name in ("working_directory", "review_help_dialog", "handwritten_model"):
                card = view.cards[name]
                self.assertGreaterEqual(card.height(), card.minimumSizeHint().height())
                for label in card.findChildren(self.view_module.BodyLabel):
                    if label.wordWrap():
                        self.assertGreaterEqual(label.height(), label.heightForWidth(label.width()))
            self.assertTrue(view.scroll_area.viewport().rect().contains(
                view.ocr_model_switch.mapTo(view.scroll_area.viewport(), view.ocr_model_switch.rect().center())))
        finally:
            view.close()
            view.deleteLater()

    def test_worker_routes_nine_engine_input_combinations_and_preserves_options(self):
        for job_type, choice, prefix in (("handwritten", True, "churro3b"),
                                         ("handwritten", False, "trocr"), ("printed", True, "kosmos")):
            for input_type, suffix in (("single_image", "single_image"), ("folder", "image_folder"), ("pdf", "pdf")):
                with self.subTest(engine=prefix, input_type=input_type):
                    worker = self.jobs.JobWorker("route", input_type, "unused-input",
                        str(Path(self.directory) / "jobs"), str(Path(self.directory) / "processed_images/route"),
                        main_language="Dutch", double_pages=True, selected_rotation=180,
                        job_type=job_type, use_churro3b=choice)
                    finished, failed = [], []
                    worker.completed.connect(finished.append)
                    worker.failed.connect(lambda *a: failed.append(a))
                    with patch.object(self.jobs, f"run_{prefix}_{suffix}", return_value=[]) as selected:
                        worker.run()
                    self.assertEqual(failed, [])
                    self.assertEqual(finished, ["route"])
                    self.assertEqual(selected.call_args.args, ("unused-input", worker.images_out_dir))
                    kwargs = selected.call_args.kwargs
                    self.assertEqual(kwargs["language"], "Dutch")
                    self.assertTrue(kwargs["double_pages"])
                    self.assertEqual(kwargs["selected_rotation"], 180)
                    self.assertFalse(kwargs["should_stop_check"]())
                    self.assertEqual(kwargs.get("page_num"), 1 if input_type == "single_image" else None)
                    self.assertEqual(kwargs.get("enhance_contrast"), "auto" if prefix == "trocr" else None)

    def test_churro_cancellation_outcome_does_not_write_results(self):
        worker = self.jobs.JobWorker("cancel", "single_image", "unused",
            str(Path(self.directory) / "jobs"), str(Path(self.directory) / "processed_images/cancel"),
            job_type="handwritten")
        finished, failed = [], []
        worker.completed.connect(finished.append)
        worker.failed.connect(lambda *a: failed.append(a))
        with patch.object(self.jobs, "run_churro3b_single_image", return_value=None), \
             patch.object(self.jobs, "save_job") as save:
            worker.run()
        self.assertEqual(finished, ["cancel"])
        self.assertEqual(failed, [])
        save.assert_not_called()

    def test_controller_reloads_selection_and_snapshots_it_at_worker_start(self):
        settings = Settings()
        settings.auto_start_jobs = False
        settings.selected_handwritten_model = "churro3b"
        rows = {name: SimpleNamespace(id=name, status="pending", input_type="single_image",
                                      input_path="unused", job_type="handwritten") for name in ("a", "b")}
        db = Mock()
        db.get_job.side_effect = rows.get
        db.list_jobs.side_effect = lambda: list(rows.values())
        def update(name, changes):
            for key, value in changes.items():
                setattr(rows[name], key, value)
        db.update_job.side_effect = update
        worker_class = self.jobs.JobWorker
        with patch.object(worker_class, "start"), patch.object(self.jobs, "JobDB", return_value=db), \
             patch.object(self.jobs, "validate_job_models", return_value=(True, None, None)), \
             patch.object(self.jobs, "JobWorker", side_effect=self.jobs.JobWorker) as constructor:
            controller = self.jobs.JobController(settings)
            # Actual workers/signals, but don't launch native OCR threads.
            with patch.object(worker_class, "start"):
                self.assertTrue(controller.start_job("a"))
                first = controller.workers["a"]
                self.assertEqual(first.model_id, "churro3b")
                self.assertTrue(first.use_churro3b)
                self.assertEqual(controller.active_model_ids(), {"churro3b", "yolo"})
                second_settings = Settings()
                second_settings.selected_handwritten_model = "trocr"
                self.assertTrue(controller.start_job("b"))
                self.assertEqual(controller.workers["b"].model_id, "trocr")
                self.assertFalse(controller.workers["b"].use_churro3b)
                self.assertTrue(first.use_churro3b)
                self.assertEqual(controller.active_model_ids(), {"churro3b", "trocr", "yolo"})
                self.assertEqual(constructor.call_count, 2)

    def test_controller_blocks_start_when_model_unselected_or_missing(self):
        settings = Settings()
        settings.auto_start_jobs = False
        rows = {"a": SimpleNamespace(id="a", status="pending", input_type="single_image",
                                     input_path="unused", job_type="printed")}
        db = Mock()
        db.get_job.side_effect = rows.get
        db.list_jobs.side_effect = lambda: list(rows.values())
        with patch.object(self.jobs, "JobDB", return_value=db):
            controller = self.jobs.JobController(settings)
            self.assertFalse(controller.start_job("a"))
            self.assertEqual(controller.last_start_failure_reason[0], "No Model Selected")


if __name__ == "__main__":
    unittest.main()
