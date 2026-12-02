#!/usr/bin/env python3
"""Generate deterministic documentation screenshots in an isolated temporary workspace.

Usage:
    QT_QPA_PLATFORM=offscreen python scripts/capture_docs_screenshots.py
    QT_QPA_PLATFORM=offscreen python scripts/capture_docs_screenshots.py --out documentation/resources/screens
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from PIL import Image
from PySide6.QtCore import QEventLoop, QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import QApplication, QScrollBar
from qfluentwidgets import BodyLabel, FluentIcon, ScrollArea, ScrollBar, Theme, setTheme

from app.controller.job import JobController
from app.controller.model_downloader import ModelHubController
from app.models.job_db import Job, JobDB
from app.models.job_result import build_fresh_page_result, save_job
from app.models.model_registry import MODEL_BY_ID, MODEL_COMPLETION_MARKER
from app.models.settings import Settings
from app.utils.resource_path import get_resource_path
from app.utils.ui_fonts import configure_platform_fonts
from app.views.export_dialog import ExportFormatDialog
from app.views.home_view import HomeView, StartJobDialog
from app.views.job_control_view import JobControlView
from app.views.model_hub_view import ModelHubView
from app.views.settings_view import SettingsView
import textum


SAMPLE_IMAGE_SOURCE = REPO_ROOT / "scripts" / "assets" / "oe19.png"

# Deterministic lines and bounding boxes for the split right page of oe19.png (PAGE1.2.jpg, 537x954).
SAMPLE_LINES = [
    "39",
    "Felix Hermann ==Oestreicher==",
    "Ein jüdischer Arzt-Kalender",
    "Konzentrationslager-Tagebuch",
    "1943-1945",
    "Erste Transkription des Tagebuchs",
    "von Anneliese ==Nassuth-Broschmann==",
]

SAMPLE_ANNOTATIONS = [
    {"line_id": 0, "text": "39", "bbox": [258, 108, 282, 126]},
    {"line_id": 1, "text": "Felix Hermann Oestreicher", "bbox": [112, 154, 428, 184]},
    {"line_id": 2, "text": "Ein jüdischer Arzt-Kalender", "bbox": [54, 194, 486, 232]},
    {"line_id": 3, "text": "Konzentrationslager-Tagebuch", "bbox": [88, 256, 452, 288]},
    {"line_id": 4, "text": "1943-1945", "bbox": [208, 298, 332, 326]},
    {"line_id": 5, "text": "Erste Transkription des Tagebuchs", "bbox": [68, 728, 470, 760]},
    {"line_id": 6, "text": "von Anneliese Nassuth-Broschmann", "bbox": [64, 768, 480, 798]},
]

SAMPLE_LEFT_LINES = [
    "38",
    "Ausgenommen von der Überstellung nach Westerbork bleiben lediglich Prof.",
    "Dr. Ernst Laqueur und dessen Ehefrau Margarete, geb. Loewenthal, geb. 12.6.",
]

SAMPLE_LEFT_ANNOTATIONS = [
    {"line_id": 0, "text": "38", "bbox": [520, 108, 548, 126]},
    {"line_id": 1, "text": SAMPLE_LEFT_LINES[1], "bbox": [336, 154, 768, 174]},
    {"line_id": 2, "text": SAMPLE_LEFT_LINES[2], "bbox": [336, 174, 768, 194]},
]


def _wait(app: QApplication, ms: int = 400) -> None:
    """Run the Qt event loop for *ms* milliseconds so animations and layouts settle."""
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()
    for _ in range(6):
        app.processEvents()


def _hide_all_scrollbars(root) -> None:
    """Hide both standard Qt QScrollBars and QFluentWidgets SmoothScrollDelegate ScrollBars."""
    for sb in root.findChildren(QScrollBar):
        sb.setFixedSize(0, 0)
        sb.hide()
    for sb in root.findChildren(ScrollBar):
        sb.setFixedSize(0, 0)
        sb.hide()


def _grab_without_titlebar(window) -> QPixmap:
    """Capture *window* with the custom Fluent title bar cropped off the top."""
    pixmap = window.grab()
    title_h = window.titleBar.height() if hasattr(window, "titleBar") and window.titleBar else 0
    if 0 < title_h < pixmap.height():
        return pixmap.copy(0, title_h, pixmap.width(), pixmap.height() - title_h)
    return pixmap


def _populate_mock_installed_models(models_root: Path, installed_ids: tuple[str, ...]) -> None:
    """Create minimal valid installed model markers so Model Hub shows Installed chips."""
    for model_id in installed_ids:
        spec = MODEL_BY_ID[model_id]
        model_dir = models_root / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        files_meta = {}
        for rel_path in spec.required_files:
            target = model_dir / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"placeholder")
            files_meta[rel_path] = {"size": 11}
        manifest = {"model_id": model_id, "revision": spec.revision, "files": files_meta}
        (model_dir / MODEL_COMPLETION_MARKER).write_text(
            json.dumps(manifest),
            encoding="utf-8",
        )


def _seed_jobs(working_dir: Path, left_img: Path, right_img: Path) -> Path:
    """Create deterministic JobDB rows and a completed schema-v2 double-page job result."""
    settings = Settings()
    db = JobDB(settings)
    base_time = datetime(2026, 12, 2, 14, 30, 0)

    completed_id = "job-complete-001"
    job_json_path = working_dir / "jobs" / f"{completed_id}.json"
    job_json_path.parent.mkdir(parents=True, exist_ok=True)
    page_left = build_fresh_page_result("1.1", str(left_img), SAMPLE_LEFT_LINES, SAMPLE_LEFT_ANNOTATIONS)
    page_left["done"] = True
    page_left["ocr_diagnostics"] = {"engine": "kosmos-2.5", "status": "processed"}
    page_right = build_fresh_page_result("1.2", str(right_img), SAMPLE_LINES, SAMPLE_ANNOTATIONS)
    page_right["ocr_diagnostics"] = {"engine": "kosmos-2.5", "status": "processed"}
    save_job(
        str(job_json_path),
        {
            "_version": 2,
            "pages": [page_left, page_right],
            "ocr_diagnostics": {
                "input_pages": 1,
                "expected_pages": 2,
                "job_type": "printed",
                "input_type": "single_image",
            },
        },
    )

    # Ordered newest first: 1st Complete, 2nd Pending, 3rd Complete, 4th Cancelled.
    jobs = [
        Job(
            id=completed_id,
            name="Oestreicher Tagebuch (1943-1945)",
            job_type="printed",
            input_type="pdf",
            input_path="/Users/archivist/Documents/oestreicher_1943.pdf",
            added_time=(base_time - timedelta(minutes=5)).isoformat(),
            status="complete",
            start_time=(base_time - timedelta(minutes=5)).isoformat(),
            end_time=(base_time - timedelta(minutes=2)).isoformat(),
            error_message=None,
            json_path=str(job_json_path),
            main_language="German",
            double_pages=True,
            selected_rotation=0,
        ),
        Job(
            id="job-pending-002",
            name="Municipal Ledger Vol. 4",
            job_type="printed",
            input_type="pdf",
            input_path="/Users/archivist/Scans/ledger_vol4.pdf",
            added_time=(base_time - timedelta(minutes=15)).isoformat(),
            status="pending",
            start_time=None,
            end_time=None,
            error_message=None,
            json_path=None,
            main_language="Dutch",
            double_pages=False,
            selected_rotation=0,
        ),
        Job(
            id="job-complete-003",
            name="Diary Pages 1941-1942",
            job_type="handwritten",
            input_type="folder",
            input_path="/Users/archivist/Scans/diary_1941",
            added_time=(base_time - timedelta(hours=2)).isoformat(),
            status="complete",
            start_time=(base_time - timedelta(hours=2)).isoformat(),
            end_time=(base_time - timedelta(hours=1, minutes=42)).isoformat(),
            error_message=None,
            json_path=str(job_json_path),
            main_language="German",
            double_pages=True,
            selected_rotation=0,
        ),
        Job(
            id="job-cancelled-004",
            name="Letter Bundle Draft",
            job_type="handwritten",
            input_type="single_image",
            input_path="/Users/archivist/Scans/oe19.png",
            added_time=(base_time - timedelta(hours=5)).isoformat(),
            status="cancelled",
            start_time=(base_time - timedelta(hours=5)).isoformat(),
            end_time=(base_time - timedelta(hours=4, minutes=59)).isoformat(),
            error_message=None,
            json_path=None,
            main_language="English",
            double_pages=False,
            selected_rotation=0,
        ),
    ]
    for job in jobs:
        db.add_job(job)
    return job_json_path


def capture_all(out_dir: Path) -> None:
    if not SAMPLE_IMAGE_SOURCE.is_file():
        raise FileNotFoundError(f"Sample image not found: {SAMPLE_IMAGE_SOURCE}")

    out_dir.mkdir(parents=True, exist_ok=True)

    app = QApplication.instance() or QApplication(sys.argv)
    configure_platform_fonts(app)
    setTheme(Theme.LIGHT)

    patches = []
    if sys.platform == "darwin":
        from qframelesswindow.mac import MacFramelessWindowBase

        patches.append(patch.object(MacFramelessWindowBase, "updateFrameless"))
        patches.append(patch.object(MacFramelessWindowBase, "setSystemTitleBarButtonVisible"))

    with tempfile.TemporaryDirectory(prefix="textum-screenshots-") as tmp:
        working_dir = Path(tmp) / "textum-data"
        working_dir.mkdir(parents=True, exist_ok=True)
        models_dir = working_dir / "models"
        settings_path = working_dir / "settings.json"
        settings_path.write_text(
            json.dumps(
                {
                    "working_directory": str(working_dir),
                    "max_concurrent_jobs": 3,
                    "auto_start_jobs": True,
                    "enable_notification_sound": True,
                    "enable_download_notification_sound": True,
                    "debug_logging": False,
                    "show_review_help_dialog": False,
                    "editor_font_size": 12,
                    "selected_handwritten_model": "churro3b",
                    "selected_printed_model": "kosmos-2.5",
                }
            ),
            encoding="utf-8",
        )

        _populate_mock_installed_models(models_dir, ("yolo", "kosmos-2.5", "churro3b"))
        sample_img = working_dir / "inputs" / "oe19.png"
        sample_img.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SAMPLE_IMAGE_SOURCE, sample_img)
        left_img = sample_img
        right_img = sample_img

        patches.extend(
            [
                patch.object(Settings, "_get_settings_path", return_value=settings_path),
                patch("app.models.model_registry.get_models_dir", return_value=models_dir),
                patch("app.views.home_view.validate_installation", return_value=(True, "ok")),
                patch.object(JobController, "start_job", return_value=False),
                patch(
                    "app.views.model_hub_view.get_installed_model_size",
                    side_effect=lambda mid, models_root=None: MODEL_BY_ID[mid].approx_size_bytes,
                ),
                patch(
                    "app.views.model_hub_view.get_total_installed_models_size",
                    return_value=sum(
                        MODEL_BY_ID[mid].approx_size_bytes
                        for mid in ("yolo", "kosmos-2.5", "churro3b")
                    ),
                ),
            ]
        )

        for p in patches:
            p.start()
        try:
            job_json_path = _seed_jobs(working_dir, left_img, right_img)
            settings = Settings()
            job_controller = JobController(settings)
            model_hub_controller = ModelHubController(settings=settings, models_root=models_dir)

            window = textum.MainWindow(
                job_controller,
                settings,
                model_hub_controller=model_hub_controller,
            )
            window.setWindowTitle("Textum")
            window.setWindowIcon(QIcon(get_resource_path("resources/branding/textum-T-icon.png")))
            window.resize(1200, 800)
            window.navigationInterface.setExpandWidth(250)
            window.navigationInterface.setCollapsible(False)

            job_control_view = JobControlView(job_controller=job_controller)
            window.job_control_view = job_control_view
            model_hub_view = ModelHubView(
                model_hub_controller=model_hub_controller,
                settings=settings,
            )
            home_view = HomeView(
                job_control_view=job_control_view,
                job_controller=job_controller,
                model_hub_controller=model_hub_controller,
                open_model_hub=lambda: window.switchTo(model_hub_view),
            )
            settings_view = SettingsView()

            # Replace temporary working directory path in Settings card for deterministic output
            wd_card = settings_view.cards.get("working_directory")
            if wd_card is not None:
                for lbl in wd_card.findChildren(BodyLabel):
                    if str(working_dir) in lbl.text():
                        lbl.setText(
                            "This is where your jobs, results, logs, and downloaded models are stored.\n"
                            "~/.local/share/textum-data"
                        )

            window.addSubInterface(home_view, FluentIcon.HOME, "Home")
            window.addSubInterface(job_control_view, FluentIcon.APPLICATION, "Job Control")
            window.addSubInterface(model_hub_view, FluentIcon.CLOUD_DOWNLOAD, "Model Hub")
            window.addSubInterface(settings_view, FluentIcon.SETTING, "Settings")

            # Hide scrollbars across scrollable views for cleaner documentation screenshots
            model_hub_view.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            settings_view.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            job_control_view.jobs_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            _hide_all_scrollbars(window)

            window.show()
            _wait(app, 450)

            # 1. Home view (no title bar)
            window.switchTo(home_view)
            _wait(app, 450)
            _grab_without_titlebar(window).save(str(out_dir / "home.png"))

            # 2. Model Hub view (no title bar, wait for slide animation)
            window.switchTo(model_hub_view)
            _wait(app, 450)
            model_hub_view.storage_summary_label.setText(
                "Location: ~/.local/share/textum-data/models\n"
                "Downloaded models: 12.55 GB. Free disk space: 103.76 GB"
            )
            _wait(app, 50)
            _grab_without_titlebar(window).save(str(out_dir / "model-hub.png"))

            # 3. Settings view (no title bar, wait for slide animation)
            window.switchTo(settings_view)
            _wait(app, 450)
            _grab_without_titlebar(window).save(str(out_dir / "settings.png"))

            # 4. Job Control view (1st Complete, 2nd Pending, no title bar, scalable total)
            window.switchTo(job_control_view)
            _wait(app, 450)
            job_control_view.refresh_jobs(reset_pagination=True)
            if job_control_view._active_refresh_worker is not None:
                job_control_view._active_refresh_worker.wait(3000)
            _wait(app, 350)
            job_control_view.jobs_count_label.setText("Showing 100 of 168 jobs")
            _wait(app, 50)
            _grab_without_titlebar(window).save(str(out_dir / "jobs.png"))

            # 5. Running job card (cropped directly to the running job card)
            JobDB(settings).update_job(
                "job-pending-002",
                {
                    "status": "running",
                    "start_time": datetime(2026, 12, 2, 14, 28, 0).isoformat(),
                },
            )
            job_control_view.refresh_jobs(reset_pagination=True)
            if job_control_view._active_refresh_worker is not None:
                job_control_view._active_refresh_worker.wait(3000)
            _wait(app, 350)
            running_idx = job_control_view.job_model.index(1, 0)
            card_rect = job_control_view.jobs_list.visualRect(running_idx)
            viewport = job_control_view.jobs_list.viewport()
            top_left = viewport.mapTo(window, card_rect.topLeft())
            pad = 8
            crop_rect = QRect(
                max(0, top_left.x() - pad),
                max(0, top_left.y() - pad),
                card_rect.width() + pad * 2,
                card_rect.height() + pad * 2,
            )
            window.grab().copy(crop_rect).save(str(out_dir / "job-running.png"))

            # 6. Start New Job dialog (top + scrolled preview with oe19.png)
            window.switchTo(home_view)
            _wait(app, 450)
            start_dlg = StartJobDialog(home_view, job_type="printed")
            start_dlg.name_edit.setText("Oestreicher Tagebuch (1943-1945)")
            start_dlg.language_combo.setCurrentText("German")
            start_dlg.double_pages_switch.setChecked(True)
            start_dlg.selected_type = "single_image"
            start_dlg.selected_path = str(sample_img)
            start_dlg.path_label.setText("Selected Image: oe19.png")
            start_dlg.preview_widget.set_input("single_image", str(sample_img))
            start_dlg.start_btn.setEnabled(True)
            scroll = start_dlg.findChild(ScrollArea)
            if scroll is not None:
                scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            _hide_all_scrollbars(start_dlg)
            start_dlg.show()
            _wait(app, 350)
            start_dlg.widget.grab().save(str(out_dir / "job-creation.png"))

            if scroll is not None:
                sb = scroll.verticalScrollBar()
                sb.setValue(sb.maximum())
                _wait(app, 250)
            start_dlg.widget.grab().save(str(out_dir / "job-creation2.png"))
            start_dlg.close()

            # 7. Export Format dialog
            export_dlg = ExportFormatDialog(window)
            export_dlg.radio_docx.setChecked(True)
            export_dlg.show()
            _wait(app, 300)
            export_dlg.widget.grab().save(str(out_dir / "export-dialog.png"))
            export_dlg.close()

            window.close()
        finally:
            for p in reversed(patches):
                p.stop()


def _crop_review_header(out_dir: Path, height: int = 500) -> None:
    """Crop the top header strip from review.png into review-header.png."""
    review_path = out_dir / "review.png"
    if not review_path.is_file():
        print(f"⚠️  {review_path} not found, skipping review-header.png crop.")
        return
    with Image.open(review_path) as img:
        crop_h = min(height, img.height)
        header = img.crop((0, 0, img.width, crop_h))
        header.save(out_dir / "review-header.png")
    print(f"✅ Saved cropped header to {out_dir / 'review-header.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture documentation screenshots.")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "documentation" / "resources" / "screens",
        help="Output directory for PNG screenshots.",
    )
    args = parser.parse_args()
    capture_all(args.out)
    print(f"Saved documentation screenshots to {args.out}")
    print(
        "\n⚠️  MANUAL ACTION REQUIRED: Please capture review.png manually "
        "using a real oe19.png double-page OCR run! 📸\n"
    )
    try:
        answer = input(
            f"Have you placed the new {args.out / 'review.png'}? "
            "Crop review-header.png from it now? [Y/n]: "
        ).strip().lower()
    except EOFError:
        answer = "n"
    if answer in ("", "y", "yes"):
        _crop_review_header(args.out)
    else:
        print("Skipped cropping review-header.png.")


if __name__ == "__main__":
    main()
