import logging
from PySide6.QtCore import QObject, QThread, Signal, Slot, QTimer
from torch.cuda import is_available as cuda_is_available
from app.models.job_db import JobDB
from app.models.model_registry import validate_job_models
from app.models.settings import Settings
from app.modules.kosmos import run_kosmos_single_image, run_kosmos_image_folder, run_kosmos_pdf
from app.modules.trocr import run_trocr_single_image, run_trocr_image_folder, run_trocr_pdf
from app.modules.churro3b import run_churro3b_single_image, run_churro3b_image_folder, run_churro3b_pdf
from app.utils.log_context import set_job_id, reset_job_id
from app.utils.gpu_resource_manager import (
    cpu_fallback_notifications,
    cuda_fault_reason,
    model_can_use_cuda,
    ocr_execution_slot,
    report_cuda_fault,
)
from app.utils.sound import play_notification_sound
from app.models.job_result import save_job, build_fresh_page_result, normalize_ocr_diagnostics
from app.utils.ocr_integrity import count_input_pages, count_generated_pages
import os
import shutil
from pathlib import Path
from datetime import datetime

logger = logging.getLogger("JobController")

def _job_output_paths(data_root, job_id, input_path):
    """Validate every deletion target before touching any generated output."""
    if (not isinstance(job_id, str) or not job_id or job_id in {".", ".."}
        or job_id.endswith((".", " "))
        or any(char in '/\\:<>"|?*' or ord(char) < 32 for char in job_id)
        or job_id.split(".", 1)[0].upper() in {
            "CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
            *(f"LPT{i}" for i in range(1, 10)),
        }):
        raise ValueError("Invalid job ID for output cleanup")
    root = Path(data_root).resolve()
    jobs, images = root / "jobs", root / "processed_images"
    targets = (jobs / f"{job_id}.json", jobs / f"{job_id}.integrity.json", images / job_id)
    source = Path(input_path).resolve()
    for parent in (jobs, images):
        if parent.is_symlink() or parent.resolve() != parent or (parent.exists() and not parent.is_dir()):
            raise ValueError(f"Unsafe generated-output directory: {parent}")
    for target in targets:
        if target.is_symlink():
            raise ValueError(f"Refusing symlink output: {target}")
        resolved = target.resolve()
        if resolved != target:
            raise ValueError(f"Refusing redirected output: {target}")
        if source == resolved or source in resolved.parents or resolved in source.parents:
            raise ValueError(f"Generated output overlaps source input: {target}")
    for target in targets[:2]:
        if target.exists() and not target.is_file():
            raise ValueError(f"Expected a generated result file: {target}")
    if targets[2].exists() and not targets[2].is_dir():
        raise ValueError(f"Expected a generated image directory: {targets[2]}")
    return targets


def _clear_job_outputs(data_root, job_id, input_path, *, recreate=False):
    result, sidecar, images = _job_output_paths(data_root, job_id, input_path)
    try:
        result.unlink(missing_ok=True)
        sidecar.unlink(missing_ok=True)
        if images.exists():
            shutil.rmtree(images)
        remaining = [str(path) for path in (result, sidecar, images) if path.exists() or path.is_symlink()]
        if remaining:
            raise RuntimeError(f"Previous outputs remain for job {job_id}: {', '.join(remaining)}")
        if recreate:
            images.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        raise RuntimeError(f"Cannot clear previous outputs for job {job_id}: {error}") from error

def _job_uses_cuda(model_id: str | None) -> bool:
    """Return True when *model_id* should reserve the process-wide CUDA GPU slot."""
    return model_can_use_cuda(model_id, availability_query=cuda_is_available, log=logger)


def _effective_max_concurrent_jobs(configured_max: int) -> int:
    """Legacy helper returning the CUDA-serialized limit when CUDA is available."""
    if _job_uses_cuda(None):
        return 1
    return configured_max


class JobWorker(QThread):
    """Worker thread for processing a job"""
    completed = Signal(str)  # OCR outcome, not QThread's native finished signal.
    failed = Signal(str, str)
    cpu_fallback = Signal(str, str, str)
    cuda_fault = Signal(str, str)

    def __init__(self, job_id, input_type, input_path, cache_dir, images_out_dir, main_language="Unset", double_pages=False, selected_rotation=0, job_type="printed", use_churro3b=None, model_id=None):
        super().__init__()
        self.job_id = job_id
        self.input_type = input_type
        self.input_path = input_path
        self.cache_dir = cache_dir
        self.images_out_dir = images_out_dir
        self.main_language = main_language
        self.double_pages = double_pages
        self.selected_rotation = selected_rotation
        self.job_type = job_type
        # Snapshot chosen model at worker start, not a mid-job live setting.
        if model_id is not None:
            self.model_id = model_id
        elif job_type == "handwritten":
            self.model_id = "churro3b" if (True if use_churro3b is None else bool(use_churro3b)) else "trocr"
        else:
            self.model_id = "kosmos-2.5"
        self.use_churro3b = self.model_id == "churro3b"
        self._should_stop = False
        self._cpu_fallback_history = []
        self.uses_gpu = False

    def stop(self):
        self._should_stop = True

    def run(self):
        token = set_job_id(self.job_id)
        try:
            with cpu_fallback_notifications(self._on_cpu_fallback, self._on_cuda_fault):
                try:
                    with ocr_execution_slot(lambda: self._should_stop, model_name=self.model_id) as admitted:
                        if admitted:
                            self._run()
                        else:
                            self.completed.emit(self.job_id)
                except Exception as error:
                    report_cuda_fault(error)
                    logger.exception("Unhandled worker failure")
                    self.failed.emit(self.job_id, str(error))
        finally:
            reset_job_id(token)

    def _on_cpu_fallback(self, model_name, reason):
        observation = {"model": model_name, "reason": reason}
        if observation not in self._cpu_fallback_history:
            self._cpu_fallback_history.append(observation)
        logger.info("Job %s uses CPU for %s: %s", self.job_id, model_name, reason)
        self.cpu_fallback.emit(self.job_id, model_name, reason)

    def _on_cuda_fault(self, reason):
        self.cuda_fault.emit(self.job_id, reason)

    def _run(self):
        logger.info(f"starting job (type: {self.job_type}) on input path {self.input_path}")
        try:
            if self._should_stop:
                logger.info("job was cancelled before start.")
                self.completed.emit(self.job_id)
                return

            def _should_stop_check():
                return self._should_stop

            root = Path(self.cache_dir).absolute().parent
            expected = root / "processed_images" / self.job_id
            if Path(self.cache_dir).absolute() != root / "jobs" or Path(self.images_out_dir).absolute() != expected:
                raise ValueError("Worker output paths must use jobs/ and processed_images/<job ID>/")
            _clear_job_outputs(root, self.job_id, self.input_path, recreate=True)
            if self._should_stop:
                self.completed.emit(self.job_id)
                return
            if self.selected_rotation > 0:
                logger.info(f"applying user-specified rotation for job: {self.selected_rotation} degrees")
            else:
                logger.info("no user-specified rotation for job")
            
            # route to appropriate engine based on job type and snapshotted model_id
            input_pages = count_input_pages(self.input_type, self.input_path)
            if self.job_type == "handwritten":
                engine = self.model_id if self.model_id in ("churro3b", "trocr") else ("churro3b" if self.use_churro3b else "trocr")
                use_churro = engine == "churro3b"
                routes = ({
                    "single_image": run_churro3b_single_image,
                    "folder": run_churro3b_image_folder,
                    "pdf": run_churro3b_pdf,
                } if use_churro else {
                    "single_image": run_trocr_single_image,
                    "folder": run_trocr_image_folder,
                    "pdf": run_trocr_pdf,
                })
                logger.info("using %s for handwritten text recognition", engine)
                runner = routes.get(self.input_type)
                if runner is None:
                    raise RuntimeError(f"unknown input_type: {self.input_type}")
                options = {
                    "language": self.main_language, "double_pages": self.double_pages,
                    "selected_rotation": self.selected_rotation,
                    "should_stop_check": _should_stop_check,
                }
                if not use_churro:
                    options["enhance_contrast"] = "auto"
                if self.input_type == "single_image":
                    options["page_num"] = 1
                result = runner(self.input_path, self.images_out_dir, **options)
            else:
                # Kosmos for printed text
                logger.info("using Kosmos for printed text recognition")
                if self.input_type == "single_image":
                    result = run_kosmos_single_image(
                        self.input_path, 
                        self.images_out_dir, 
                        page_num=1, 
                        language=self.main_language, 
                        double_pages=self.double_pages, 
                        selected_rotation=self.selected_rotation,
                        should_stop_check=_should_stop_check
                    )
                elif self.input_type == "folder":
                    result = run_kosmos_image_folder(
                        self.input_path, 
                        self.images_out_dir, 
                        language=self.main_language, 
                        double_pages=self.double_pages, 
                        selected_rotation=self.selected_rotation,
                        should_stop_check=_should_stop_check
                    )
                elif self.input_type == "pdf":
                    result = run_kosmos_pdf(
                        self.input_path, 
                        self.images_out_dir, 
                        language=self.main_language, 
                        double_pages=self.double_pages, 
                        selected_rotation=self.selected_rotation,
                        should_stop_check=_should_stop_check
                    )
                else:
                    raise RuntimeError(f"unknown input_type: {self.input_type}")

            if result is None or self._should_stop:
                logger.info("job cancelled; skipping result write.")
                self.completed.emit(self.job_id)
                return
            
            os.makedirs(self.cache_dir, exist_ok=True)
            result_path = os.path.join(self.cache_dir, f"{self.job_id}.json")
            
            import psutil
            process = psutil.Process(os.getpid())
            mem_before_write = process.memory_info().rss / 1024 / 1024  # MB
            logger.debug(f"writing results to disk (RAM: {mem_before_write:.1f}MB)")
            
            # Wrap raw OCR page list into the v2 schema.
            # Most fresh OCR has an identity map. Mixed regional/regionless
            # crop results supply an explicit map, validated by save_job below.
            pages_v2 = []
            for page in result:
                if page.get("error"):
                    raise RuntimeError(f"OCR page {page.get('page_id', '?')} failed: {page['error']}")
                diagnostics = normalize_ocr_diagnostics(page.get("ocr_diagnostics", {
                    "engine": ("churro3b" if self.use_churro3b else "trocr") if self.job_type == "handwritten" else "kosmos-2.5",
                    "status": "processed",
                    "output_kind": "full_transcription",
                }))
                if diagnostics["status"] == "error":
                    raise RuntimeError(f"OCR page {page.get('page_id', '?')} failed: {diagnostics['error']}")
                oa = page.get("original_annotated") or []
                lines = page.get("lines") or []
                p = build_fresh_page_result(
                    page_id=str(page.get("page_id") or "1"),
                    image_path=str(page.get("image_path") or ""),
                    lines=lines,
                    original_annotated=oa,
                )
                p["done"] = bool(page.get("done"))
                if "line_map" in page:
                    p["line_map"] = page["line_map"]
                p["ocr_diagnostics"] = diagnostics
                pages_v2.append(p)

            v2_job = {"_version": 2, "pages": pages_v2, "ocr_diagnostics": {
                "input_pages": input_pages,
                "expected_pages": count_generated_pages(self.images_out_dir),
                "job_type": self.job_type, "input_type": self.input_type}}
            if self._cpu_fallback_history:
                v2_job["ocr_diagnostics"]["cpu_fallbacks"] = self._cpu_fallback_history
            save_job(result_path, v2_job)
            
            # free result data from memory after writing
            del result
            import gc
            gc.collect()
            
            mem_after_result_free = process.memory_info().rss / 1024 / 1024  # MB
            logger.debug(f"freed results from memory, freed {mem_before_write - mem_after_result_free:.1f}MB, now at {mem_after_result_free:.1f}MB")
            
            
            logger.info(f"job completed successfully. Result written to {result_path}")
            self.completed.emit(self.job_id)
        except Exception as e:
            report_cuda_fault(e)
            logger.error(f"job failed: {e}", exc_info=True)
            self.failed.emit(self.job_id, str(e))

class JobController(QObject):
    """Controller for managing job workers"""
    refresh_requested = Signal()
    cpu_fallback_changed = Signal(str, object)  # job ID, immutable (model, reason) pairs
    cuda_fault_changed = Signal(str)  # Persistent process notice, independent of job status.
    bulk_restart_active_changed = Signal(bool)
    bulk_restart_finished = Signal(object)  # Metadata-only counts, not OCR results.

    def __init__(self, settings=None):
        super().__init__()
        self.settings = settings or Settings()
        self.job_db = JobDB(self.settings)
        self.workers = {}  # job_id: worker
        self._shutting_down = False
        self._cpu_fallback_notices = {}
        self._published_cuda_fault = None
        self._bulk_restart_ids = None
        self._bulk_restart_summary = None
        self.last_start_failure_reason = None
        logger.info("job controller initialized")
        self._recover_orphaned_running_jobs()
        self.try_start_pending_jobs()

    def _recover_orphaned_running_jobs(self) -> None:
        """on app startup, running jobs have no active worker threads; convert them to pending"""
        try:
            jobs = self.job_db.list_jobs()
        except Exception as e:
            logger.warning(f"Could not load jobs for startup recovery: {e}")
            return

        orphaned = [j for j in jobs if getattr(j, 'status', None) == 'running']
        for job in orphaned:
            try:
                self.job_db.update_job(job.id, {
                    "status": "pending",
                    "start_time": None,
                    "end_time": None,
                    "error_message": None,
                    "json_path": None,
                    "device": None,
                })
            except Exception as e:
                logger.warning(f"Failed to recover orphaned running job {getattr(job, 'id', '?')}: {e}")

        if orphaned:
            logger.info(f"Recovered {len(orphaned)} orphaned running job(s) to pending on startup.")

    def begin_shutdown(self):
        """Stop dispatch before asking running jobs to cancel."""
        self._shutting_down = True
        stopped_ids = set()
        for job in self.job_db.list_jobs():
            if job.status == "running":
                self.stop_job(job.id)
                stopped_ids.add(job.id)
        for job_id, worker in list(self.workers.items()):
            if job_id not in stopped_ids:
                worker.stop()

    def try_start_pending_jobs(self) -> int:
        """fill free worker slots with pending jobs"""
        if self._shutting_down:
            return 0
        try:
            self.settings.reload()
        except Exception:
            pass

        if not self.settings.auto_start_jobs:
            return 0

        jobs = self.job_db.list_jobs()
        configured_max = max(1, int(self.settings.max_concurrent_jobs))
        running_count = self._active_job_count(jobs)
        self._publish_cuda_fault()
        if running_count >= configured_max:
            return 0

        pending_jobs = [j for j in jobs if getattr(j, 'status', None) == 'pending']
        # list_jobs() is newest-first, so reverse to process oldest pending jobs first
        pending_jobs.reverse()

        started_count = 0
        for job in pending_jobs:
            if self._active_job_count(self.job_db.list_jobs()) >= configured_max:
                break
            if self.start_job(job.id):
                started_count += 1

        if started_count > 0:
            logger.info(f"Auto-started {started_count} pending job(s).")
        return started_count

    def _active_job_count(self, jobs) -> int:
        """Reserve each job once until its thread actually exits.

        Cancelled/error/complete DB status does not mean GPU cleanup is done.
        Retained worker entries include startup and exiting workers. Preserve
        capacity accounting for running DB rows with no registered worker too.
        """
        running_ids = {j.id for j in jobs if getattr(j, 'status', None) == 'running'}
        return len(running_ids | self.workers.keys())

    def _active_gpu_job_count(self, jobs) -> int:
        """Count active workers and untracked running rows that reserve the GPU slot."""
        count = sum(1 for worker in self.workers.values() if getattr(worker, "uses_gpu", True))
        for job in jobs:
            if getattr(job, "status", None) != "running" or job.id in self.workers:
                continue
            recorded_device = getattr(job, "device", None)
            if recorded_device == "cpu":
                continue
            if recorded_device == "cuda" or _job_uses_cuda(getattr(job, "model_id", None)):
                count += 1
        return count

    def cpu_fallback_notices(self):
        """Replay transient state to newly shown/paginated views, not OCR data."""
        return {job_id: tuple(notices.items())
                for job_id, notices in self._cpu_fallback_notices.items()}

    def cuda_fault_reason(self):
        return cuda_fault_reason()

    def _publish_cuda_fault(self):
        reason = cuda_fault_reason()
        if reason is not None and reason != self._published_cuda_fault:
            self._published_cuda_fault = reason
            self.cuda_fault_changed.emit(reason)

    @Slot(str, str)
    def _on_cuda_fault(self, job_id, reason):
        worker = self.workers.get(job_id)
        if worker is None or self.sender() is not worker:
            return
        self._publish_cuda_fault()
        self.try_start_pending_jobs()

    @Slot(str, str, str)
    def _on_cpu_fallback(self, job_id, model_name, reason):
        worker = self.workers.get(job_id)
        if worker is None or self.sender() is not worker:
            return  # Stale worker or wrong-job event cannot contaminate a run.
        job = self.job_db.get_job(job_id)
        if job is None or job.status != "running":
            return
        notices = self._cpu_fallback_notices.setdefault(job_id, {})
        if getattr(worker, "model_id", None) == model_name:
            if getattr(job, "device", None) != "cpu":
                self.job_db.update_job(job_id, {"device": "cpu"})
                self.refresh_requested.emit()
        if notices.get(model_name) == reason:
            return
        notices[model_name] = reason
        self.cpu_fallback_changed.emit(job_id, tuple(notices.items()))

    def _clear_cpu_fallback(self, job_id):
        if self._cpu_fallback_notices.pop(job_id, None) is not None:
            self.cpu_fallback_changed.emit(job_id, ())

    def resolve_selected_model(self, job_type: str) -> str | None:
        """Return the currently configured model ID for *job_type*."""
        if hasattr(self.settings, "get_selected_model"):
            return self.settings.get_selected_model(job_type)
        if job_type == "handwritten":
            if hasattr(self.settings, "selected_handwritten_model"):
                return self.settings.selected_handwritten_model
            return "churro3b" if getattr(self.settings, "use_churro3b", True) else "trocr"
        if job_type == "printed":
            return getattr(self.settings, "selected_printed_model", "kosmos-2.5")
        return None

    def check_job_model_readiness(self, job_type: str, model_id: str | None = None) -> tuple[bool, str | None, str | None]:
        """Validate that the target model for *job_type* and YOLO are installed."""
        selected = model_id if model_id is not None else self.resolve_selected_model(job_type)
        return validate_job_models(job_type, selected)

    def active_model_ids(self) -> set[str]:
        """Return model IDs currently in use by active OCR workers."""
        if not self.workers:
            return set()
        models = {getattr(worker, "model_id", None) for worker in self.workers.values()}
        models.discard(None)
        models.add("yolo")
        return models

    def start_job(self, job_id) -> bool:
        self.last_start_failure_reason = None
        if self._shutting_down:
            return False
        logger.info(f"request to start job {job_id}")
        if job_id in self.workers:
            logger.info(f"worker for job {job_id} is still retained; not starting a duplicate.")
            return False
        job = self.job_db.get_job(job_id)
        if not job:
            logger.error(f"job {job_id} not found in DB.")
            return False
        if getattr(job, 'status', None) == 'running':
            logger.info(f"job {job_id} is already marked running; not starting a duplicate.")
            return False
        # reload settings to pick up changes made from Home / Settings
        try:
            self.settings.reload()
        except Exception:
            pass
        job_type = getattr(job, 'job_type', 'printed') or 'printed'
        stored_model = getattr(job, 'model_id', None) or None
        selected_model = stored_model or self.resolve_selected_model(job_type)
        ready, fail_title, fail_msg = self.check_job_model_readiness(job_type, model_id=selected_model)
        if not ready:
            self.last_start_failure_reason = (fail_title or "Model Unavailable", fail_msg or "Model is not available.")
            logger.warning("Cannot start job %s (%s): %s - %s", job_id, job_type, fail_title, fail_msg)
            return False
        jobs = self.job_db.list_jobs()
        running_count = self._active_job_count(jobs)
        configured_max = max(1, int(self.settings.max_concurrent_jobs))
        job_uses_gpu = _job_uses_cuda(selected_model)
        active_gpu_count = self._active_gpu_job_count(jobs)
        self._publish_cuda_fault()
        if running_count >= configured_max:
            self.last_start_failure_reason = ("concurrency_limit", f"Concurrency limit reached ({running_count}/{configured_max}).")
            logger.info(f"concurrency limit reached ({running_count}/{configured_max}). Not starting job {job_id}.")
            return False
        if job_uses_gpu and active_gpu_count >= 1:
            self.last_start_failure_reason = (
                "gpu_concurrency_limit",
                "Another job is already using the GPU. Only 1 GPU job can run at a time.",
            )
            logger.info(f"GPU slot busy ({active_gpu_count}/1). Not starting GPU job {job_id}.")
            return False
        self._clear_cpu_fallback(job_id)
        start_updates = {
            "status": "running",
            "start_time": datetime.now().isoformat(),
            "end_time": None,
            "error_message": None,
            "json_path": None,
            "device": "cuda" if job_uses_gpu else "cpu",
        }
        if stored_model is None and selected_model is not None:
            start_updates["model_id"] = selected_model
        self.job_db.update_job(job_id, start_updates)
        cache_dir = os.path.join(self.settings.working_directory, "jobs")
        images_out_dir = os.path.join(self.settings.working_directory, "processed_images", job_id)
        main_language = getattr(job, 'main_language', 'Unset') or 'Unset'
        double_pages = getattr(job, 'double_pages', False) or False
        selected_rotation = int(getattr(job, 'selected_rotation', 0) or 0)
        worker = JobWorker(
            job_id,
            job.input_type,
            job.input_path,
            cache_dir,
            images_out_dir,
            main_language,
            double_pages,
            selected_rotation,
            job_type,
            model_id=selected_model,
        )
        worker.uses_gpu = job_uses_gpu
        self.workers[job_id] = worker
        worker.completed.connect(self._on_job_finished)
        worker.failed.connect(self._on_job_failed)
        worker.cpu_fallback.connect(self._on_cpu_fallback)
        worker.cuda_fault.connect(self._on_cuda_fault)
        worker.finished.connect(self._on_worker_thread_finished)
        logger.info(f"starting worker thread for job {job_id}")
        worker.start()
        return True

    def restart_job(self, job_id) -> bool:
        """Discard only this inactive job's outputs, then requeue/start it."""
        job = self.job_db.get_job(job_id)
        if job is None or job_id in self.workers or job.status not in {"cancelled", "error"}:
            return False
        try:
            _clear_job_outputs(self.settings.working_directory, job_id, job.input_path)
        except Exception as error:
            logger.exception("Restart output cleanup failed for job %s", job_id)
            self.job_db.update_job(job_id, {
                "status": "error", "error_message": f"Restart cleanup failed: {error}",
                "json_path": None, "end_time": datetime.now().isoformat(),
            })
            self.refresh_requested.emit()
            return False
        self._clear_cpu_fallback(job_id)
        self.job_db.update_job(job_id, {
            "status": "pending", "start_time": None, "end_time": None,
            "error_message": None, "json_path": None, "device": None,
        })
        self.start_job(job_id)
        self.refresh_requested.emit()
        return True

    def bulk_restart_active(self) -> bool:
        return self._bulk_restart_ids is not None

    def restart_failed_and_cancelled_jobs(self) -> bool:
        """Snapshot all restartable jobs, yielding between safe single restarts.

        One batch at a time. Revalidate each job at execution time; a cancelled
        worker that has not exited cannot race destructive output cleanup.
        """
        if self.bulk_restart_active():
            return False
        # Keep oldest-first scheduling consistent with the existing pending queue.
        from collections import deque
        self._bulk_restart_ids = deque(
            job.id for job in reversed(self.job_db.list_jobs())
            if job.status in {"cancelled", "error"}
        )
        self._bulk_restart_summary = dict(
            total=len(self._bulk_restart_ids), requeued=0, started=0,
            pending=0, blocked=0, skipped=0, failed=0,
        )
        self.bulk_restart_active_changed.emit(True)
        QTimer.singleShot(0, self._restart_next_batch_job)
        return True

    def _restart_next_batch_job(self):
        if self._shutting_down:
            self._bulk_restart_ids = self._bulk_restart_summary = None
            return
        if not self._bulk_restart_ids:
            summary = dict(self._bulk_restart_summary)
            self._bulk_restart_ids = self._bulk_restart_summary = None
            self.bulk_restart_active_changed.emit(False)
            self.refresh_requested.emit()
            self.bulk_restart_finished.emit(summary)
            return
        job_id = self._bulk_restart_ids.popleft()
        summary = self._bulk_restart_summary
        try:
            job = self.job_db.get_job(job_id)
            if job is None or job.status not in {"cancelled", "error"}:
                summary["skipped"] += 1
            elif job_id in self.workers:
                summary["blocked"] += 1
            elif self.restart_job(job_id):
                state = self.job_db.get_job(job_id).status
                summary["requeued"] += 1
                summary["started" if state == "running" else "pending"] += 1
            else:
                summary["failed"] += 1
        except Exception as error:
            # A failed job must not prevent the rest of the batch being attempted.
            logger.exception("Bulk restart failed for job %s", job_id)
            summary["failed"] += 1
            try:
                self.job_db.update_job(job_id, {
                    "status": "error", "error_message": f"Bulk restart failed: {error}",
                    "end_time": datetime.now().isoformat(),
                })
            except Exception:
                logger.exception("Could not record bulk restart error for job %s", job_id)
        QTimer.singleShot(0, self._restart_next_batch_job)

    def stop_job(self, job_id):
        self._clear_cpu_fallback(job_id)
        worker = self.workers.get(job_id)
        if worker is not None:
            # Retain the slot until the native QThread.finished notification.
            logger.info(f"sending stop signal to worker for job {job_id} and setting status=cancelled.")
            self.job_db.update_job(job_id, {"status": "cancelled", "end_time": datetime.now().isoformat()})
            worker.stop()
            logger.info(f"stop requested for job {job_id}; retaining worker until thread exit.")
        else:
            self.job_db.update_job(job_id, {"status": "cancelled", "end_time": datetime.now().isoformat()})
            logger.warning(f"no running worker found for job {job_id} to stop. set status=cancelled anyways.")
            self.try_start_pending_jobs()

    @Slot()
    def _on_worker_thread_finished(self):
        """Release capacity only on Qt's native thread-exit notification."""
        worker = self.sender()
        if worker is None:
            return
        job_id = worker.job_id
        if self.workers.get(job_id) is not worker:
            return
        self.workers.pop(job_id)
        self._clear_cpu_fallback(job_id)
        worker.deleteLater()
        self.try_start_pending_jobs()
        self.refresh_requested.emit()

    @Slot(str)
    def _on_job_finished(self, job_id):
        self._clear_cpu_fallback(job_id)
        logger.info(f"job {job_id} marked as complete.")
        job = self.job_db.get_job(job_id)
        # if job was cancelled or already marked error, don't overwrite
        if job and getattr(job, 'status', None) in {"cancelled", "error"}:
            self.refresh_requested.emit()
            return
        # set json_path as well
        cache_dir = os.path.join(self.settings.working_directory, "jobs")
        result_path = os.path.join(cache_dir, f"{job_id}.json")
        self.job_db.update_job(job_id, {"status": "complete", "end_time": datetime.now().isoformat(), "json_path": result_path})
        self.refresh_requested.emit()
        
        # play notification sound if enabled
        self._play_notification_sound()

    @Slot(str, str)
    def _on_job_failed(self, job_id, error):
        report_cuda_fault(error)
        self._publish_cuda_fault()
        self._clear_cpu_fallback(job_id)
        logger.error(f"job {job_id} failed with error: {error}")
        job = self.job_db.get_job(job_id)
        if job and getattr(job, 'status', None) == "cancelled":
            return
        
        # provide user-friendly error message for common issues
        user_error = error
        if "index out of range in self" in error:
            user_error = "The input pages are too large, please crop them into separate regions and try again. (index out of range in self)"
        
        self.job_db.update_job(job_id, {"status": "error", "error_message": user_error, "end_time": datetime.now().isoformat()})
        self.refresh_requested.emit()

    def _play_notification_sound(self) -> None:
        """play notification sound when job completes"""
        if not self.settings.enable_notification_sound:
            return
        play_notification_sound()
