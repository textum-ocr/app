from os import environ
import gc
import logging
from numpy import array, ndarray
from typing import Dict, List, Any, Optional
from torch.cuda import is_available as cuda_is_available, empty_cache as cuda_empty_cache
from torch import float16, float32, no_grad
from PIL import Image as PIL_Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from app.models.model_registry import get_model_dir
from app.utils.generation_cancel import (
    active_stop_check_context,
    build_stopping_criteria,
    is_stop_requested,
)
from app.utils.model_lock import acquire_model_lock_with_cancellation
from app.utils.gpu_resource_manager import (
    select_model_device, report_cuda_fault, ensure_device_usable, safe_cuda_cleanup,
    is_cuda_error, cuda_fault_reason,
)
from app.utils.log_context import set_page_id, reset_page_id
from .postprocessing import apply_language_processing
from .preprocessing import enhance_contrast_for_ocr, preprocess_single_image, preprocess_image_folder, preprocess_pdf_file, add_page_identifiers
from .yolo_segmentation import segment_lines_from_path_yolo
from threading import Lock

logger = logging.getLogger("TrOCR")

# global lock to prevent concurrent model loading (prevents meta tensor race condition)
_model_load_lock = Lock()

def _load_trocr_model_and_processor(should_stop_check=None, *, fallback_callback=None, force_cpu=False):
    """load trocr model for handwritten text recognition"""
    environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    # use local finetuned trocr model files downloaded via Model Hub
    repo = str(get_model_dir("trocr"))

    logger.info("acquiring model load lock...")
    acquired = acquire_model_lock_with_cancellation(_model_load_lock, should_stop_check)
    if not acquired:
        return None  # cancelled while waiting for lock

    model = processor = device = None
    try:
        device, _ = select_model_device("trocr", fallback_callback, force_cpu=force_cpu)
        dtype = float16 if device == "cuda" else float32
        ensure_device_usable(device)
        logger.info(f"using device: {device} with dtype: {dtype}")
        model = VisionEncoderDecoderModel.from_pretrained(
            repo, dtype=dtype, device_map=device, local_files_only=True
        )
        processor = TrOCRProcessor.from_pretrained(repo, use_fast=False, local_files_only=True)
        model.eval()  # set to evaluation mode
        logger.info("trocr model loaded successfully")
        return model, processor, device, dtype
    except Exception as e:
        report_cuda_fault(e)
        model = processor = None
        gc.collect()
        if device == "cuda":
            safe_cuda_cleanup(cuda_empty_cache, cuda_is_available)
        logger.error(f"failed to load trocr model: {e}")
        raise
    finally:
        _model_load_lock.release()

def _run_trocr_on_image(image: PIL_Image.Image, model, processor, device: str, dtype) -> str:
    """run trocr on a single image"""
    try:
        ensure_device_usable(device)
        # ensure image is RGB
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # process image
        pixel_values = processor(image, return_tensors="pt").pixel_values
        ensure_device_usable(device)
        pixel_values = pixel_values.to(device)

        # generate text
        if is_stop_requested():
            return ""
        stopping_criteria = build_stopping_criteria()
        with no_grad():
            ensure_device_usable(device)
            if stopping_criteria is not None:
                generated_ids = model.generate(pixel_values, stopping_criteria=stopping_criteria)
            else:
                generated_ids = model.generate(pixel_values)
        if is_stop_requested():
            return ""

        # decode generated text
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        return generated_text.strip()

    except Exception as e:
        report_cuda_fault(e)
        logger.error(f"failed to run trocr on image: {e}")
        raise

def _run_trocr_on_line(line_data: Dict[str, Any], model, processor, device: str, dtype, language: str = "Unset", enhance_contrast: str = "auto", save_line_images: bool = False, output_dir: str = None, line_index: int = 0) -> Dict[str, Any]:
    """run trocr on a single line and return structured result

    Args:
        line_data: dictionary containing line image and metadata
        model: TrOCR model
        processor: TrOCR processor
        device: device to run on
        dtype: data type for model
        language: language for postprocessing
        enhance_contrast: contrast enhancement method for OCR
        save_line_images: if True, save processed line images before OCR
        output_dir: directory to save line images (required if save_line_images=True)
        line_index: index of this line for filename
    """
    try:
        line_image = line_data['line_image']
        bbox = line_data['bbox']

        # convert numpy array to PIL image if needed
        if isinstance(line_image, ndarray):
            if len(line_image.shape) == 3:
                line_pil = PIL_Image.fromarray(line_image)
            else:
                line_pil = PIL_Image.fromarray(line_image, mode='L').convert('RGB')
        elif isinstance(line_image, PIL_Image.Image):
            # already PIL image
            line_pil = line_image
        else:
            raise TypeError(f"unexpected line_image type {type(line_image)}")

        # apply OCR-specific contrast enhancement to line crop
        if enhance_contrast != "none":
            line_pil = enhance_contrast_for_ocr(line_pil, method=enhance_contrast)

        # optionally save processed line image before OCR
        if save_line_images and output_dir:
            from pathlib import Path
            lines_dir = Path(output_dir) / "trocr_line_inputs"
            lines_dir.mkdir(parents=True, exist_ok=True)
            line_filename = lines_dir / f"line_{line_index:04d}.jpg"
            line_pil.save(str(line_filename), "JPEG", quality=95)
            logger.debug(f"saved processed line image to {line_filename}")

        # run recognition
        text = _run_trocr_on_image(line_pil, model, processor, device, dtype)

        # create one original_annotated entry matching the shared OCR page schema
        result = {
            "text": text,
            "bbox": list(bbox) if isinstance(bbox, tuple) else bbox  # ensure bbox is a list
        }

        return result

    except Exception as e:
        report_cuda_fault(e)
        logger.error(f"failed to process line {line_data.get('line_number', 'unknown')}: {e}")
        raise RuntimeError(f"TrOCR line {line_index} (source line {line_data.get('line_number', 'unknown')}) failed: {e}") from e

def _run_trocr_on_lines(lines: List[Dict[str, Any]], language: str = "Unset", enhance_contrast: str = "auto",
                        save_line_images: bool = False, output_dir: str = None,
                        should_stop_check=None, *, force_cpu=False) -> Optional[Dict[str, Any]]:
    """Recognize one page's lines with a page-owned model/processor.

    Args:
        lines: list of line dictionaries with 'line_image', 'bbox', 'line_number'
        language: language for postprocessing
        enhance_contrast: contrast enhancement method for OCR
        save_line_images: if True, save processed line images before OCR
        output_dir: directory to save line images (required if save_line_images=True)
        should_stop_check: optional callable returning True when job is cancelled
        force_cpu: bypass CUDA preflight for this page-owned recognition load
    """
    if should_stop_check and should_stop_check():
        return None
    load_result = _load_trocr_model_and_processor(should_stop_check, force_cpu=force_cpu)
    if load_result is None:
        return None
    model, processor, device, dtype = load_result
    del load_result  # Do not retain a second ownership reference during cleanup.
    try:
        if should_stop_check and should_stop_check():
            return None
        results = []
        with active_stop_check_context(should_stop_check):
            for idx, line_data in enumerate(lines):
                if should_stop_check and should_stop_check():
                    logger.info("trocr line processing cancelled")
                    return None
                result = _run_trocr_on_line(line_data, model, processor, device, dtype, language, enhance_contrast, save_line_images, output_dir, idx)
                if should_stop_check and should_stop_check():
                    logger.info("trocr line processing cancelled")
                    return None
                result["line_id"] = idx
                results.append(result)

        # extract text lines for main output
        text_lines = [result["text"] for result in results]

        # create final result structure
        final_result = {
            "lines": text_lines,
            "original_annotated": results,
            "line_map": [result["line_id"] for result in results],
            "image_path": None,  # will be set by calling function
            "error": None
        }

        # apply language-specific processing
        final_result = apply_language_processing(final_result, language)

        return final_result

    except Exception as e:
        report_cuda_fault(e)
        logger.error(f"failed to run trocr on lines: {e}")
        raise
    finally:
        # Release before cache cleanup/next page, without GPU-to-CPU transfer.
        model = processor = None
        gc.collect()
        if device == "cuda" and safe_cuda_cleanup(cuda_empty_cache, cuda_is_available):
            logger.debug("cleared cuda cache after trocr page")

def _run_trocr_page(info, language, enhance_contrast, save_line_images, output_dir,
                    should_stop_check, *, force_cpu):
    """One complete attempt: fresh segmentation, fallback crop and recognition."""
    if should_stop_check and should_stop_check():
        return None
    lines = segment_lines_from_path_yolo(
        image_path=info["image_path"], region_confidence=0.5, line_confidence=0.15,
        force_cpu=force_cpu,
    )
    if should_stop_check and should_stop_check():
        return None
    if not lines:
        logger.warning(f"no lines segmented from {info['image_path']}, treating as single line")
        with PIL_Image.open(info["image_path"]) as image:
            lines = [{
                "line_image": array(image), "bbox": (0, 0, image.width, image.height),
                "line_number": 0, "y_start": 0, "y_end": image.height, "confidence": 0.0,
            }]
    result = _run_trocr_on_lines(lines, language, enhance_contrast, save_line_images,
                                 output_dir, should_stop_check, force_cpu=force_cpu)
    if result is not None and result.get("error"):
        raise RuntimeError(str(result["error"]))
    return result


def _process_page_info(page_info: List[Dict[str, Any]], language: str, enhance_contrast: str, log_prefix: str = "processing",
                       save_line_images: bool = False, output_dir: str = None,
                       should_stop_check=None) -> Optional[List[Dict[str, Any]]]:
    """process a list of page info dictionaries with HTR

    Args:
        page_info: list of page info dictionaries with image_path and page_id
        language: language for postprocessing
        enhance_contrast: contrast enhancement method
        log_prefix: prefix for logging messages
        save_line_images: if True, save processed line images before OCR
        output_dir: directory to save line images (required if save_line_images=True)
        should_stop_check: optional callable returning True when job is cancelled

    Returns:
        list of HTR results
    """
    results = []
    force_cpu = cuda_fault_reason() is not None
    for i, info in enumerate(page_info, start=1):
        if should_stop_check and should_stop_check():
            logger.info("trocr page processing cancelled")
            return results

        page_token = set_page_id(str(info["page_id"]))
        logger.info(f"{log_prefix} {i}/{len(page_info)}: {info['image_path']}")

        try:
            logger.info(f"page OCR started: {info['image_path']}")
            retry_reason = None
            try:
                result = _run_trocr_page(info, language, enhance_contrast, save_line_images,
                                         output_dir, should_stop_check, force_cpu=force_cpu)
            except Exception as error:
                report_cuda_fault(error)
                if force_cpu or not is_cuda_error(error):
                    raise
                retry_reason = str(error) or type(error).__name__
                force_cpu = True
                logger.warning("CUDA page attempt failed; retrying whole page on CPU: %s", retry_reason)
            # Leave the exception handler before retrying: do not keep failed
            # inference frames/models alive as an implicit exception context.
            if retry_reason is not None:
                gc.collect()
                if should_stop_check and should_stop_check():
                    return None
                try:
                    result = _run_trocr_page(info, language, enhance_contrast, save_line_images,
                                             output_dir, should_stop_check, force_cpu=True)
                except Exception as error:
                    raise RuntimeError(f"CPU retry failed after CUDA failure ({retry_reason}): {error}") from error
                if should_stop_check and should_stop_check():
                    return None
            if result is None:
                return None  # Cancelled during load/lock wait; never turn into an OCR error.
            result["ocr_diagnostics"] = {
                "engine": "trocr", "status": "processed", "output_kind": "full_transcription",
            }
            if retry_reason is not None:
                result["ocr_diagnostics"]["recovery_events"] = [{
                    "kind": "cpu_retry", "reason": retry_reason, "device": "cpu", "succeeded": True,
                }]
            result["page_id"] = info["page_id"]
            result["image_path"] = info["image_path"]
            results.append(result)
            logger.info(f"page OCR finished ({len(result.get('lines') or [])} line(s))")

        except Exception as e:
            report_cuda_fault(e)
            logger.error(f"failed to process page {info['image_path']}: {e}")
            raise RuntimeError(
                f"TrOCR page {i}/{len(page_info)} page_id={info['page_id']} "
                f"path={info['image_path']} failed: {e}"
            ) from e
        finally:
            reset_page_id(page_token)

    return results


def run_trocr_processed_page(image_path: str, page_id: str, language: str = "Unset",
                             should_stop_check=None) -> Optional[Dict[str, Any]]:
    """Recognize an already-processed page without preprocessing it again."""
    results = _process_page_info([{"image_path": image_path, "page_id": page_id}],
                                 language, "auto", should_stop_check=should_stop_check)
    return results[0] if results else None


def run_trocr_single_image(image_path: str, output_dir: str, page_num: int = 1, language: str = "Unset", double_pages: bool = False, selected_rotation: int = 0, enhance_contrast: str = "auto", save_line_images: bool = False, should_stop_check=None) -> Optional[List[Dict[str, Any]]]:
    """run trocr on a single image with yolo line segmentation

    Args:
        image_path: path to image file
        output_dir: directory for output
        page_num: page number for labeling
        language: language for postprocessing
        double_pages: whether to split double pages
        selected_rotation: rotation angle (0, 90, 180, 270)
        enhance_contrast: contrast enhancement method - "auto", "clahe", "autocontrast", or "none"
        save_line_images: if True, save processed line images before OCR (for debugging)
        should_stop_check: optional callable returning True when job is cancelled
    """
    try:
        # preprocess the image (split if double pages) - same as Kosmos
        processed_paths = preprocess_single_image(image_path, output_dir, page_num, double_pages, selected_rotation)

        # add page identifiers (handles "1", "1.1", "1.2" format)
        page_info = add_page_identifiers(processed_paths, double_pages)

        # process all pages using shared logic
        return _process_page_info(page_info, language, enhance_contrast, "processing image",
                                  save_line_images, output_dir, should_stop_check)
    except Exception as e:
        report_cuda_fault(e)
        logger.error(f"failed to run trocr on single image {image_path}: {e}")
        raise

def run_trocr_image_folder(folder_path: str, output_dir: str, language: str = "Unset", double_pages: bool = False, selected_rotation: int = 0, enhance_contrast: str = "auto", save_line_images: bool = False, should_stop_check=None) -> Optional[List[Dict[str, Any]]]:
    """run trocr on all images in a folder with yolo segmentation

    Args:
        folder_path: path to folder containing images
        output_dir: directory for output
        language: language for postprocessing
        double_pages: whether to split double pages
        selected_rotation: rotation angle (0, 90, 180, 270)
        enhance_contrast: contrast enhancement method - "auto", "clahe", "autocontrast", or "none"
        save_line_images: if True, save processed line images before OCR (for debugging)
        should_stop_check: optional callable returning True when job is cancelled
    """
    try:
        # preprocess all images (split if double pages) - same as Kosmos
        processed_paths = preprocess_image_folder(folder_path, output_dir, double_pages, selected_rotation)

        # add page identifiers (handles "1", "1.1", "1.2" format)
        page_info = add_page_identifiers(processed_paths, double_pages)

        # process all pages using shared logic
        return _process_page_info(page_info, language, enhance_contrast, "processing image",
                                  save_line_images, output_dir, should_stop_check)
    except Exception as e:
        report_cuda_fault(e)
        logger.error(f"failed to run trocr on image folder {folder_path}: {e}")
        raise

def run_trocr_pdf(pdf_path: str, output_dir: str, language: str = "Unset", double_pages: bool = False, selected_rotation: int = 0, enhance_contrast: str = "auto", save_line_images: bool = False, should_stop_check=None) -> Optional[List[Dict[str, Any]]]:
    """run trocr on a PDF file with yolo segmentation

    Args:
        pdf_path: path to PDF file
        output_dir: directory for output
        language: language for postprocessing
        double_pages: whether to split double pages
        selected_rotation: rotation angle (0, 90, 180, 270)
        enhance_contrast: contrast enhancement method - "auto", "clahe", "autocontrast", or "none"
        save_line_images: if True, save processed line images before OCR (for debugging)
        should_stop_check: optional callable returning True when job is cancelled
    """
    try:
        # preprocess pdf file (extract and split if double pages) - same as Kosmos
        processed_paths = preprocess_pdf_file(
            pdf_path,
            output_dir,
            double_pages=double_pages,
            selected_rotation=selected_rotation,
        )

        if not processed_paths:
            logger.warning(f"no pages extracted from pdf: {pdf_path}")
            return []

        # add page identifiers (handles "1", "1.1", "1.2" format)
        page_info = add_page_identifiers(processed_paths, double_pages)

        # process all pages using shared logic
        return _process_page_info(page_info, language, enhance_contrast, "processing pdf page",
                                  save_line_images, output_dir, should_stop_check)
    except Exception as e:
        report_cuda_fault(e)
        logger.error(f"failed to run trocr on PDF {pdf_path}: {e}")
        raise
