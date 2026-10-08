from os import environ, remove
import logging
from numpy import array, ndarray
from typing import Dict, List, Any, Optional
from torch.cuda import is_available as cuda_is_available, empty_cache as cuda_empty_cache
from torch import float16, float32, no_grad
from PIL import Image as PIL_Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from app.utils.resource_path import get_resource_path
from app.utils.model_lock import acquire_model_lock_with_cancellation
from app.utils.gpu_resource_manager import (
    select_model_device, report_cuda_fault, ensure_device_usable, safe_cuda_cleanup,
)
from app.utils.log_context import set_page_id, reset_page_id
from .postprocessing import apply_language_processing
from .preprocessing import enhance_contrast_for_ocr, preprocess_single_image, preprocess_image_folder, preprocess_pdf_file, add_page_identifiers
from .yolo_segmentation import segment_lines_from_path_yolo
from threading import Lock

logger = logging.getLogger("TrOCR")

# global lock to prevent concurrent model loading (prevents meta tensor race condition)
_model_load_lock = Lock()

def _load_trocr_model_and_processor(should_stop_check=None, *, fallback_callback=None):
    """load trocr model for handwritten text recognition"""
    environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    # use local finetuned trocr model files
    repo = get_resource_path("resources/models/trocr/")

    logger.info("acquiring model load lock...")
    acquired = acquire_model_lock_with_cancellation(_model_load_lock, should_stop_check)
    if not acquired:
        return None  # cancelled while waiting for lock

    try:
        device, _ = select_model_device("trocr", fallback_callback)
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
        with no_grad():
            ensure_device_usable(device)
            generated_ids = model.generate(pixel_values)

        # decode generated text
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        return generated_text.strip()

    except Exception as e:
        if report_cuda_fault(e):
            raise
        logger.error(f"failed to run trocr on image: {e}")
        return f"recognition error: {str(e)}"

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
            return {
                "text": f"error: unexpected line_image type {type(line_image)}",
                "bbox": line_data.get('bbox', (0, 0, 0, 0))
            }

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
        if report_cuda_fault(e):
            raise
        logger.error(f"failed to process line {line_data.get('line_number', 'unknown')}: {e}")
        bbox = line_data.get('bbox', (0, 0, 0, 0))
        return {
            "text": f"recognition error: {str(e)}",
            "bbox": list(bbox) if isinstance(bbox, tuple) else bbox
        }

def _run_trocr_on_lines(lines: List[Dict[str, Any]], model, processor, device: str, dtype,
                        language: str = "Unset", enhance_contrast: str = "auto",
                        save_line_images: bool = False, output_dir: str = None,
                        should_stop_check=None) -> Dict[str, Any]:
    """run trocr on a list of segmented lines

    Args:
        lines: list of line dictionaries with 'line_image', 'bbox', 'line_number'
        model: TrOCR model
        processor: TrOCR processor
        device: device to run on
        dtype: data type for model
        language: language for postprocessing
        enhance_contrast: contrast enhancement method for OCR
        save_line_images: if True, save processed line images before OCR
        output_dir: directory to save line images (required if save_line_images=True)
        should_stop_check: optional callable returning True when job is cancelled
    """
    try:
        results = []
        for idx, line_data in enumerate(lines):
            if should_stop_check and should_stop_check():
                logger.info("trocr line processing cancelled")
                break
            result = _run_trocr_on_line(line_data, model, processor, device, dtype, language, enhance_contrast, save_line_images, output_dir, idx)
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
        if report_cuda_fault(e):
            raise
        logger.error(f"failed to run trocr on lines: {e}")
        return {
            "lines": [f"trocr processing error: {str(e)}"],
            "original_annotated": [],
            "line_map": [],
            "image_path": None,
            "error": str(e)
        }

def _process_page_info(page_info: List[Dict[str, Any]], model, processor, device: str, dtype,
                       language: str, enhance_contrast: str, log_prefix: str = "processing",
                       save_line_images: bool = False, output_dir: str = None,
                       should_stop_check=None) -> List[Dict[str, Any]]:
    """process a list of page info dictionaries with HTR

    Args:
        page_info: list of page info dictionaries with image_path and page_id
        model: TrOCR model
        processor: TrOCR processor
        device: device to run on
        dtype: data type for model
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
    for i, info in enumerate(page_info, start=1):
        if should_stop_check and should_stop_check():
            logger.info("trocr page processing cancelled")
            return results

        page_token = set_page_id(str(info["page_id"]))
        logger.info(f"{log_prefix} {i}/{len(page_info)}: {info['image_path']}")

        try:
            logger.info(f"page OCR started: {info['image_path']}")
            # segment lines using YOLO on ORIGINAL image (not OCR-enhanced)
            # yolo uses its own stroke enhancement, OCR enhancement comes later
            # lower line_confidence to catch more weak/faint handwritten lines
            lines = segment_lines_from_path_yolo(
                image_path=info["image_path"],
                region_confidence=0.5,
                line_confidence=0.15
            )
            # TODO make into setting

            if not lines:
                # fallback: treat entire image as single line
                logger.warning(f"no lines segmented from {info['image_path']}, treating as single line")

                image = PIL_Image.open(info["image_path"])
                lines = [{
                    'line_image': array(image),
                    'bbox': (0, 0, image.width, image.height),
                    'line_number': 0,
                    'y_start': 0,
                    'y_end': image.height,
                    'confidence': 0.0
                }]

            # run trocr on lines with OCR enhancement applied to each line crop
            result = _run_trocr_on_lines(lines, model, processor, device, dtype,
                                         language, enhance_contrast, save_line_images, output_dir,
                                         should_stop_check)
            result["page_id"] = info["page_id"]
            result["image_path"] = info["image_path"]
            results.append(result)
            logger.info(f"page OCR finished ({len(result.get('lines') or [])} line(s))")

        except Exception as e:
            if report_cuda_fault(e):
                raise
            logger.error(f"failed to process page {info['image_path']}: {e}")
            # add error result
            results.append({
                "lines": [f"processing error: {str(e)}"],
                "original_annotated": [],
                "line_map": [],
                "page_id": info["page_id"],
                "image_path": info["image_path"],
                "error": str(e)
            })
            logger.warning("page OCR finished with error")
        finally:
            reset_page_id(page_token)

    return results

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
    load_result = _load_trocr_model_and_processor(should_stop_check)
    if load_result is None:
        return None  # cancelled while waiting for lock
    model, processor, device, dtype = load_result

    try:
        # preprocess the image (split if double pages) - same as Kosmos
        processed_paths = preprocess_single_image(image_path, output_dir, page_num, double_pages, selected_rotation)

        # add page identifiers (handles "1", "1.1", "1.2" format)
        page_info = add_page_identifiers(processed_paths, double_pages)

        # process all pages using shared logic
        return _process_page_info(page_info, model, processor, device, dtype,
                                  language, enhance_contrast, "processing image",
                                  save_line_images, output_dir, should_stop_check)
    except Exception as e:
        if report_cuda_fault(e):
            raise
        logger.error(f"failed to run trocr on single image {image_path}: {e}")
        return [{
            "lines": [f"trocr processing error: {str(e)}"],
            "original_annotated": [],
            "line_map": [],
            "page_id": f"PAGE{page_num}",
            "image_path": image_path,
            "error": str(e)
        }]
    finally:
        del model
        del processor
        if safe_cuda_cleanup(cuda_empty_cache, cuda_is_available):
            logger.debug("cleared cuda cache after trocr job")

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
    load_result = _load_trocr_model_and_processor(should_stop_check)
    if load_result is None:
        return None  # cancelled while waiting for lock
    model, processor, device, dtype = load_result

    try:
        # preprocess all images (split if double pages) - same as Kosmos
        processed_paths = preprocess_image_folder(folder_path, output_dir, double_pages, selected_rotation)

        # add page identifiers (handles "1", "1.1", "1.2" format)
        page_info = add_page_identifiers(processed_paths, double_pages)

        # process all pages using shared logic
        return _process_page_info(page_info, model, processor, device, dtype,
                                  language, enhance_contrast, "processing image",
                                  save_line_images, output_dir, should_stop_check)
    except Exception as e:
        if report_cuda_fault(e):
            raise
        logger.error(f"failed to run trocr on image folder {folder_path}: {e}")
        return []
    finally:
        del model
        del processor
        if safe_cuda_cleanup(cuda_empty_cache, cuda_is_available):
            logger.debug("cleared cuda cache after trocr job")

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
    load_result = _load_trocr_model_and_processor(should_stop_check)
    if load_result is None:
        return None  # cancelled while waiting for lock
    model, processor, device, dtype = load_result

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
        return _process_page_info(page_info, model, processor, device, dtype,
                                  language, enhance_contrast, "processing pdf page",
                                  save_line_images, output_dir, should_stop_check)
    except Exception as e:
        if report_cuda_fault(e):
            raise
        logger.error(f"failed to run trocr on PDF {pdf_path}: {e}")
        return []
    finally:
        del model
        del processor
        if safe_cuda_cleanup(cuda_empty_cache, cuda_is_available):
            logger.debug("cleared cuda cache after trocr job")
