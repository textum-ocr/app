import logging
from math import isfinite
from numbers import Real
from contextlib import ExitStack
from os.path import exists
from typing import List, Dict, Any

import numpy as np
import cv2
import torch
from PIL import Image as PIL_Image
from ultralytics import YOLO

from app.models.model_registry import get_model_dir
from app.utils.gpu_resource_manager import (
    select_model_device, report_cuda_fault, ensure_device_usable, is_cuda_error, safe_cuda_cleanup,
)
from app.modules.postprocessing import fix_yolo_line_bboxes, filter_vertical_boxes
from app.modules.preprocessing import enhance_weak_strokes_for_yolo

logger = logging.getLogger("YOLOSegmentation")

def _get_result_label(names, class_id, prefix):
    try:
        class_id = int(class_id)
    except (TypeError, ValueError, OverflowError):
        return f"{prefix}_unknown"
    if isinstance(names, dict):
        label = names.get(class_id)
    elif isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        label = names[class_id]
    else:
        label = None
    return str(label) if label else f"{prefix}_{class_id}"


def _load_yolo_model(model_name: str, *, fallback_callback=None, force_cpu: bool = False):
    """load yolo model for region or line detection using ultralytics"""
    
    model_path = str(get_model_dir("yolo") / model_name)

    if not exists(model_path):
        raise FileNotFoundError(
            f"YOLO model file not found: {model_path}. "
            "Please download the YOLO Layout & Line Segmentation model in the Model Hub."
        )
    
    device, _ = select_model_device("yolo", fallback_callback, force_cpu=force_cpu)
    try:
        ensure_device_usable(device)
        model = YOLO(model_path)
        ensure_device_usable(device)
        model.float()  # Both detectors use full precision, including saved fp16 weights.
        ensure_device_usable(device)
        model.to(device)
    except Exception as e:
        report_cuda_fault(e)
        if device == "cuda":
            safe_cuda_cleanup(torch.cuda.empty_cache)
        raise
    
    logger.info(f"yolo model {model_name} loaded successfully on {device}")
    return model, device


def _detect_regions(image: np.ndarray, model, confidence_threshold: float = 0.5,
                    *, raise_on_error=False) -> List[Dict[str, Any]]:
    """
    detect text regions in image using yolo model
    
    Args:
        image: input image in RGB (converted to BGR only at the predictor boundary)
        model: loaded yolo model
        confidence_threshold: minimum confidence for detections
        
    Returns:
        list of region dictionaries with bbox, confidence, and label
    """
    try:
        # run inference using ultralytics
        ensure_device_usable(model.device)
        # Our images/crops remain RGB; Ultralytics ndarray inputs are BGR.
        results = model(np.ascontiguousarray(image[..., ::-1]), conf=confidence_threshold,
                        verbose=False, device=str(model.device), half=False)
        
        regions = []
        for result in results:
            if result.boxes is not None:
                ensure_device_usable(model.device)
                names = getattr(result, "names", None) or getattr(model, "names", None) or {}
                boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy()
                has_masks = getattr(result, "masks", None) is not None
                
                for idx, (box, conf, class_id) in enumerate(zip(boxes, confidences, class_ids)):
                    x1, y1, x2, y2 = box
                    # segmentation outputs (absolute coordinates for regions)
                    polygon_rel = result.masks.xy[idx] if has_masks else None
                    polygon_abs = polygon_rel if polygon_rel is not None else None
                    mask_tensor = (
                        result.masks.data[idx].cpu().numpy().astype("uint8")
                        if has_masks else None
                    )
                    
                    regions.append({
                        "bbox": (int(x1), int(y1), int(x2), int(y2)),  # (x1, y1, x2, y2) format
                        "confidence": float(conf),
                        "label": _get_result_label(names, class_id, "region"),
                        "x1": int(x1),
                        "y1": int(y1), 
                        "x2": int(x2),
                        "y2": int(y2),
                        # segmentation
                        "polygon": polygon_abs.tolist() if polygon_abs is not None else None,
                        "mask": mask_tensor
                    })
        
        logger.info(f"detected {len(regions)} regions")
        return regions
    
    except Exception as e:
        report_cuda_fault(e)
        if is_cuda_error(e) or raise_on_error:
            raise
        logger.error(f"failed to detect regions: {e}")
        return []

def detect_text_regions_from_path_yolo(image_path, region_confidence=0.5,
                                      apply_stroke_enhancement=True, min_region_area_ratio=0.0025,
                                      min_region_short_side_px=24, *, force_cpu=True):
    """Printed screening only: no HTR full-image fallback; failures allow OCR."""
    details = {"should_skip": False, "reason_code": "screening_failed",
               "message": "Automatic text screening failed", "region_count": 0,
               "valid_region_count": 0, "small_region_count": 0, "avg_confidence": None,
               "max_region_area_ratio": 0.0, "total_region_area_ratio": 0.0, "regions": []}
    model = None
    device = None
    try:
        if (not isinstance(region_confidence, Real) or not isfinite(region_confidence)
            or not 0 <= region_confidence <= 1
            or not isinstance(min_region_area_ratio, Real) or not isfinite(min_region_area_ratio)
            or not 0 <= min_region_area_ratio <= 1
            or type(min_region_short_side_px) is not int or min_region_short_side_px < 1):
            raise ValueError("Invalid printed-screening thresholds")
        with PIL_Image.open(image_path) as source, ExitStack() as images:
            image = source.convert("RGB")
            images.callback(image.close)
            pixels = np.array(image)
            height, width = pixels.shape[:2]
            if not pixels.size:
                return {**details, "should_skip": True, "reason_code": "empty_image",
                        "message": "The page image is empty and could not be screened for text."}
            detection_pixels = enhance_weak_strokes_for_yolo(pixels) if apply_stroke_enhancement else pixels
            # Intentional CPU screening is not a GPU fallback/retry notice.
            model, device = _load_yolo_model("yolov9-regions.pt", force_cpu=force_cpu,
                                            fallback_callback=(lambda *args: None) if force_cpu else None)
            regions = _detect_regions(detection_pixels, model, region_confidence, raise_on_error=True)
            for region in regions:
                box = [region[key] for key in ("x1", "y1", "x2", "y2")]
                confidence = float(region.get("confidence", 0.0))
                if (any(not isinstance(value, Real) or not isfinite(value) for value in box)
                    or not isfinite(confidence) or not 0 <= confidence <= 1
                    or any(value < 0 for value in box)
                    or max(box[0], box[2]) > width or max(box[1], box[3]) > height):
                    raise ValueError("Invalid text-region detector geometry/confidence")
                x1, y1, x2, y2 = map(int, box)
                region_width, region_height = max(0, x2 - x1), max(0, y2 - y1)
                area = float(region_width * region_height / (width * height))
                valid = area >= min_region_area_ratio and min(region_width, region_height) >= min_region_short_side_px
                details["regions"].append({"bbox": list(map(float, box)), "confidence": confidence,
                    "label": str(region.get("label") or "region"), "area_ratio": area, "valid": bool(valid)})
            details["region_count"] = len(regions)
            details["valid_region_count"] = sum(region["valid"] for region in details["regions"])
            details["small_region_count"] = len(regions) - details["valid_region_count"]
            details["avg_confidence"] = sum(region["confidence"] for region in details["regions"]) / len(regions) if regions else None
            details["max_region_area_ratio"] = max((region["area_ratio"] for region in details["regions"]), default=0.0)
            details["total_region_area_ratio"] = sum(region["area_ratio"] for region in details["regions"])
            details["should_skip"] = details["valid_region_count"] == 0
            if not regions:
                details.update(reason_code="no_regions_detected", message="No text blocks were detected.")
            elif details["should_skip"]:
                details.update(reason_code="regions_below_min_area", message="Only very small text block candidates were detected.")
            else:
                details.update(reason_code="text_regions_detected", message=f"Detected {details['valid_region_count']} valid text block(s).")
            return details
    except Exception as error:
        report_cuda_fault(error)
        logger.warning("Printed text screening failed; allowing OCR for %s: %s", image_path, error)
        # Drop incomplete observations: a partially failed detector is not
        # evidence that a page is blank, nor safe skip metadata.
        return {**details, "should_skip": False, "reason_code": "screening_failed",
                "message": f"Automatic text screening failed: {error}", "regions": [],
                "region_count": 0, "valid_region_count": 0, "small_region_count": 0,
                "avg_confidence": None, "max_region_area_ratio": 0.0, "total_region_area_ratio": 0.0}
    finally:
        model = None
        if device == "cuda":
            safe_cuda_cleanup(torch.cuda.empty_cache)


def _detect_lines_in_region(image: np.ndarray, region: Dict[str, Any], model, confidence_threshold) -> List[Dict[str, Any]]:
    """
    detect text lines within a specific region using yolo model
    
    Args:
        image: full input image
        region: region dictionary with bbox coordinates
        model: loaded yolo model for line detection
        confidence_threshold: minimum confidence for detections
        
    Returns:
        list of line dictionaries with bbox, confidence, and label
    """
    try:
        # extract region from image
        x1, y1, x2, y2 = region["x1"], region["y1"], region["x2"], region["y2"]
        region_image = image[y1:y2, x1:x2]
        
        if region_image.size == 0:
            logger.warning("empty region image")
            return []
        
        # region image is already RGB from PIL loading
        # run inference using ultralytics
        ensure_device_usable(model.device)
        results = model(np.ascontiguousarray(region_image[..., ::-1]), conf=confidence_threshold,
                        verbose=False, device=str(model.device), half=False)
        
        lines = []
        for result in results:
            if result.boxes is not None:
                ensure_device_usable(model.device)
                names = getattr(result, "names", None) or getattr(model, "names", None) or {}
                boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy()
                has_masks = getattr(result, "masks", None) is not None
                
                for idx, (box, conf, class_id) in enumerate(zip(boxes, confidences, class_ids)):
                    # convert box coordinates relative to region
                    x1_rel, y1_rel, x2_rel, y2_rel = box
                    
                    # convert to absolute coordinates
                    x1_abs = int(x1 + x1_rel)
                    y1_abs = int(y1 + y1_rel)
                    x2_abs = int(x1 + x2_rel)
                    y2_abs = int(y1 + y2_rel)
                    
                    # ensure valid coordinates
                    if x2_abs <= x1_abs or y2_abs <= y1_abs:
                        logger.warning(f"skipping invalid bbox: ({x1_abs},{y1_abs},{x2_abs},{y2_abs})")
                        continue
                    # segmentation outputs (polygon must be offset by region origin)
                    polygon_rel = result.masks.xy[idx] if has_masks else None
                    if polygon_rel is not None and len(polygon_rel) < 4:
                        # Ensure polygons have at least four points; fallback to bbox otherwise.
                        polygon_rel = None
                    polygon_abs = (
                        polygon_rel + np.array([x1, y1]) if polygon_rel is not None else None
                    )
                    mask_tensor = (
                        result.masks.data[idx].cpu().numpy().astype("uint8")
                        if has_masks else None
                    )
                    
                    lines.append({
                        "bbox": (x1_abs, y1_abs, x2_abs, y2_abs),
                        "confidence": float(conf),
                        "label": _get_result_label(names, class_id, "line"),
                        "x1": x1_abs,
                        "y1": y1_abs,
                        "x2": x2_abs,
                        "y2": y2_abs,
                        "region_id": region.get("region_id", 0),
                        "line_number": len(lines) + 1,
                        "y_start": y1_abs,
                        "y_end": y2_abs,
                        # segmentation
                        "polygon": polygon_abs.tolist() if polygon_abs is not None else None,
                        "mask": mask_tensor
                    })
        
        # filter out vertical/tall-thin boxes (false positives from low confidence)
        lines = filter_vertical_boxes(lines, height_to_width_ratio=3.0)
        
        # fix line bboxes before sorting (remove subsets, merge horizontally-aligned)
        lines = fix_yolo_line_bboxes(lines)
        
        # sort lines by y-coordinate (top to bottom)
        lines.sort(key=lambda x: x['y_start'])
        
        # update line numbers after sorting
        for i, line in enumerate(lines):
            line['line_number'] = i + 1
        
        logger.info(f"detected {len(lines)} lines in region")
        return lines
    
    except Exception as e:
        report_cuda_fault(e)
        if is_cuda_error(e):
            raise
        logger.error(f"failed to detect lines in region: {e}")
        return []

def _segment_text_with_yolo(image: np.ndarray, region_model, line_model, region_confidence, line_confidence, original_image: np.ndarray = None, include_enhanced_crops: bool = False) -> List[Dict[str, Any]]:
    """
    segment text using loaded yolo models for region and line detection
    
    Args:
        image: RGB numpy array enhanced for YOLO detection; crops remain RGB
        region_model: loaded region detection model
        line_model: loaded line detection model
        region_confidence: confidence threshold for region detection
        line_confidence: confidence threshold for line detection
        original_image: optional original image to extract line crops from (if None, uses image)
        
    Returns:
        list of line dictionaries with image crops and metadata
    """
    try:
        # use original image for line crop extraction if provided, otherwise use enhanced
        crop_source = original_image if original_image is not None else image
        
        # detect regions
        regions = _detect_regions(image, region_model, region_confidence)
        
        if not regions:
            logger.warning("no regions detected, treating entire image as single region")
            h, w = image.shape[:2]
            regions = [{
                "bbox": (0, 0, w, h),
                "confidence": 1.0,
                "label": "full_image",
                "x1": 0, "y1": 0, "x2": w, "y2": h,
                "region_id": 0
            }]
        
        # sort regions left-to-right for proper reading order
        regions.sort(key=lambda r: r["x1"])
        logger.info(f"sorted {len(regions)} regions by x-coordinate (left to right)")
        
        # detect lines in each region
        all_lines = []
        for i, region in enumerate(regions):
            region["region_id"] = i
            lines = _detect_lines_in_region(image, region, line_model, line_confidence)
            all_lines.extend(lines)
        
        # sort lines by y-coordinate (top to bottom)
        all_lines.sort(key=lambda x: x["y1"])
        
        # create line images and final results
        result_lines = []
        img_height, img_width = crop_source.shape[:2]
        padding = 5
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (padding * 2 + 1, padding * 2 + 1)
        ) if padding > 0 else None

        for i, line in enumerate(all_lines):
            # extract line image
            x1, y1, x2, y2 = line["x1"], line["y1"], line["x2"], line["y2"]
            
            # expand crop with small padding to capture full strokes
            x1_pad = max(0, x1 - padding)
            y1_pad = max(0, y1 - padding)
            x2_pad = min(img_width, x2 + padding)
            y2_pad = min(img_height, y2 + padding)
            if x2_pad <= x1_pad or y2_pad <= y1_pad:
                logger.warning("skipping degenerate crop after padding")
                continue
            
            # extract line image from original (non-stroke-enhanced) image
            line_image_padded = crop_source[y1_pad:y2_pad, x1_pad:x2_pad]
            
            # apply polygon mask if present (mimic HTRflow)
            polygon = np.array(line.get("polygon"), dtype=np.int32) if line.get("polygon") else None
            if polygon is not None and polygon.size > 0:
                local_polygon = polygon - np.array([x1_pad, y1_pad])
                mask = np.zeros((y2_pad - y1_pad, x2_pad - x1_pad), dtype=np.uint8)
                cv2.fillPoly(mask, [local_polygon], color=255)
                if kernel is not None:
                    mask = cv2.dilate(mask, kernel, borderType=cv2.BORDER_CONSTANT)
                masked_line = line_image_padded.copy()
                masked_line[mask == 0] = 255
            else:
                mask = None
                masked_line = line_image_padded
            
            # optionally also extract line crop from enhanced image
            if include_enhanced_crops:
                enhanced_crop_source = image  # 'image' is the enhanced image passed in
                enhanced_line_image_padded = enhanced_crop_source[y1_pad:y2_pad, x1_pad:x2_pad]
            
            result_lines.append({
                "line_image": masked_line,  # numpy array
                "bbox": (x1_pad, y1_pad, x2_pad, y2_pad),
                "line_number": i,
                "confidence": line["confidence"],
                "label": line["label"],
                "region_id": line["region_id"],
                "y_start": y1_pad,
                "y_end": y2_pad,
                "mask": mask,
                "polygon": line.get("polygon"),
                **({"enhanced_line_image": enhanced_line_image_padded} if include_enhanced_crops else {})
            })
        
        logger.info(f"yolo segmentation completed: {len(regions)} regions, {len(result_lines)} lines")
        return result_lines
    
    except Exception as e:
        report_cuda_fault(e)
        if is_cuda_error(e):
            raise
        logger.error(f"yolo segmentation failed: {e}")
        return []

def segment_lines_from_path_yolo(
    image_path: str, region_confidence: float = 0.5, line_confidence: float = 0.2,
    apply_stroke_enhancement: bool = True, include_enhanced_crops: bool = False,
    *, force_cpu: bool = False, fallback_callback=None,
) -> List[Dict[str, Any]]:
    """
    segment text lines from an image file using yolo models
    
    Args:
        image_path: path to image file
        region_confidence: confidence threshold for region detection
        line_confidence: confidence threshold for line detection
        force_cpu: explicitly reload both detectors on CPU for a caller-owned retry
        fallback_callback: per-load (model, reason) callback; otherwise use worker scope
        
    Returns:
        list of line dictionaries with numpy array images and metadata
    """
    pil_image = region_model = line_model = None
    used_cuda = False
    try:
        with PIL_Image.open(image_path) as source_image:
            if source_image.mode != "RGB":
                logger.warning(f"image loaded as {source_image.mode}, converting to RGB")
            pil_image = source_image.convert("RGB")
        
        # verify it's truly RGB before converting to numpy
        if pil_image.mode != "RGB":
            raise ValueError(f"failed to convert image to RGB, still in mode {pil_image.mode}")
        
        original_image = np.array(pil_image)  # convert to numpy array for OpenCV operations
        
        # optionally enhance weak strokes for better yolo detection (in-memory only, not saved)
        if apply_stroke_enhancement:
            logger.info("enhancing weak strokes for yolo detection")
            enhanced_for_yolo = enhance_weak_strokes_for_yolo(original_image)
        else:
            logger.info("skipping stroke enhancement before yolo detection")
            enhanced_for_yolo = original_image
        
        # load region detection model
        region_model, region_device = _load_yolo_model(
            "yolov9-regions.pt", force_cpu=force_cpu, fallback_callback=fallback_callback)
        used_cuda = region_device == "cuda"
        
        # load line detection model
        line_model, line_device = _load_yolo_model(
            "yolov9-lines.pt", force_cpu=force_cpu, fallback_callback=fallback_callback)
        used_cuda = used_cuda or line_device == "cuda"
        
        # perform segmentation: use enhanced for detection, original for crop extraction
        lines = _segment_text_with_yolo(
            enhanced_for_yolo, 
            region_model, 
            line_model, 
            region_confidence, 
            line_confidence,
            original_image=original_image,
            include_enhanced_crops=include_enhanced_crops
        )
        
        return lines
    
    except Exception as e:
        report_cuda_fault(e)
        if is_cuda_error(e):
            raise RuntimeError(f"CUDA segmentation failure: {e}") from e
        logger.error(f"failed to segment lines from {image_path}: {e}")
        return []
    finally:
        if pil_image is not None:
            try:
                pil_image.close()
            except Exception:
                logger.warning("Could not close segmentation image", exc_info=True)
        # Drop references; never transfer poisoned GPU models back to CPU.
        region_model = line_model = None
        if used_cuda:
            safe_cuda_cleanup(torch.cuda.empty_cache)
