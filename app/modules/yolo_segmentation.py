import ast
from contextlib import ExitStack
from dataclasses import dataclass
import logging
from math import isfinite
from numbers import Real
from os.path import exists
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image as PIL_Image

from app.models.model_registry import get_model_dir
from app.modules.postprocessing import filter_vertical_boxes, fix_yolo_line_bboxes
from app.modules.preprocessing import enhance_weak_strokes_for_yolo

logger = logging.getLogger("YOLOSegmentation")

REGION_MODEL_FILENAME = "yolov9-regions.onnx"
LINE_MODEL_FILENAME = "yolov9-lines.onnx"
_DEFAULT_IMGSZ = (640, 640)
_DEFAULT_STRIDE = 32
_DEFAULT_IOU_THRESHOLD = 0.7
_DEFAULT_MAX_DET = 300
_NMS_CLASS_OFFSET = 7680.0

try:
    ort.disable_telemetry_events()
except Exception:
    pass
try:
    ort.set_default_logger_severity(3)
except Exception:
    pass


@dataclass
class OnnxDetectionResult:
    """Normalized detector output for one image."""

    boxes: np.ndarray
    confidences: np.ndarray
    class_ids: np.ndarray
    names: Any
    polygons: Optional[List[np.ndarray]] = None
    masks: Optional[List[np.ndarray]] = None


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


def _parse_onnx_metadata(metadata_map: Dict[str, str]) -> Tuple[Any, int, Tuple[int, int]]:
    """Parse optional class names, stride, and imgsz from ONNX custom metadata."""
    names: Any = {}
    raw_names = metadata_map.get("names")
    if raw_names:
        try:
            parsed = ast.literal_eval(raw_names)
            if isinstance(parsed, (dict, list, tuple)):
                names = parsed
        except (ValueError, SyntaxError):
            logger.warning("Could not parse ONNX class names metadata: %r", raw_names)

    stride = _DEFAULT_STRIDE
    raw_stride = metadata_map.get("stride")
    if raw_stride:
        try:
            parsed_stride = int(raw_stride)
            if parsed_stride > 0:
                stride = parsed_stride
        except ValueError:
            pass

    imgsz = _DEFAULT_IMGSZ
    raw_imgsz = metadata_map.get("imgsz")
    if raw_imgsz:
        try:
            parsed_imgsz = ast.literal_eval(raw_imgsz)
            if isinstance(parsed_imgsz, int) and parsed_imgsz > 0:
                imgsz = (parsed_imgsz, parsed_imgsz)
            elif (
                isinstance(parsed_imgsz, (list, tuple))
                and len(parsed_imgsz) == 2
                and all(isinstance(v, int) and v > 0 for v in parsed_imgsz)
            ):
                imgsz = (int(parsed_imgsz[0]), int(parsed_imgsz[1]))
        except (ValueError, SyntaxError):
            pass

    return names, stride, imgsz


def _letterbox(
    image: np.ndarray,
    new_shape: Tuple[int, int] = _DEFAULT_IMGSZ,
    stride: int = _DEFAULT_STRIDE,
    auto: bool = True,
    padding_value: int = 114,
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize preserving aspect ratio and pad to match YOLO letterbox geometry."""
    orig_h, orig_w = image.shape[:2]
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError("Cannot letterbox an empty image")

    ratio = min(new_shape[0] / orig_h, new_shape[1] / orig_w)
    new_unpad = (max(1, int(round(orig_w * ratio))), max(1, int(round(orig_h * ratio))))
    dw = float(new_shape[1] - new_unpad[0])
    dh = float(new_shape[0] - new_unpad[1])
    if auto:
        dw = float(np.mod(dw, stride))
        dh = float(np.mod(dh, stride))
    dw /= 2.0
    dh /= 2.0

    if (orig_w, orig_h) != new_unpad:
        resized = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
        if resized.ndim == 2:
            resized = resized[..., None]
    else:
        resized = image

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(padding_value, padding_value, padding_value),
    )
    return padded, ratio, (left, top)


def _nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = _DEFAULT_IOU_THRESHOLD,
    max_det: int = _DEFAULT_MAX_DET,
) -> np.ndarray:
    """Greedy IoU non-maximum suppression returning kept indices."""
    if len(boxes) == 0 or max_det <= 0:
        return np.empty((0,), dtype=np.int64)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []

    while order.size > 0 and len(keep) < max_det:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_threshold]

    return np.array(keep, dtype=np.int64)


def _scale_boxes(
    input_shape: Tuple[int, int],
    boxes: np.ndarray,
    orig_shape: Tuple[int, int],
) -> np.ndarray:
    """Map letterboxed xyxy boxes back into original image pixel coordinates."""
    if boxes.size == 0:
        return boxes.reshape(0, 4).astype(np.float32)
    gain = min(input_shape[0] / orig_shape[0], input_shape[1] / orig_shape[1])
    pad_x = round((input_shape[1] - orig_shape[1] * gain) / 2.0 - 0.1)
    pad_y = round((input_shape[0] - orig_shape[0] * gain) / 2.0 - 0.1)
    scaled = boxes.astype(np.float32, copy=True)
    scaled[:, [0, 2]] -= pad_x
    scaled[:, [1, 3]] -= pad_y
    scaled[:, :4] /= gain
    scaled[:, [0, 2]] = np.clip(scaled[:, [0, 2]], 0.0, float(orig_shape[1]))
    scaled[:, [1, 3]] = np.clip(scaled[:, [1, 3]], 0.0, float(orig_shape[0]))
    return scaled


def _scale_coords(
    input_shape: Tuple[int, int],
    coords: np.ndarray,
    orig_shape: Tuple[int, int],
) -> np.ndarray:
    """Map letterboxed (x, y) polygon points back into original image pixel coordinates."""
    if coords.size == 0:
        return coords.reshape(0, 2).astype(np.float32)
    gain = min(input_shape[0] / orig_shape[0], input_shape[1] / orig_shape[1])
    pad_x = round((input_shape[1] - orig_shape[1] * gain) / 2.0 - 0.1)
    pad_y = round((input_shape[0] - orig_shape[0] * gain) / 2.0 - 0.1)
    scaled = coords.astype(np.float32, copy=True)
    scaled[:, 0] = np.clip((scaled[:, 0] - pad_x) / gain, 0.0, float(orig_shape[1]))
    scaled[:, 1] = np.clip((scaled[:, 1] - pad_y) / gain, 0.0, float(orig_shape[0]))
    return scaled


def _merge_multi_segment(segments: List[np.ndarray]) -> np.ndarray:
    """Connect disjoint external contours along closest vertex pairs into one polygon."""
    if len(segments) == 1:
        return segments[0]
    merged = segments[0]
    remaining = list(segments[1:])
    while remaining:
        best_dist = float("inf")
        best_r = 0
        best_i = 0
        best_j = 0
        for r_idx, seg in enumerate(remaining):
            diff = merged[:, None, :] - seg[None, :, :]
            dists = np.sum(diff * diff, axis=-1)
            flat_idx = int(np.argmin(dists))
            dist_val = float(dists.flat[flat_idx])
            if dist_val < best_dist:
                best_dist = dist_val
                best_r = r_idx
                best_i, best_j = divmod(flat_idx, seg.shape[0])
        nxt = remaining.pop(best_r)
        cur_rolled = np.roll(merged, -best_i - 1, axis=0)
        nxt_rolled = np.roll(nxt, -best_j, axis=0)
        merged = np.concatenate([cur_rolled, nxt_rolled, nxt_rolled[:1], cur_rolled[-1:]], axis=0)
    return merged


def _decode_onnx_outputs(
    outputs: List[np.ndarray],
    orig_shape: Tuple[int, int],
    input_shape: Tuple[int, int],
    names: Any,
    conf_threshold: float,
    iou_threshold: float = _DEFAULT_IOU_THRESHOLD,
    max_det: int = _DEFAULT_MAX_DET,
) -> OnnxDetectionResult:
    """Decode raw YOLOv9 ONNX tensors into boxes, scores, class IDs, polygons, and masks."""
    if not outputs:
        return OnnxDetectionResult(
            boxes=np.zeros((0, 4), dtype=np.float32),
            confidences=np.zeros((0,), dtype=np.float32),
            class_ids=np.zeros((0,), dtype=np.int64),
            names=names,
        )

    pred_raw = np.asarray(outputs[0])
    if pred_raw.ndim != 3 or pred_raw.shape[0] < 1:
        raise ValueError(f"Unexpected YOLO ONNX output0 shape: {pred_raw.shape}")
    pred = pred_raw[0].T  # (anchors, 4 + nc + nm)

    protos = None
    nm = 0
    if len(outputs) > 1 and outputs[1] is not None:
        proto_raw = np.asarray(outputs[1])
        if proto_raw.ndim == 4 and proto_raw.shape[0] >= 1:
            protos = proto_raw[0]  # (nm, mh, mw)
            nm = int(protos.shape[0])

    nc = int(pred.shape[1]) - 4 - nm
    if nc <= 0:
        raise ValueError(f"Invalid YOLO ONNX channel count: total={pred.shape[1]}, nm={nm}")

    cls_scores = pred[:, 4 : 4 + nc]
    if nc == 1:
        conf = cls_scores[:, 0]
        cls_id = np.zeros(len(pred), dtype=np.int64)
    else:
        cls_id = np.argmax(cls_scores, axis=1).astype(np.int64)
        conf = cls_scores[np.arange(len(pred)), cls_id]

    keep_conf = conf >= conf_threshold
    if not np.any(keep_conf):
        return OnnxDetectionResult(
            boxes=np.zeros((0, 4), dtype=np.float32),
            confidences=np.zeros((0,), dtype=np.float32),
            class_ids=np.zeros((0,), dtype=np.int64),
            names=names,
        )

    pred = pred[keep_conf]
    conf = conf[keep_conf].astype(np.float32)
    cls_id = cls_id[keep_conf]

    xywh = pred[:, :4].astype(np.float32)
    xyxy_in = np.empty_like(xywh)
    xyxy_in[:, 0] = xywh[:, 0] - xywh[:, 2] / 2.0
    xyxy_in[:, 1] = xywh[:, 1] - xywh[:, 3] / 2.0
    xyxy_in[:, 2] = xywh[:, 0] + xywh[:, 2] / 2.0
    xyxy_in[:, 3] = xywh[:, 1] + xywh[:, 3] / 2.0

    offsets = cls_id.astype(np.float32)[:, None] * _NMS_CLASS_OFFSET
    keep = _nms_boxes(xyxy_in + offsets, conf, iou_threshold=iou_threshold, max_det=max_det)
    xyxy_in = xyxy_in[keep]
    conf = conf[keep]
    cls_id = cls_id[keep]
    boxes_orig = _scale_boxes(input_shape, xyxy_in, orig_shape)

    polygons: Optional[List[np.ndarray]] = None
    masks: Optional[List[np.ndarray]] = None
    if protos is not None and len(keep) > 0:
        mask_coeffs = pred[keep, 4 + nc :].astype(np.float32)
        c, mh, mw = protos.shape
        ih, iw = input_shape
        raw_masks = (mask_coeffs @ protos.astype(np.float32).reshape(c, -1)).reshape(-1, mh, mw)
        w_ratio = mw / float(iw)
        h_ratio = mh / float(ih)
        ys = np.arange(mh, dtype=np.float32)[:, None]
        xs = np.arange(mw, dtype=np.float32)[None, :]

        polygons = []
        masks = []
        for idx in range(len(keep)):
            x1m = xyxy_in[idx, 0] * w_ratio
            y1m = xyxy_in[idx, 1] * h_ratio
            x2m = xyxy_in[idx, 2] * w_ratio
            y2m = xyxy_in[idx, 3] * h_ratio
            crop = (xs >= x1m) & (xs < x2m) & (ys >= y1m) & (ys < y2m)
            cropped = np.where(crop, raw_masks[idx], 0.0).astype(np.float32)
            upsampled = cv2.resize(cropped, (iw, ih), interpolation=cv2.INTER_LINEAR)
            binary_mask = (upsampled > 0.0).astype(np.uint8)
            masks.append(binary_mask)

            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                segments = [cnt.reshape(-1, 2).astype(np.float32) for cnt in contours]
                poly = _merge_multi_segment(segments)
                poly = _scale_coords(input_shape, poly, orig_shape)
            else:
                poly = np.zeros((0, 2), dtype=np.float32)
            polygons.append(poly)

    return OnnxDetectionResult(
        boxes=boxes_orig,
        confidences=conf,
        class_ids=cls_id,
        names=names,
        polygons=polygons,
        masks=masks,
    )


class YoloOnnxDetector:
    """CPU ONNX Runtime wrapper for exported YOLOv9 segmentation models."""

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self.device = "cpu"

        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3
        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        input_shape = input_meta.shape

        metadata_map = self.session.get_modelmeta().custom_metadata_map or {}
        self.names, self.stride, self.imgsz = _parse_onnx_metadata(metadata_map)

        # Use rectangular letterbox when ONNX height/width are dynamic (matches PyTorch parity)
        if len(input_shape) >= 4 and isinstance(input_shape[2], int) and isinstance(input_shape[3], int):
            self.dynamic_hw = False
            self.imgsz = (int(input_shape[2]), int(input_shape[3]))
        else:
            self.dynamic_hw = True

    def __call__(
        self,
        image_rgb: np.ndarray,
        conf: float = 0.25,
        iou: float = _DEFAULT_IOU_THRESHOLD,
        max_det: int = _DEFAULT_MAX_DET,
    ) -> OnnxDetectionResult:
        orig_h, orig_w = image_rgb.shape[:2]
        padded, _ratio, _pad = _letterbox(
            image_rgb,
            new_shape=self.imgsz,
            stride=self.stride,
            auto=self.dynamic_hw,
        )
        ih, iw = padded.shape[:2]
        blob = np.ascontiguousarray(padded.transpose(2, 0, 1), dtype=np.float32) / 255.0
        blob = blob[None, ...]

        outputs = self.session.run(None, {self.input_name: blob})
        return _decode_onnx_outputs(
            outputs=outputs,
            orig_shape=(orig_h, orig_w),
            input_shape=(ih, iw),
            names=self.names,
            conf_threshold=conf,
            iou_threshold=iou,
            max_det=max_det,
        )


def _load_yolo_model(model_name: str, *, fallback_callback=None, force_cpu: bool = False):
    """Load an ONNX YOLO model for region or line segmentation on CPU."""
    del fallback_callback, force_cpu  # Kept for caller API compatibility

    model_path = str(get_model_dir("yolo") / model_name)
    if not exists(model_path):
        raise FileNotFoundError(
            f"YOLO model file not found: {model_path}. "
            "Please download the YOLO Layout & Line Segmentation model in the Model Hub."
        )

    model = YoloOnnxDetector(model_path)
    logger.info(f"yolo ONNX model {model_name} loaded successfully on cpu")
    return model, "cpu"


def _detect_regions(
    image: np.ndarray,
    model,
    confidence_threshold: float = 0.5,
    *,
    raise_on_error: bool = False,
) -> List[Dict[str, Any]]:
    """Detect text regions in an RGB image using a loaded YOLO ONNX detector."""
    try:
        result = model(np.ascontiguousarray(image), conf=confidence_threshold)
        names = getattr(result, "names", None) or getattr(model, "names", None) or {}
        boxes = result.boxes
        confidences = result.confidences
        class_ids = result.class_ids
        polygons = result.polygons
        masks = result.masks

        regions: List[Dict[str, Any]] = []
        for idx, (box, conf, class_id) in enumerate(zip(boxes, confidences, class_ids)):
            x1, y1, x2, y2 = box
            polygon = polygons[idx] if polygons is not None else None
            mask_tensor = masks[idx] if masks is not None else None
            regions.append({
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                "confidence": float(conf),
                "label": _get_result_label(names, class_id, "region"),
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
                "polygon": polygon.tolist() if polygon is not None and len(polygon) > 0 else None,
                "mask": mask_tensor,
            })

        logger.info(f"detected {len(regions)} regions")
        return regions

    except Exception as e:
        if raise_on_error:
            raise
        logger.error(f"failed to detect regions: {e}")
        return []


def detect_text_regions_from_path_yolo(
    image_path,
    region_confidence=0.5,
    apply_stroke_enhancement=True,
    min_region_area_ratio=0.0025,
    min_region_short_side_px=24,
    *,
    force_cpu=True,
):
    """Printed screening only: no HTR full-image fallback and failures allow OCR."""
    details = {
        "should_skip": False,
        "reason_code": "screening_failed",
        "message": "Automatic text screening failed",
        "region_count": 0,
        "valid_region_count": 0,
        "small_region_count": 0,
        "avg_confidence": None,
        "max_region_area_ratio": 0.0,
        "total_region_area_ratio": 0.0,
        "regions": [],
    }
    model = None
    try:
        if (
            not isinstance(region_confidence, Real)
            or not isfinite(region_confidence)
            or not 0 <= region_confidence <= 1
            or not isinstance(min_region_area_ratio, Real)
            or not isfinite(min_region_area_ratio)
            or not 0 <= min_region_area_ratio <= 1
            or type(min_region_short_side_px) is not int
            or min_region_short_side_px < 1
        ):
            raise ValueError("Invalid printed-screening thresholds")
        with PIL_Image.open(image_path) as source, ExitStack() as images:
            image = source.convert("RGB")
            images.callback(image.close)
            pixels = np.array(image)
            height, width = pixels.shape[:2]
            if not pixels.size:
                return {
                    **details,
                    "should_skip": True,
                    "reason_code": "empty_image",
                    "message": "The page image is empty and could not be screened for text.",
                }
            detection_pixels = enhance_weak_strokes_for_yolo(pixels) if apply_stroke_enhancement else pixels
            model, _device = _load_yolo_model(REGION_MODEL_FILENAME, force_cpu=force_cpu)
            regions = _detect_regions(detection_pixels, model, region_confidence, raise_on_error=True)
            for region in regions:
                box = [region[key] for key in ("x1", "y1", "x2", "y2")]
                confidence = float(region.get("confidence", 0.0))
                if (
                    any(not isinstance(value, Real) or not isfinite(value) for value in box)
                    or not isfinite(confidence)
                    or not 0 <= confidence <= 1
                    or any(value < 0 for value in box)
                    or max(box[0], box[2]) > width
                    or max(box[1], box[3]) > height
                ):
                    raise ValueError("Invalid text-region detector geometry/confidence")
                x1, y1, x2, y2 = map(int, box)
                region_width, region_height = max(0, x2 - x1), max(0, y2 - y1)
                area = float(region_width * region_height / (width * height))
                valid = area >= min_region_area_ratio and min(region_width, region_height) >= min_region_short_side_px
                details["regions"].append({
                    "bbox": list(map(float, box)),
                    "confidence": confidence,
                    "label": str(region.get("label") or "region"),
                    "area_ratio": area,
                    "valid": bool(valid),
                })
            details["region_count"] = len(regions)
            details["valid_region_count"] = sum(region["valid"] for region in details["regions"])
            details["small_region_count"] = len(regions) - details["valid_region_count"]
            details["avg_confidence"] = (
                sum(region["confidence"] for region in details["regions"]) / len(regions) if regions else None
            )
            details["max_region_area_ratio"] = max(
                (region["area_ratio"] for region in details["regions"]), default=0.0
            )
            details["total_region_area_ratio"] = sum(region["area_ratio"] for region in details["regions"])
            details["should_skip"] = details["valid_region_count"] == 0
            if not regions:
                details.update(reason_code="no_regions_detected", message="No text blocks were detected.")
            elif details["should_skip"]:
                details.update(
                    reason_code="regions_below_min_area",
                    message="Only very small text block candidates were detected.",
                )
            else:
                details.update(
                    reason_code="text_regions_detected",
                    message=f"Detected {details['valid_region_count']} valid text block(s).",
                )
            return details
    except Exception as error:
        logger.warning("Printed text screening failed, allowing OCR for %s: %s", image_path, error)
        return {
            **details,
            "should_skip": False,
            "reason_code": "screening_failed",
            "message": f"Automatic text screening failed: {error}",
            "regions": [],
            "region_count": 0,
            "valid_region_count": 0,
            "small_region_count": 0,
            "avg_confidence": None,
            "max_region_area_ratio": 0.0,
            "total_region_area_ratio": 0.0,
        }
    finally:
        model = None


def _detect_lines_in_region(
    image: np.ndarray,
    region: Dict[str, Any],
    model,
    confidence_threshold: float,
) -> List[Dict[str, Any]]:
    """Detect text lines within a specific region using a loaded YOLO ONNX detector."""
    try:
        x1, y1, x2, y2 = region["x1"], region["y1"], region["x2"], region["y2"]
        region_image = image[y1:y2, x1:x2]

        if region_image.size == 0:
            logger.warning("empty region image")
            return []

        result = model(np.ascontiguousarray(region_image), conf=confidence_threshold)
        names = getattr(result, "names", None) or getattr(model, "names", None) or {}
        boxes = result.boxes
        confidences = result.confidences
        class_ids = result.class_ids
        polygons = result.polygons
        masks = result.masks

        lines: List[Dict[str, Any]] = []
        for idx, (box, conf, class_id) in enumerate(zip(boxes, confidences, class_ids)):
            x1_rel, y1_rel, x2_rel, y2_rel = box
            x1_abs = int(x1 + x1_rel)
            y1_abs = int(y1 + y1_rel)
            x2_abs = int(x1 + x2_rel)
            y2_abs = int(y1 + y2_rel)

            if x2_abs <= x1_abs or y2_abs <= y1_abs:
                logger.warning(f"skipping invalid bbox: ({x1_abs},{y1_abs},{x2_abs},{y2_abs})")
                continue

            polygon_rel = polygons[idx] if polygons is not None else None
            if polygon_rel is not None and len(polygon_rel) < 4:
                # Ensure polygons have at least four points, fallback to bbox otherwise
                polygon_rel = None
            polygon_abs = (
                np.asarray(polygon_rel) + np.array([x1, y1]) if polygon_rel is not None else None
            )
            mask_tensor = masks[idx] if masks is not None else None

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
                "polygon": polygon_abs.tolist() if polygon_abs is not None else None,
                "mask": mask_tensor,
            })

        # Filter out vertical/tall-thin boxes (false positives from low confidence)
        lines = filter_vertical_boxes(lines, height_to_width_ratio=3.0)
        # Fix line bboxes before sorting (remove subsets, merge horizontally-aligned)
        lines = fix_yolo_line_bboxes(lines)
        # Sort lines by y-coordinate (top to bottom)
        lines.sort(key=lambda x: x["y_start"])

        for i, line in enumerate(lines):
            line["line_number"] = i + 1

        logger.info(f"detected {len(lines)} lines in region")
        return lines

    except Exception as e:
        logger.error(f"failed to detect lines in region: {e}")
        return []


def _segment_text_with_yolo(
    image: np.ndarray,
    region_model,
    line_model,
    region_confidence: float,
    line_confidence: float,
    original_image: Optional[np.ndarray] = None,
    include_enhanced_crops: bool = False,
) -> List[Dict[str, Any]]:
    """Segment text using loaded region and line YOLO ONNX detectors."""
    try:
        crop_source = original_image if original_image is not None else image

        regions = _detect_regions(image, region_model, region_confidence)
        if not regions:
            logger.warning("no regions detected, treating entire image as single region")
            h, w = image.shape[:2]
            regions = [{
                "bbox": (0, 0, w, h),
                "confidence": 1.0,
                "label": "full_image",
                "x1": 0,
                "y1": 0,
                "x2": w,
                "y2": h,
                "region_id": 0,
            }]

        # Sort regions left-to-right for proper reading order
        regions.sort(key=lambda r: r["x1"])
        logger.info(f"sorted {len(regions)} regions by x-coordinate (left to right)")

        all_lines: List[Dict[str, Any]] = []
        for i, region in enumerate(regions):
            region["region_id"] = i
            lines = _detect_lines_in_region(image, region, line_model, line_confidence)
            all_lines.extend(lines)

        all_lines.sort(key=lambda x: x["y1"])

        result_lines: List[Dict[str, Any]] = []
        img_height, img_width = crop_source.shape[:2]
        padding = 5
        kernel = (
            cv2.getStructuringElement(cv2.MORPH_RECT, (padding * 2 + 1, padding * 2 + 1))
            if padding > 0
            else None
        )

        for i, line in enumerate(all_lines):
            x1, y1, x2, y2 = line["x1"], line["y1"], line["x2"], line["y2"]
            x1_pad = max(0, x1 - padding)
            y1_pad = max(0, y1 - padding)
            x2_pad = min(img_width, x2 + padding)
            y2_pad = min(img_height, y2 + padding)
            if x2_pad <= x1_pad or y2_pad <= y1_pad:
                logger.warning("skipping degenerate crop after padding")
                continue

            line_image_padded = crop_source[y1_pad:y2_pad, x1_pad:x2_pad]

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

            if include_enhanced_crops:
                enhanced_line_image_padded = image[y1_pad:y2_pad, x1_pad:x2_pad]

            result_lines.append({
                "line_image": masked_line,
                "bbox": (x1_pad, y1_pad, x2_pad, y2_pad),
                "line_number": i,
                "confidence": line["confidence"],
                "label": line["label"],
                "region_id": line["region_id"],
                "y_start": y1_pad,
                "y_end": y2_pad,
                "mask": mask,
                "polygon": line.get("polygon"),
                **({"enhanced_line_image": enhanced_line_image_padded} if include_enhanced_crops else {}),
            })

        logger.info(f"yolo segmentation completed: {len(regions)} regions, {len(result_lines)} lines")
        return result_lines

    except Exception as e:
        logger.error(f"yolo segmentation failed: {e}")
        return []


def segment_lines_from_path_yolo(
    image_path: str,
    region_confidence: float = 0.5,
    line_confidence: float = 0.2,
    apply_stroke_enhancement: bool = True,
    include_enhanced_crops: bool = False,
    *,
    force_cpu: bool = False,
    fallback_callback=None,
) -> List[Dict[str, Any]]:
    """Segment text lines from an image file using ONNX YOLO models on CPU."""
    pil_image = region_model = line_model = None
    try:
        with PIL_Image.open(image_path) as source_image:
            if source_image.mode != "RGB":
                logger.warning(f"image loaded as {source_image.mode}, converting to RGB")
            pil_image = source_image.convert("RGB")

        if pil_image.mode != "RGB":
            raise ValueError(f"failed to convert image to RGB, still in mode {pil_image.mode}")

        original_image = np.array(pil_image)

        if apply_stroke_enhancement:
            logger.info("enhancing weak strokes for yolo detection")
            enhanced_for_yolo = enhance_weak_strokes_for_yolo(original_image)
        else:
            logger.info("skipping stroke enhancement before yolo detection")
            enhanced_for_yolo = original_image

        region_model, _region_device = _load_yolo_model(
            REGION_MODEL_FILENAME,
            force_cpu=force_cpu,
            fallback_callback=fallback_callback,
        )
        line_model, _line_device = _load_yolo_model(
            LINE_MODEL_FILENAME,
            force_cpu=force_cpu,
            fallback_callback=fallback_callback,
        )

        return _segment_text_with_yolo(
            enhanced_for_yolo,
            region_model,
            line_model,
            region_confidence,
            line_confidence,
            original_image=original_image,
            include_enhanced_crops=include_enhanced_crops,
        )

    except Exception as e:
        logger.error(f"failed to segment lines from {image_path}: {e}")
        return []
    finally:
        if pil_image is not None:
            try:
                pil_image.close()
            except Exception:
                logger.warning("Could not close segmentation image", exc_info=True)
        region_model = line_model = None
