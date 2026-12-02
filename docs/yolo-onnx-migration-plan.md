# Migration Plan: Replace `ultralytics` with ONNX Runtime (`onnxruntime`)

## Goal

Remove `ultralytics` and its heavy transitive dependency tree (`polars`, `polars-runtime-32`, `matplotlib`, `fonttools`, `contourpy`, `cycler`, `kiwisolver`, `pyparsing`, `ultralytics-thop`, ~440 compiled Nuitka modules) by exporting the two YOLOv9 segmentation models (`yolov9-regions.pt` and `yolov9-lines.pt`) to ONNX and running inference via `onnxruntime`.

### Benefits

- Cuts ~440 compiled C modules from Nuitka builds and removes ~183 matplotlib data files plus the `polars` / `matplotlib` wheel footprint.
- Removes the `opencv-python` metadata lock so `opencv-python-headless` can be used cleanly without `pip check` mismatches or Nuitka's `cv2` Qt-plugin conflict warning.
- Eliminates `YOLO_OFFLINE`, `YOLO_CONFIG_DIR`, and `ultralytics` startup telemetry/settings hacks in `textum.py` and across tests.
- Uses MIT-licensed `onnxruntime` (CPU provider, ~15 MB wheel, first-class built-in Nuitka DLL support in `standard.nuitka-package.config.yml` for Windows, Linux, and macOS).
- Decouples Textum's layout/line segmentation pipeline from Ultralytics's pickled `.pt` format so future segmentation models can be swapped in as plain `.onnx` files.

---

## Execution Provider Decision (CPU vs GPU)

- **Default to `onnxruntime` (CPU execution provider)** for YOLOv9 segmentation:
  - Printed page screening in `detect_text_regions_from_path_yolo` already runs on CPU (`force_cpu=True`).
  - YOLOv9 ONNX inference on CPU typically takes ~50–150 ms per page, which is negligible next to Kosmos-2.5, TrOCR, or Churro3B.
  - Avoids shipping a second CUDA/cuDNN runtime (`onnxruntime-gpu`) alongside PyTorch's CUDA 12.8 DLLs and eliminates CUDA fault-recovery complexity for YOLO.
  - Note: If GPU acceleration is ever desired later, `onnxruntime-gpu` uses the exact same Python API (`providers=["CUDAExecutionProvider", "CPUExecutionProvider"]`).

---

## Phase 1: Inspect & Export Models Locally (One-Time)

Before touching app code, run a one-time export script in an environment that still has `ultralytics` installed.

1. Inspect both checkpoints (`yolov9-regions.pt` and `yolov9-lines.pt`):
   - Record task type (`detect` vs `segment`), trained `imgsz`, class `names` dict, number of outputs, and output tensor shapes.
   - Verify whether either model uses dynamic or static input shapes (for example `1x3x640x640` or `1x3x1024x1024`).
2. Export both models to ONNX (fp32, opset 17, simplified if clean):
   ```python
   from ultralytics import YOLO

   for name in ("yolov9-regions", "yolov9-lines"):
       model = YOLO(f"resources/models/yolo/{name}.pt")
       model.export(format="onnx", opset=17, half=False, simplify=True)
   ```
3. Store class-name metadata cleanly:
   - Embed `names` JSON in ONNX model metadata (Ultralytics already writes `names` and `stride`/`imgsz` into ONNX `metadata_props` during export — verify with `onnxruntime.InferenceSession(...).get_modelmeta().custom_metadata_map`).
4. Run a parity script comparing `ultralytics` vs `onnxruntime` on representative pages from `test-inputs/BA_TEST/` and `test-inputs/TEST_HTR/`:
   - Compare region bounding boxes (IoU >= 0.98, matching counts, matching labels and confidences).
   - Compare line bounding boxes, polygons (`masks.xy`), and binary masks (`masks.data`) for handwritten pages.
   - Verify exact preprocessing alignment: RGB vs BGR channel order, `letterbox` padding color `(114, 114, 114)`, `scaleup` behavior, `float32 / 255.0` normalization, and NCHW layout.

---

## Phase 2: Publish ONNX Weights to Hugging Face

Avoid doubling download size for users by keeping `.onnx` separate from `.pt`:

- **Recommended:** Create a dedicated repo `textum-org/yolo-riksarkivet-onnx` (or place them on a dedicated branch/revision) containing only:
  - `yolov9-regions.onnx`
  - `yolov9-lines.onnx`
- Keeping `textum-org/yolo-riksarkivet` untouched preserves backwards compatibility for existing Textum builds that still expect `yolov9-regions.pt` and `yolov9-lines.pt`.
- Update:
  - `app/models/model_registry.py`: point `yolo` `ModelSpec` to the new repo (or revision), update `required_files=("yolov9-regions.onnx", "yolov9-lines.onnx")` and `approx_size_bytes` / `size_label`.
  - `scripts/fetch_models.py`: update the `yolo` repo entry to match.

---

## Phase 3: Implement Pure NumPy + OpenCV ONNX Inference

Replace Ultralytics calls inside `app/modules/yolo_segmentation.py` (keep all public function signatures and return dict schemas identical so callers and downstream postprocessing do not change).

1. **Session loader (`_load_yolo_model`):**
   - Load `onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])`.
   - Read input name, `(img_h, img_w)` from `session.get_inputs()[0].shape`, and `names` from `session.get_modelmeta().custom_metadata_map` (with safe fallback if absent).
   - Return a lightweight dataclass/wrapper holding the session, input/output metadata, and `names`.
2. **Preprocessing helper (`_letterbox`):**
   - Resize input RGB image preserving aspect ratio to fit `(img_h, img_w)`, pad with `(114, 114, 114)`, convert to `float32 / 255.0`, transpose `HWC -> CHW`, add batch axis `(1, 3, H, W)`.
   - Track `(gain, pad_x, pad_y)` to unscale boxes and masks back to original image coordinates.
3. **Postprocessing helpers:**
   - **Detection + NMS:** parse `(1, 4 + num_classes + num_mask_coeffs, num_anchors)` output tensor, transpose, filter by `conf >= confidence_threshold`, convert `cx, cy, w, h -> x1, y1, x2, y2`, run class-aware NMS (pure NumPy or `cv2.dnn.NMSBoxes`), and unscale boxes back to original `(H, W)` clamped to image bounds.
   - **Instance segmentation masks (when proto output `(1, 32, mh, mw)` is present):**
     - Compute `masks = sigmoid(mask_coeffs @ proto.reshape(32, -1)).reshape(-1, mh, mw)`.
     - Crop each mask to its scaled bbox in proto space, remove letterbox padding, resize to original image dimensions with bilinear interpolation, threshold at `0.5` to `uint8`.
     - Extract polygon coordinates via `cv2.findContours` (largest external contour, keeping the existing `>= 4` points guard) to populate `"polygon"` and `"mask"` with the exact same structure as today.
4. **Keep existing contracts:**
   - Keep `detect_text_regions_from_path_yolo`, `segment_lines_from_path_yolo`, `_detect_regions`, `_detect_lines_in_region`, and `_segment_text_with_yolo` return shapes and error handling intact.
   - Simplify GPU fallback handling for YOLO (or keep `force_cpu` / `fallback_callback` as accepted parameters for API compatibility while running cleanly on CPU without touching CUDA state).

---

## Phase 4: Clean Up Dependencies, Startup, and Packaging

1. **`textum.py`:**
   - Remove `YOLO_OFFLINE` env setup and `from ultralytics import settings as yolo_settings` / `yolo_settings.update({"sync": False})`.
   - Ensure `CUDA_LAUNCH_BLOCKING` and `CUDA_DEVICE_ORDER` are still set before the first `torch` import.
2. **`requirements.txt` and `NOTICES.md`:**
   - Add `onnxruntime==<pinned>` (plus its minimal transitive deps such as `flatbuffers`, `protobuf`, `coloredlogs`/`humanfriendly` if required on target platforms — verify via `uv pip compile` or fresh venv check on Windows and Linux).
   - Remove `ultralytics`, `ultralytics-thop`, `polars`, `polars-runtime-32`, `matplotlib`, `fonttools`, `contourpy`, `cycler`, `kiwisolver`, and `pyparsing` (verify no other direct dependency requires any of them before deleting).
   - Swap `opencv-python` -> `opencv-python-headless` (now 100% metadata-clean without `ultralytics`).
   - Update `NOTICES.md` to remove removed packages and add `onnxruntime` (MIT).
3. **Packaging (`packaging/`):**
   - Remove `--include-package-data=ultralytics` and `--include-distribution-metadata=matplotlib` from `packaging/nuitka-common-args.txt`.
   - Confirm Nuitka's built-in `onnxruntime` rule bundles `onnxruntime.dll` (Windows) and `libonnxruntime.so` (Linux) into `textum.dist`.

---

## Phase 5: Update Tests and Verify

1. **Update Ultralytics-specific tests:**
   - `tests/test_cuda_startup.py`: update `first_import` and `YOLO_OFFLINE` expectations (CUDA env vars are now checked before `torch`, not `ultralytics`).
   - `tests/test_gpu_resource_manager.py` and `tests/test_yolo_cpu_retry.py`: replace `.pt` filenames with `.onnx`, replace `AutoBackend` / `BasePredictor` tests with `onnxruntime` preprocessing/session tests.
   - `tests/test_model_hub.py`: update mocked `required_files` from `.pt` to `.onnx`.
   - `scripts/check_ocr_resources.py` and test files setting `YOLO_CONFIG_DIR` / `YOLO_OFFLINE`: remove obsolete env vars where no longer needed.
2. **Add dedicated ONNX unit tests:**
   - Test `_letterbox` coordinate round-tripping on portrait, landscape, and extreme aspect-ratio images.
   - Test NMS, confidence filtering, box clamping, mask cropping, and polygon extraction with deterministic synthetic tensors.
3. **Manual & CI verification:**
   - Run full `python -m unittest discover -s tests`.
   - Run handwritten OCR (Churro3B and TrOCR) and printed blank-page screening on `test-inputs/BA_TEST/` and `test-inputs/TEST_HTR/` and visually compare line crops and polygons in Review view.
   - Run Windows CI Nuitka build and verify:
     - `onnxruntime` DLLs are bundled in `nuitka-report.xml`.
     - Zero `ultralytics`, `polars`, `matplotlib`, or `fontTools` modules remain in `nuitka-report.xml`.
     - Compiled Windows `.exe` runs handwritten segmentation and printed screening cleanly on a real Windows machine.
