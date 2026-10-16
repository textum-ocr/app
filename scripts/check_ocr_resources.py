"""Manual current-policy/resource probe; optional explicit local-model inference.

No model load on import/help or default preflight. No source substring checks,
old manager singleton, unlimited-PDF assertions or committed image fixtures.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.smoke_kosmos_synth import (
    canonical_result, environment, make_image, output_directory, save_job, smoke_environment,
)

MODELS = ("kosmos-2.5", "trocr", "yolo", "churro3b")


def policy_report(models, require_cuda=False):
    from app.utils import gpu_resource_manager as resources
    decisions = []
    for model in models:
        device, reason = resources.select_model_device(model)
        if device not in {"cpu", "cuda"} or (device == "cpu" and not reason) or (device == "cuda" and reason):
            raise ValueError("Invalid device-policy result")
        decisions.append({"model": model, "device": device, "reason": reason,
                          "required_bytes_heuristic": resources.required_memory_bytes(model)})
    failed = any((record["reason"] or "").startswith("Cannot query") for record in decisions)
    failed |= resources.cuda_fault_reason() is not None
    failed |= require_cuda and any(record["device"] != "cuda" for record in decisions)
    # Preserve source's four dimensions/formula without allocating large tensors
    # or reintroducing a removed application API. Not model peak VRAM estimates.
    inputs = [{"width": size, "height": size, "rgb_fp32_bytes": size * size * 3 * 4}
              for size in (512, 2048, 3500, 4096)]
    return {"mode": "preflight_only_not_inference", "ok": not failed,
            "decisions": decisions, "input_tensor_arithmetic": inputs}


def enhancement_comparison(image_path, directory):
    from PIL import Image
    import numpy as np
    from app.modules.preprocessing import enhance_weak_strokes_for_yolo
    with Image.open(image_path) as source:
        pixels = np.array(source.convert("RGB"))
    enhanced = enhance_weak_strokes_for_yolo(pixels.copy())
    if (not isinstance(enhanced, np.ndarray) or enhanced.shape != pixels.shape
        or enhanced.dtype != np.uint8):
        raise ValueError("Enhancement returned invalid shape/type")
    # Preserve source visual-comparison capability, never overwrite source input.
    for name, data in (("original.png", pixels), ("enhanced.png", enhanced),
                       ("comparison.png", np.concatenate((pixels, enhanced), axis=1))):
        with Image.fromarray(data) as result:
            result.save(directory / name)
    return {"enhancement_comparison": True, "width": pixels.shape[1], "height": pixels.shape[0],
            "improved_detection_verified": False}


def infer(engine, image_path, directory):
    if engine == "yolo":
        import numpy as np
        from app.modules.yolo_segmentation import segment_lines_from_path_yolo
        lines = segment_lines_from_path_yolo(str(image_path))
        if not isinstance(lines, list) or not lines:
            raise ValueError("YOLO produced no line detections; inference check failed")
        for line in lines:
            crop, bbox = line.get("line_image"), line.get("bbox")
            if (not isinstance(crop, np.ndarray) or crop.size == 0 or crop.ndim not in (2, 3)
                or not np.isfinite(crop).all() or not isinstance(bbox, (tuple, list)) or len(bbox) != 4
                or not all(np.isfinite(value) for value in bbox) or bbox[0] >= bbox[2] or bbox[1] >= bbox[3]):
                raise ValueError("YOLO produced invalid crop/box output")
        return {"engine": engine, "detected_lines": len(lines), "quality_verified": False}
    if engine == "kosmos-2.5":
        from app.modules.kosmos import run_kosmos_single_image as run
    elif engine == "trocr":
        from app.modules.trocr import run_trocr_single_image as run
    else:
        from app.modules.churro3b import run_churro3b_single_image as run
    results = run(str(image_path), str(directory / "processed"), language="Unset",
                  double_pages=False, selected_rotation=0)
    job = canonical_result(results, 1, engine_name=engine)
    save_job(directory / "result.json", job)
    return {"engine": engine, "schema_version": 2, "pages": 1,
            "line_counts": [len(page["lines"]) for page in job["pages"]], "quality_verified": False}


def main(argv=None):
    cli = argparse.ArgumentParser(description="Current OCR preflight policy and optional manual input/model diagnostics. CPU fallback is normal; this is not a hardware/quality guarantee.")
    cli.add_argument("--model", choices=MODELS, action="append", help="Preflight model (repeatable); default all four")
    cli.add_argument("--require-cuda", action="store_true", help="Fail if any selected preflight chooses CPU; does not prove GPU inference")
    cli.add_argument("--run-model", action="store_true", help="Explicit local-model inference; close Textum first, substantial RAM/VRAM may be used")
    cli.add_argument("--engine", choices=MODELS, help="Required with --run-model")
    cli.add_argument("--image", type=Path, help="Explicit external image for manual inference/comparison; otherwise generated non-sensitive image")
    cli.add_argument("--enhancement-comparison", action="store_true", help="Save original/enhanced/side-by-side PNGs using current preprocessing; no detection-quality claim")
    cli.add_argument("--output-dir", type=Path, help="NEW artifact directory; default retained OS temporary directory for inference/comparison")
    args = cli.parse_args(argv)
    if bool(args.engine) != args.run_model:
        cli.error("--run-model and --engine must be supplied together")
    artifacts = args.run_model or args.enhancement_comparison
    if (args.image or args.output_dir) and not artifacts:
        cli.error("--image/--output-dir require --run-model or --enhancement-comparison")
    try:
        report = policy_report(list(dict.fromkeys(args.model or MODELS)), args.require_cuda)
        for record in report["decisions"]:
            print(f"{record['model']}: {record['device']}; required_bytes_heuristic={record['required_bytes_heuristic']}; reason={record['reason']!r}")
        for record in report["input_tensor_arithmetic"]:
            print(f"RGB fp32 input {record['width']}x{record['height']}: {record['rgb_fp32_bytes']} bytes (arithmetic, no allocation)")
        print("Preflight/arithmetic only: not a VRAM reservation, model-load test or image-size guarantee.")
        if not report["ok"]:
            print("FAIL: preflight query/fault or required-CUDA check failed", file=sys.stderr)
            return 1
        if artifacts:
            image = args.image.expanduser().resolve(strict=True) if args.image else None
            if image:
                from PIL import Image
                with Image.open(image) as source:
                    source.verify()
            directory = output_directory(args.output_dir, "textum-ocr-resources-")
            print(f"Artifacts: {str(directory)!r}; external-input results/comparisons may contain sensitive content.")
            if image is None:
                image = directory / "synthetic.png"
                make_image(image)
            config = directory / "ultralytics-config"
            config.mkdir()
            with environment({**smoke_environment(True), "YOLO_CONFIG_DIR": str(config)}):
                if args.enhancement_comparison:
                    report["comparison"] = enhancement_comparison(image, directory)
                if args.run_model:
                    report["inference"] = infer(args.engine, image, directory)
            with (directory / "resource_summary.json").open("x", encoding="utf-8") as stream:
                json.dump(report, stream, indent=2)
        print("PASS: requested checks completed; pretrained quality and platform parity are not certified.")
        return 0
    except Exception as error:
        print(f"Resource diagnostic failed: {str(error)!r}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
