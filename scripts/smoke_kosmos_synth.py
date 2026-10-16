"""Explicit manual local-model probe with generated, non-sensitive input.

Never called by automatic test discovery. No installed settings/jobs touched;
artifacts are retained in a new directory. Mocked CLI tests are not model proof.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from app.models.job_result import build_fresh_page_result, save_job, validate_job


@contextmanager
def environment(values):
    old = {key: os.environ.get(key) for key in values}
    try:
        os.environ.update(values)
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def smoke_environment(recovery, *, allow_summary=False):
    return {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "TEXTUM_KOSMOS_TRUNCATION_RECOVERY": "1" if recovery else "0",
            "TEXTUM_KOSMOS_TRUNCATION_MD_FALLBACK": "1" if allow_summary else "0",
            "TEXTUM_REQUIRE_FULL_RESULTS": "0" if allow_summary else "1",
            # Exercise OCR, not a successful no-text preflight skip.
            "TEXTUM_PRINTED_TEXT_SCREENING": "0", "TEXTUM_PRINTED_TEXT_PREFLIGHT": "0"}


def output_directory(requested, prefix):
    if requested is None:
        return Path(mkdtemp(prefix=prefix))
    # Never overwrite a prior probe; the default is outside installed app data.
    path = requested.expanduser().absolute()
    path.mkdir(exist_ok=False)
    return path


def font(size, requested=None):
    from PIL import ImageFont
    if requested:
        return ImageFont.truetype(str(requested), size)
    for name in ("arial.ttf", "DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def make_image(path, font_path=None):
    from PIL import Image, ImageDraw
    with Image.new("RGB", (1400, 900), "white") as image:
        draw = ImageDraw.Draw(image)
        face = font(40, font_path)
        for index, text in enumerate(("TEXTUM smoke test", "Hello World 123",
                                     "The quick brown fox jumps over the lazy dog.",
                                     "Line 4: äöü ÄÖÜ ß", "Line 5: 2026-05-19")):
            draw.text((80, 80 + 80 * index), text, fill="black", font=face)
        image.save(path)


def load_engine():
    from app.modules import kosmos
    return kosmos


def canonical_result(results, expected, *, allow_summary=False, engine_name="kosmos-2.5"):
    if not isinstance(results, list) or len(results) != expected:
        raise ValueError("OCR cancelled or returned the wrong page count")
    pages = []
    for result in results:
        if not isinstance(result, dict) or result.get("error"):
            raise ValueError("OCR returned a page error")
        page = build_fresh_page_result(result["page_id"], result["image_path"], result["lines"],
                                       result["original_annotated"])
        if "line_map" in result:
            page["line_map"] = result["line_map"]
        # Match JobWorker's adapter: ordinary successful Kosmos pages may omit
        # diagnostics; skipped/recovered/summary pages supply explicit metadata.
        diagnostics = result.get("ocr_diagnostics", {"engine": engine_name, "status": "processed",
                                                      "output_kind": "full_transcription"})
        if not isinstance(diagnostics, dict):
            raise ValueError("Malformed OCR diagnostics")
        if (diagnostics.get("status") != "processed" or diagnostics.get("engine") != engine_name
            or diagnostics.get("error") or not any(line.strip() for line in page["lines"])):
            raise ValueError("OCR returned skipped/empty/error or unidentified output")
        if not allow_summary and (diagnostics.get("output_kind") in {"summary", "partial"} or diagnostics.get("truncated")):
            raise ValueError("Summary/partial output is not a full transcription")
        page["ocr_diagnostics"] = diagnostics
        pages.append(page)
    if len({page["page_id"] for page in pages}) != expected:
        raise ValueError("OCR returned duplicate page IDs")
    job = {"_version": 2, "pages": pages, "ocr_diagnostics": {"expected_pages": expected}}
    return validate_job(job)


def counts(job):
    diagnostics = [page["ocr_diagnostics"] for page in job["pages"]]
    return {"pages": len(job["pages"]), "line_counts": [len(page["lines"]) for page in job["pages"]],
            "tiling_pages": sum(any(event["kind"] == "tiling" and event.get("succeeded") is True
                                     for event in d.get("recovery_events", [])) for d in diagnostics),
            "summary_pages": sum(d.get("output_kind") == "summary" for d in diagnostics),
            "partial_pages": sum(d.get("output_kind") == "partial" or bool(d.get("truncated")) for d in diagnostics)}


def parser(description):
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--run-model", action="store_true", help="Explicitly run installed local models; can be slow and use substantial RAM/VRAM. Close Textum first.")
    result.add_argument("--output-dir", type=Path, help="NEW directory with existing parent; default retained OS temporary directory")
    result.add_argument("--font", type=Path, help="Optional local TrueType font")
    return result


def main(argv=None):
    cli = parser("Manual generated-image Kosmos probe; no downloads or installed job/settings changes.")
    args = cli.parse_args(argv)
    if not args.run_model:
        cli.error("--run-model is required; use --help before an explicit local-model run")
    try:
        directory = output_directory(args.output_dir, "textum-kosmos-smoke-")
        print(f"Artifacts: {str(directory)!r}")
        image = directory / "synthetic.png"
        make_image(image, args.font)
        with environment(smoke_environment(True)):
            results = load_engine().run_kosmos_single_image(str(image), str(directory / "processed"),
                        page_num=1, language="English", double_pages=False, selected_rotation=0)
        job = canonical_result(results, 1)
        text = " ".join(" ".join(page["lines"]) for page in job["pages"]).casefold()
        text = " ".join(text.replace("=", "").split())
        if "hello world 123" not in text:
            raise ValueError("Generated reference phrase not recognized: smoke probe failed")
        save_job(directory / "result.json", job)
        with (directory / "result_summary.json").open("x", encoding="utf-8") as stream:
            json.dump({"ok": True, "schema_version": 2, **counts(job)}, stream, indent=2)
        print("PASS: one nonempty schema-v2 transcription recognized the generated reference phrase; not a quality benchmark.")
        return 0
    except Exception as error:
        print(f"Smoke probe failed: {str(error)!r}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
