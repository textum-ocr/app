"""Manual generated-PDF off/on recovery comparison; no automatic inference.

Exit 0: expected truncation-off/recovery-on behavior observed; 1: failure;
2: truncation not reproduced (inconclusive), or argparse error.
"""
from contextlib import ExitStack
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.smoke_kosmos_synth import (
    canonical_result, counts, environment, font, load_engine,
    output_directory, parser, save_job, smoke_environment,
)


def dense_lines(page_index):
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu".split()
    return [f"{page_index + 1:02d}-{i + 1:03d}: " + " ".join(words[(i + j + page_index) % len(words)] for j in range(24))
            for i in range(180)]


def make_pdf(path, pages=2, font_path=None):
    from PIL import Image, ImageDraw
    with ExitStack() as stack:
        images = []
        face = font(16, font_path)
        for index in range(pages):
            image = stack.enter_context(Image.new("RGB", (2480, 3508), "white"))
            draw = ImageDraw.Draw(image)
            draw.text((80, 60), f"TEXTUM synthetic dense page {index + 1}", fill="black", font=face)
            for i, line in enumerate(dense_lines(index)):
                draw.text((80, 96 + 18 * i), line, fill="black", font=face)
            image.save(path.with_name(f"dense_page_{index + 1}.png"))
            images.append(image)
        images[0].save(path, save_all=True, append_images=images[1:], resolution=300.0)


def is_truncation(engine, error):
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if engine._is_kosmos_truncation_error(error):
            return True
        error = error.__cause__ or error.__context__
    return False


def run_once(pdf, directory, *, enabled, pages, allow_summary):
    with environment(smoke_environment(enabled, allow_summary=enabled and allow_summary)):
        engine = load_engine()
        try:
            results = engine.run_kosmos_pdf(str(pdf), str(directory), language="English",
                                           double_pages=False, selected_rotation=0)
        except Exception as error:
            return {"ok": False, "truncation": is_truncation(engine, error), "error": str(error)}
        try:
            job = canonical_result(results, pages, allow_summary=enabled and allow_summary)
            save_job(directory / "result.json", job)
            return {"ok": True, "truncation": False, **counts(job)}
        except Exception as error:
            return {"ok": False, "truncation": False, "error": str(error)}


def comparison(off, on):
    if not on["ok"]:
        return 1, "Recovery-on failed"
    if off["ok"]:
        return 2, "INCONCLUSIVE: generated input did not reproduce truncation; recovery is not validated"
    if not off.get("truncation"):
        return 1, "Recovery-off failed for a non-truncation reason"
    if not (on["tiling_pages"] or on["summary_pages"] or on["partial_pages"]):
        return 1, "Recovery-on returned output without evidence of the expected recovery path"
    return 0, "PASS: truncation-off and recovery-on paths observed; summary/partial counts are NOT full transcriptions or quality proof"


def main(argv=None):
    cli = parser("Manual dense generated-PDF Kosmos recovery comparison. Uses local installed models only.")
    cli.add_argument("--pages", type=int, choices=range(1, 5), default=2, help="Generated pages, 1 to 4 (default 2)")
    cli.add_argument("--allow-md-summary", action="store_true", help="Explicitly allow source optional summary/partial output in recovery-on; NOT full transcription")
    args = cli.parse_args(argv)
    if not args.run_model:
        cli.error("--run-model is required; this is a manual local-model probe")
    try:
        directory = output_directory(args.output_dir, "textum-kosmos-truncation-")
        print(f"Artifacts: {str(directory)!r}")
        pdf = directory / "dense.pdf"
        make_pdf(pdf, args.pages, args.font)
        off = run_once(pdf, directory / "run_recovery_off", enabled=False, pages=args.pages, allow_summary=False)
        on = run_once(pdf, directory / "run_recovery_on", enabled=True, pages=args.pages, allow_summary=args.allow_md_summary)
        code, message = comparison(off, on)
        with (directory / "summary.json").open("x", encoding="utf-8") as stream:
            json.dump({"exit_code": code, "allow_md_summary": args.allow_md_summary,
                       "recovery_off": off, "recovery_on": on, "conclusion": message}, stream, indent=2)
        print(message)
        return code
    except Exception as error:
        print(f"Recovery smoke probe failed: {str(error)!r}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
