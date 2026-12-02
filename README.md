# Textum
- documentation: https://textum-ocr.github.io/

handwritten and printed text recognition application using PySide6 and transformers.

---

## 🛠️ try it out

right now, the simplest way to try Textum is to clone this repo locally, install the dev dependencies via the commands described [here](#setup-environment), download the required model weights with `python scripts/fetch_models.py -p resources`, and then run `python textum.py` from the venv.

sadly, we do not have hosting for the compiled binaries yet, because it's quite difficult to find a place that will host tens of gigabyte for free.

---

## what it does
- processes single images, PDFs, or folders of images
- recognizes printed text using Kosmos2.5 (tested on latin scripts)
- recognizes handwritten text using Churro3B (default) or TrOCR, with YOLO line boxes
- supports German, English, Dutch languages for unkown words highlighting 
- provides interactive side-by-side review interface for corrections
- exports results as plain text, DOCX, PDF

## system requirements
- python to run app in dev environment. 3.13 should be fine on linux. on windows prefer 3.12.x (like 3.12.10). python 3.14 is untested.
- CUDA-capable GPU strongly recommended for heavy use (CUDA 12.8 is bundled in compiled executable)
- minimum 8GB RAM, 16 recommended
- ~20GB disk space for dependencies and models
- linux or windows 10/11
- for building for windows, more than 16GB of RAM is strongly recommended! past builds have failed because 16 GB was not enough.

## setup environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first. We keep standard `python -m venv` virtual environments (not `uv venv`) for Nuitka compatibility, and use `uv pip sync` to install and sync exact dependencies into them.

### linux / macos
- create a vanilla venv: `python -m venv .venv-linux` (Python 3.12 or 3.13 on Linux, `.venv-macos` on macOS)
- activate venv: `source .venv-linux/bin/activate`
- sync deps with `uv`: `uv pip sync requirements.txt`
- download models: `python scripts/fetch_models.py -p resources`
- run app: `python textum.py` in dev env

### windows
for windows a script is provided that handles setup (requires [uv](https://docs.astral.sh/uv/getting-started/installation/) on `PATH`):
- make sure Python 3.12 is installed (or pass `-Python <path-to-python312.exe>`).
- `.\build_and_run.ps1 -Install` to create a vanilla `.venv-windows` and sync dependencies via `uv pip sync`
- or sync manually into an existing `.venv-windows`:
  ```powershell
  uv pip sync --python .\.venv-windows\Scripts\python.exe --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match requirements.txt packaging\windows\requirements-cuda.txt
  ```
- `python scripts/fetch_models.py -p resources` to download the required models into `resources/models/`
- `.\build_and_run.ps1 -Run` to run in dev env

## running the test suite

activate the development environment with the dependencies from
`requirements.txt`, then run from the repository root:

```text
python -m unittest discover -s tests
```

run one test file with
`python -m unittest discover -s tests -p test_review_reprocessing.py`.
for a headless run, set `QT_QPA_PLATFORM=offscreen` before starting Python.
for example, in Fish use `env QT_QPA_PLATFORM=offscreen python -m unittest
discover -s tests`. In PowerShell use `$env:QT_QPA_PLATFORM = "offscreen"`
before the test command.

the suite uses mocks, generated fixtures and small model tests. it does not
establish pretrained OCR quality, real CUDA recovery or native GUI and
packaged-build behavior. see [general GUI testing](documentation/docs/internal/GUI-TESTING.md)
and [TODO](documentation/docs/internal/TODO.md) for those checks.

## models

### GPU capability and memory preflight

Before loading Kosmos, TrOCR, or either YOLO detector, Textum checks current free
CUDA memory. It uses model estimates of 5.2, 0.7, and 0.3 GiB respectively, plus
30% activation allowance and 1 GiB safety margin. If memory is insufficient or
cannot be queried, it loads that model on CPU and logs the reason. CPU-only hosts
use CPU without querying CUDA memory. Transformer loaders use float32 on CPU and
float16 on CUDA, preserving their existing dtype policy.

On CUDA hosts it first checks the current device's compute capability against
the installed PyTorch build's architecture list. Following Wilhelm's source
policy, an exact `sm_<major><minor>` entry is required; absent entries or query
failures select CPU before checking memory. CPU-only hosts make no capability
queries. This is a conservative selection policy, not a complete test of CUDA
binary/PTX compatibility: PTX-only or non-exact entries are not accepted.

These estimates are heuristics, not memory reservations or protection against
every out-of-memory error. Different models within one job can select different
devices. Real Windows/CUDA memory validation remains pending. Known context
faults now disable subsequent CUDA use; engine-specific page retries are not
yet implemented.

### Per-job CPU notices

Running job cards show each model's CPU-selection reason, including normal
CPU-only operation. Full reasons are available in tooltips and accessible text.
The jobs panel counts affected running jobs and shows one informational popup
per affected run. Some models in the same job may still use GPU; CPU selection
can be slower and does not guarantee successful OCR or recovery from a fault.

Notices are transient, isolated by job, replayed across pagination, and cleared
on cancellation, completion, failure or thread exit. They do not change the job
database or result schema. Persisted diagnostics remain a later integration
step; the process-level restart notice below is separate from per-job notices.

### Job concurrency

The saved maximum-concurrent-jobs setting applies on CPU-only hosts. On CUDA
hosts the effective limit is one job, including jobs whose individual model
preflight later selects CPU. If the CUDA availability query itself fails, jobs
are also serialized conservatively; a normal CPU-only result uses the saved
limit. The saved setting is never overwritten by the CUDA cap.
Manual and automatic starts share this policy; automatic starts remain
oldest-pending-first. A cancelled, failed or completed worker holds its slot
until its QThread actually finishes. Duplicate starts cannot replace a retained
worker. After a known CUDA context fault, configured CPU concurrency applies
without querying CUDA, while still counting the faulting worker until exit.

### CUDA context faults

Device-side assertions, CUDA illegal-memory-access/launch-failure signatures
and destroyed-context errors latch CPU mode until the app restarts. OOM,
unsupported hardware and generic CUDA errors alone do not poison this latch.
Textum reports faults before exception cleanup, skips its subsequent CUDA
availability/capability/memory queries, fences previously loaded GPU models,
and avoids GPU-to-CPU transfers and CUDA cache cleanup on a poisoned context.
Library-internal availability checks are allowed; GPU operations are not.

The jobs panel keeps a restart notice even after the affected job ends, and new
jobs may run on CPU. At this integration stage, the faulting attempt fails:
automatic engine-specific page retry is still pending. Restarting a controller
or job cannot reset the process latch. Hardware CUDA recovery and real-model
CPU execution still need validation; mocked errors are not hardware proof.

### YOLO CPU retry support

Segmentation exposes keyword-only `force_cpu=True` to reload both detectors on
CPU without CUDA preflight. The owning OCR engine controls when to retry; this
interface does not introduce an automatic retry loop. CUDA failures (including
OOM) propagate with their cause, while ordinary non-CUDA segmentation failures
keep the existing empty-list/full-image-fallback contract. Only known context
faults latch process CPU mode; OOM alone does not.

Both detectors use float32 with explicit device and `half=False`. Internal
images and OCR crops stay RGB; only arrays handed to Ultralytics become BGR,
matching its preprocessing. Labels use model class names with numeric fallbacks.
Images close on success/failure, model references are released, and CUDA cache
cleanup is guarded against context poisoning. TrOCR now owns a whole-page CPU
retry and persists its recovery event. Kosmos also retries GPU-failed pages on
CPU, without involving these detectors.

### CUDA startup diagnostics — revisit pending

The application entry point sets `CUDA_LAUNCH_BLOCKING=1` and
`CUDA_DEVICE_ORDER=PCI_BUS_ID` before importing Ultralytics/PyTorch. These are
defaults only: explicit environment values are preserved. Launch blocking
makes CUDA operations synchronous for clearer error attribution, but reduces
CPU/GPU overlap and may slow OCR. This is separate from debug logging and is
not a fix for OOM or a poisoned context. Its default is intentionally marked
`[REVISIT]`; benchmark before deciding whether it should become opt-in.

To disable blocking for a launch, set `CUDA_LAUNCH_BLOCKING=0` before starting
`textum.py`. Changes require a fresh application process. CPU-only hosts get
the same environment defaults without CUDA initialization here. Standalone
diagnostic scripts do not run this application entry-point setup. Allocator
tuning remains off by default; explicit allocator environment values are not
changed. See [TODO](documentation/docs/internal/TODO.md) for the performance/error-reporting follow-up.

pretrained models are required, are not included in this repository, and must be placed in `resources/models/`.

from the repository root, run `python scripts/fetch_models.py -p resources` to download all required model files from Hugging Face into the expected directories.

The repository retains Git LFS attributes for `.onnx`, `.pb`, `.h5`,
`.safetensors`, `.pt`, `.pth`, `.bin` and `.ckpt` formats, including nested paths.
This is an attribute policy, **not a change to model delivery**: downloaded
`resources/models/` remains ignored, and no weights or required LFS checkout
are added. Ordinary setup still uses the fetch script. Intentionally tracking
a matching file would require configuring Git LFS and separately reviewing
storage/licensing; the attributes alone do not install filters, unignore files,
convert old commits or prove an LFS upload works. No history migration is needed
or performed for this integration.

The fetch script also prepares `resources/models/churro3b/` for Churro3B.
Churro is pinned to revision
`2e9b52d8d8456f86f7b431e54e9a4f873d1ab773`; its weights occupy roughly 7.5 GB.
The inspected upload has no model card or license declaration. Confirm its
license/provenance before distributing bundles containing these weights.
Downloaded models stay untracked; Linux/Windows builds include the local
resources directory and the required Qwen model, processor and tokenizer modules.

### Handwritten model selection

Settings → Advanced Settings → Handwritten Model Selection offers Churro3B
and TrOCR. Churro3B is the default for new installs and existing settings missing
`use_churro3b`; an explicitly saved `false` selects TrOCR. The selection applies
when a queued/restarted handwritten job starts; changing it does not switch a
running job. Printed jobs still use Kosmos. Fetch the selected model first:
missing Churro resources cause a visible job error, not a silent switch to TrOCR.

Churro transcribes the whole processed page with Wilhelm's original diplomatic
transcription prompts, 800-new-token limit and four-beam generation. YOLO boxes
are assigned by line order, not verified text matching; extra output lines have
no fabricated box. Raw annotations remain unmarked; language highlighting
affects only editable lines. Rotation, page splitting, review/Done state and
export use the existing schema-v2 pipeline. Parser cleanup retains the source
tag/entity handling, including its deletion/addition behavior.

Churro loads a fresh model/processor after YOLO segmentation for each page,
then releases recognition references and tensors before the next page. Detector
crops are discarded once their boxes are extracted. Source bfloat16 dtype is
retained on CPU and CUDA. CUDA cache cleanup is GPU-only and poison-guarded;
CPU paths do not query CUDA for cleanup. Tracebacks may retain failed inference
objects until exception unwinding; actual hardware VRAM release is unverified.
After a CUDA error or OOM, Churro retries the complete page once with fresh CPU
segmentation and recognition, retaining page identity and CPU-generated boxes.
The rest of that job stays on CPU; successful retry is recorded separately from
an active error. A failed CPU retry reports both reasons and fails the job,
without saving a partial result. Ordinary non-CUDA and already-CPU recognition/
load failures do not trigger another attempt. OOM alone does not force later
jobs onto CPU; poisoned CUDA retains the process CPU latch and restart notice.
Cancellation is checked between preprocessing/load/segmentation/
generation boundaries, not by interrupting native inference. Loads are local
only with remote code disabled; no process-wide output-stream filtering is used.
Tiny generated-model CPU checks pass, but pretrained Churro quality, generation
completeness, CUDA/Windows and packaged offline behavior remain unverified.

### Optional CUDA allocator tuning

Textum does **not** enable `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
automatically. This is separate from CPU recovery. The experimental allocation
strategy may help fragmentation on supported Linux CUDA builds; its benefit for
Textum is unmeasured, and standard PyTorch 2.8 Windows builds do not support it.
See the [allocator decision](documentation/docs/internal/richard-wilhelm-integration.md#decisions-and-adaptations) and
[benchmark TODO](documentation/docs/internal/TODO.md). Existing user allocator settings are untouched.
For an explicit supported-Linux experiment, set it before launching, for example:

```sh
env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python textum.py
```

This example replaces the variable for that process; if you already use other
allocator options, review/combine them deliberately. It cannot create extra VRAM
or recover a poisoned CUDA context. Compare against an unset variable or
`expandable_segments:False` in a fresh process; do not change defaults without
measurements and platform validation.

### PDF render budget

`TEXTUM_PDF_RENDER_MAX_PIXELS` limits each PDF page raster (default 80,000,000).
It must be a positive integer; invalid/zero/negative values fail explicitly.
Normal pages keep requested DPI and RGB/no-alpha rendering. Oversized pages
use a checked uniform lower scale, including below 72 DPI, without changing
aspect ratio. Integer bounds are checked before rendering and actual raster
dimensions before copying image samples. Invalid/unrenderable geometry fails
with page/path context rather than bypassing the limit. Rotation, split pages
and the RGB JPEG save path are retained.

This limits individual page rasters, not total memory for a multi-page PDF;
page arrays are still retained for downstream processing. Reduced resolution
can affect OCR quality. Generated-PDF tests exercise the installed macOS
renderer; Windows/Linux/packaged and large-memory-pressure parity remain open.

### Restarting jobs

Restarting a failed or cancelled job permanently discards its previous generated
result, edits, integrity sidecar and processed images before requeueing. There
is no backup/restore if the next run fails. Only canonical job-specific paths
under the configured data directory are eligible; source inputs and unrelated
jobs are preserved. Unsafe paths or cleanup failures block processing and
surface an error. A retained worker must finish exiting before restart.

Workers repeat cleanup at actual start, including queued/interrupted runs, and
create an empty processed-image directory before OCR. Cancellation before start
does not delete outputs; cancellation during cleanup stops subsequent OCR.
Real Windows locking/junction and native UI checks remain unverified.

The jobs header also offers **Restart cancelled / failed jobs**, including jobs
beyond the visible page. It attempts available slots immediately, respecting
CPU concurrency/CUDA serialization and workers still exiting. Remaining jobs
stay pending and follow the existing automatic-start setting, or can be started
manually. Retained workers block cleanup; changed/deleted jobs are skipped and
individual failures are reported without aborting the batch. The action reports
counts, warns of permanent output/edit discard and cannot run duplicate batches.
Pagination and scroll use the current virtualized refresh path. Processing one
restart per event-loop turn yields between jobs; a large individual cleanup can
still pause that turn, so this is not background or nonblocking deletion.

### Persisted OCR diagnostics

Wrapped v2 jobs may now contain optional `ocr_diagnostics`. Older v2 files
remain valid without it; v1/raw-list files are still rejected. On pages the
object requires `engine` (`trocr`, `kosmos-2.5`, `churro3b`) and `status`
(`processed`, `skipped`, `error`). Optional typed fields retain active errors,
skip reasons/screening measurements, manual override, recovery events, selected
tile strategy, output kind (`full_transcription`, `summary`, `partial`) and
truncation. Unknown diagnostic keys, invalid types and nonfinite measurements
are rejected. Successful recovery uses events, not a stale active error.

Job-level `ocr_diagnostics.cpu_fallbacks` records distinct `(model, reason)`
observations from that worker. These are job-wide notices, not claims that every
page ran on CPU and not automatic retry events. Review edits/done saves retain
diagnostics without changing raw annotations or line maps; text export still
exports only editable text with its existing marker options/page headings.
Failed runs still use the DB error outcome without saving partial results.
Recovery/screening/summary producers remain separate later integration commits.

### kosmos-2.5

Unrecovered Kosmos inference, decoding, postprocessing and page errors now fail
the job rather than producing error text or a successful partial result. Page
failures carry index, ID, path and original exception causes. All three input
modes share the same checked page boundary; cancellation remains distinct from
failure, and existing image/model/tensor cleanup stays active. A CUDA/OOM page
failure releases the failed GPU model, loads a fresh float32 CPU model and
retries that page once. Remaining pages use that CPU model; successful recovery
retains annotations/order and a typed recovery event without an active error.
Failed CPU recovery aborts without saving a partial job. Cancellation is checked
before/after reloading and retrying, including cancellable model-lock waits.
OOM changes only that job; poisoned CUDA contexts retain process CPU mode and
the restart notice. CPU loaders/inference/cleanup bypass application CUDA
queries and operations. Initial model-load failures and already-CPU failures
remain fail-fast, matching the source retry boundary. Real CUDA/Windows/model
parity is still unverified.

Kosmos now limits generation to the configured text context minus input tokens
and one-token headroom. It rejects an effectively exhausted budget (one token
or less); missing context metadata uses the source 4096 fallback, while invalid
known limits fail explicitly. The existing positional-embedding workaround is
retained with bounded sizing. Integer tokens/masks keep their dtype; floating
inputs convert to model dtype.

Hitting the output cap without a terminal effective EOS fails before decoding,
postprocessing or result saving. Generation-config EOS overrides model fallback
IDs; unknown EOS at the cap is treated as likely truncation. Structured output
sequences and token shapes/types are checked. Below-cap output keeps the source
heuristic, not a proof of complete OCR. Truncation is not a CUDA retry trigger;
adaptive tiling handles these guard errors separately from device recovery.

Tiling recovery is enabled by default; set `TEXTUM_KOSMOS_TRUNCATION_RECOVERY=0`
to disable it. It tries horizontal splits of 2, 4, 8 and 12, then vertical
splits of 2, 4, 8 and 12, with 3% page-axis overlap. Impossible strategies on
tiny images are skipped. The first successful strategy wins; unrelated errors
stop recovery, and exhausting the strategies fails without saving partial text.
Fine strategies can be expensive: every crop runs OCR using the current model.

Merged annotations use page coordinates and stable top-to-bottom/left-to-right
ordering. Only near-identical boxes with matching raw text from different crops
are deduplicated, preserving repeated text in distinct columns or lines. Text
without boxes is retained in crop order anchored to crop origins, without
inventing coordinates or text-only deduplication. Editable language markers,
immutable raw annotations and explicit line maps survive worker persistence.
The selected strategy and recovery event are recorded in v2 diagnostics, along
with CPU retry events if applicable. Cancellation is checked between crops and
attempts; unfinished recovery is discarded. Real-model completeness/quality,
CUDA/Windows and packaged parity are still unverified; successful EOS/crop
recovery is not proof of perfect transcription.

After all full-transcription crop strategies truncate, an optional Markdown
fallback uses the same Kosmos model with Richard's prompt:
`<md> Summarize the visible text content concisely. Do not transcribe all text.`
This is a summary, not OCR of every word, and has no bounding boxes. It is
disabled by default (`TEXTUM_KOSMOS_TRUNCATION_MD_FALLBACK=0`). The default
`TEXTUM_REQUIRE_FULL_RESULTS=1` rejects summary/partial pages without saving
the job, even when fallback is enabled. Accepting them requires both
`TEXTUM_KOSMOS_TRUNCATION_MD_FALLBACK=1` and `TEXTUM_REQUIRE_FULL_RESULTS=0`;
crop recovery must remain enabled too.

A capped full-page summary tries Markdown crops: horizontal 2/3/4/6/8, then
vertical 2/3/4/6, stopping at the first complete strategy. Capped crop flags
explicitly trigger retries; unrelated failures still stop immediately. If all
strategies truncate, the original full-page partial summary is retained and
visibly marked, never a prefix from failed crops. If generation produced no
usable full-page summary and every crop fails, the job fails. Accepted summary
text includes a warning line; v2 diagnostics record summary/partial kind,
truncation and recovery history. Review shows a persistent completeness notice
and absent-box explanation, including after text edits/save/reload. Ordinary
OCR, raw annotations, line maps, cancellation and fresh CPU retry are preserved.

Printed OCR now screens each processed page on CPU after border removal,
rotation, splitting and page identification. It runs the region detector only,
with weak-stroke enhancement, confidence 0.5, minimum area ratio 0.0025 and
minimum short side 24 pixels. No-region and only-small-region pages are retained
as empty skipped pages, with their identity/image and typed skip reasons/counts,
rather than feeding them to Kosmos. Screening does not add a CPU fallback notice.
Detector/load/import failures allow OCR instead of being treated as blank pages.
Handwritten processing keeps its existing segmentation behavior and is not
screened by this printed-page hook.

Both `TEXTUM_PRINTED_TEXT_SCREENING` and `TEXTUM_PRINTED_TEXT_PREFLIGHT` default
to `1`. Set screening to `0` to bypass detection, or preflight to `0` to run OCR
despite a skip recommendation. The review notice explains why OCR was skipped
and warns that screening can miss real text. Skip metadata survives save/load;
exports retain the empty page's position. Cancellation is checked between pages
and after screening, before OCR/save. These thresholds are heuristics: faint-text
and false-negative accuracy need real-model validation. Review can force OCR
of a selected printed page using **Re-run OCR**, bypassing screening.

Model requirements now include Wilhelm's Churro preparation upgrades:
`transformers==5.10.2`, `huggingface-hub==1.26.1`, `hf-xet==1.6.0`,
`regex==2026.7.19` and `tokenizers==0.22.2`. Existing platform-specific torch
installation and license tooling remain unchanged. Installing updated requirements
also installs the new Hub HTTPX/CLI dependencies; an existing environment is not
automatically upgraded. These pins pass platform metadata resolution and 366
offline candidate-stack tests, including real tiny CPU model API checks and
existing checkpoint-processor tensor comparisons. Real pretrained OCR accuracy,
CUDA/native Windows/Linux and packaged binaries still need validation. Churro
model fetching/packaging and recognition/selector remain later integration items.

New job results now include a metadata-only `<job>.integrity.json` sidecar.
Physical input pages are counted before OCR; expected generated/split pages are
counted independently from the fresh `PAGE*.jpg` output directory, not from the
result list. Unreadable counts stay unknown. Summaries report result/skip/line/
region counts, recovery-event counts, summary/truncation flags, duplicate IDs
and fewer generated pages than physical inputs. Count agreement is not proof
of OCR accuracy or complete text recognition.

Original input/expected counts live in typed v2 job diagnostics and survive
review edits, done toggles and reloads, along with page recovery history. Saves
refresh the sidecar using the current result; it never includes OCR text, boxes,
input paths or recovery-error text. Result and sidecar writes are individually
atomic, **not a two-file transaction**. A sidecar-write failure can leave a valid
new result and an old/missing sidecar; stale counts must not be accepted.

Sidecars bind to the result's SHA-256 and file identity/size/timestamps. The
shared reader defaults to digest verification. Job-list refresh uses the
producer-recorded file signature and caches metadata checks, avoiding result
reads/hashing during UI refresh or paint. This is stale-file detection, not a
tamper-proof signature. Complete job cards/tooltips/accessibility show skipped
page counts and completeness/summary warnings without changing job status or
CPU notices. Legacy results without expected-count metadata are not assigned
invented counts.

**Re-run OCR** is available on skipped and processed pages in Review. It asks before
replacing the selected page's text, including manual edits, and clearing its Done
state. It uses the already-processed image on a cancellable background thread.
Printed pages use Kosmos with its normal recovery policy and bypass text screening.
Handwritten pages use the recorded engine, or the current handwritten engine setting
if the result predates engine metadata. The job's saved language is passed through.
Summary and partial output are labeled in Review. A CUDA context fault displays a
CPU/restart notice in Review and the main job view.

Normal jobs and review OCR share a FIFO GPU execution slot, held through model
cleanup. Review shows **Waiting for GPU** before loading any models; waiting can
be cancelled without stopping the current owner. FIFO follows worker arrival,
not all pending DB records; a normal worker may show running while waiting for
review. CPU-only hosts and latched CUDA faults retain CPU concurrency; unknown
CUDA availability serializes conservatively. The slot prevents overlapping
GPU-capable application runs but is not a reservation or guarantee against OOM.

While OCR runs, the selected page is read-only; other pages can still be edited
and saved. Only the selected page is replaced after success, retaining identity,
screening details, earlier recovery events and original job count metadata.
Its sidecar is refreshed through the shared v2 writer. Changed/ambiguous target
identities or changed page order are rejected; unrelated disk edits and unsaved
editor text on another page are retained. File checks are best-effort conflict
detection, not a cross-process transaction. Cancellation and inference failure
leave the prior OCR intact. A failed sidecar write may follow a valid result
write; this is reported with a reload instruction, not claimed as a rollback.
Closing during OCR requests cancellation and defers window destruction until
the worker exits, without blocking the UI. An in-flight model call cannot be
forcibly interrupted; cancellation takes effect at the next safe check.

Revisit: the summary prompt deliberately shortens content. Confirm that this
is wanted for OCR recovery before changing defaults. Real-model adherence to
the prompt, quality/completeness, CUDA/Windows and packaged parity remain open.

- https://huggingface.co/microsoft/kosmos-2.5
- location: `resources/models/kosmos-2.5/`
- size: ~5GB
- used for: multimodal printed document understanding

### TrOCR page lifetime

TrOCR loads its recognition model and processor after YOLO segmentation for each
page, shares them across that page's lines, then releases references and collects
garbage before the next page. CUDA cache cleanup is guarded against poisoned
contexts; CPU pages do not request CUDA cleanup. This avoids keeping TrOCR weights
resident during the next page's detection, at the cost of reloading per page.
Cancellable load-lock waits, partial line results, annotations/boxes, contrast
and optional debug images remain supported. Exception tracebacks may temporarily
retain inference objects. Actual VRAM usage and reload speed need hardware checks.

If a TrOCR page fails with a CUDA error or OOM, Textum retries the whole page
once on CPU, including fresh YOLO region/line detection and recognition weights.
Failed attempt text is discarded, page IDs/boxes/order remain intact, and that
job stays on CPU for later pages. Retry occurs after exception unwinding and
garbage collection, not by transferring the failed GPU model to CPU. Successful
recovery is a typed `cpu_retry` event with its reason and no active OCR error.
Cancellation skips further retry work; a failed CPU attempt fails the job.
OOM alone does not disable future jobs' GPU use; poisoned contexts retain the
restart notice/process CPU latch. Real CUDA/Windows/model parity is still open.

Unrecovered TrOCR encoding/inference, crop/contrast/debug-output, model-loading
or page-processing failures now propagate through the worker's failure outcome,
with line/page context and original exception causes. They are never inserted as
recognized text or returned as a successful partial job; no result file is written
for the failed run. Cancellation still skips result writing normally. A genuinely
recognized phrase such as "recognition error" is ordinary text, not an error signal.

### TrOCR
- custom model finetuned on 105 diary pages from concentration camps
- location: `resources/models/trocr/`
- size: ~1.5GB
- used for: in-domain handwritten text recognition

### YOLO
- custom trained yolov9 models for line and region segmentation. trained by swedish national archives
- https://huggingface.co/Riksarkivet/yolov9-regions-1
- https://huggingface.co/Riksarkivet/yolov9-lines-within-regions-1
- location: `resources/models/yolo/`
- files: `yolov9-lines.pt`, `yolov9-regions.pt`
- size: ~120MB each

## Offline broken-result audit

`scripts/audit_broken_jobs.py` reads an existing `jobs.db` and its recorded,
canonical result files. It audits schema-v2 structure/active errors and the
source tool's error-text signatures; recognized legacy `text` inputs can also
be inspected without migrating or restoring legacy app support. Error-like
text is a **heuristic**, not proof of corruption. Missing/unrecorded result
files are skipped, as in Richard's source, not claimed as detected failures.

```sh
python scripts/audit_broken_jobs.py --data-root /path/to/textum-data
```

Without `--data-root`, the script reads existing platform settings without
creating them. Audit opens SQLite read-only, creates no schema, and does not
automatically write a report. `--report /path/to/new-report.json` explicitly
writes a new report (including up to 220 characters of OCR per finding); treat
that report as sensitive. Existing files and database/settings/artifact paths
cannot be overwritten by the report.

Close Textum and review the findings before applying changes. Select explicit
IDs with repeatable `--job-id`; the following quarantines that job's canonical
JSON, integrity sidecar and processed-image directory, then marks it error:

```sh
python scripts/audit_broken_jobs.py --data-root /path/to/textum-data --apply --app-closed --job-id JOB_ID
```

`--app-closed` is your acknowledgement, not proof that no worker remains alive;
any DB row still marked running blocks the operation. `--requeue` additionally
sets selected jobs pending; it never launches OCR. `--purge` instead permanently
removes staged artifacts, including prior results/edits, after the DB commit.
Both options require `--apply`. Quarantine uses unique directories under
`quarantine_corrupt_jobs/` and does not replace earlier backups. Linked paths,
source overlap, changed rows/artifacts and invalid IDs are refused. Moves must
stay on the same filesystem. File moves and DB commits are not one atomic
transaction: pre-commit failures attempt restoration, while a failed purge can
leave committed DB changes and remaining quarantine artifacts for recovery.

Exit codes: 0 for a completed audit (even with findings) or successful apply,
1 for an operational/safety failure, 2 for invalid arguments. No real user
jobs were changed during the implementation tests.

## Offline truncation-log reset

`scripts/reset_jobs_with_final_truncation.py` reads only existing database
metadata and `log.txt`/`log.txt.N` in the selected data directory. It never
opens OCR result JSON, integrity sidecars or images. Without `--data-root`,
it reads the existing platform settings, without creating them.

```sh
python scripts/reset_jobs_with_final_truncation.py --data-root /path/to/textum-data --dry-run
```

By default it flags completed pages with final Markdown truncation warnings.
`--include-md-fallback` also includes nontruncated Markdown summaries;
`TEXTUM_RESET_INCLUDE_MD_FALLBACK=1` enables that option by default, and
`--no-include-md-fallback` explicitly disables it. Output contains IDs/counts,
not OCR text. Logs are heuristic historical evidence, not proof of current
result contents: rotated-away information and review edits cannot be inferred.

Scoped logs require a unique eight-character job prefix, a matching full ID
in the page-start path, and an identifiable job-start/page-finish pair.
Serial legacy unscoped logs are supported; overlapping legacy workers,
ambiguous prefixes, missing attempt starts and unfinished pages are excluded.
Review-only reprocessing is excluded outside active job runs, and a later
identifiable job attempt supersedes earlier warnings. Unattributed event
counts are reported; zero findings does not certify complete OCR.

Close Textum, review the evidence and select exact full IDs (repeatable):

```sh
python scripts/reset_jobs_with_final_truncation.py --data-root /path/to/textum-data --apply --app-closed --job-id JOB_ID
```

Apply transactionally sets only selected flagged rows to pending and clears
start/end timestamps, error message and result path. Any running job, changed
logs/selected rows/ID set, unexpected DB trigger or linked DB/log file blocks
the operation. `--app-closed` is an acknowledgement, not process detection.
No files are deleted and OCR is not launched. **The next normal worker run
discards the previous results and edits**, matching the approved restart
behavior; make a backup first if needed. Exit codes: 0 completed (with or
without findings), 1 operational/safety failure, 2 invalid arguments.

## Offline integrity-sidecar summary

```sh
python scripts/summarize_integrity_manifest.py --data-root /path/to/textum-data
python scripts/summarize_integrity_manifest.py --data-root /path/to/textum-data --flagged-only
```

This read-only CLI reads only direct `jobs/*.integrity.json` sidecars; it
never opens, stats or hashes OCR results or images, prints input paths or OCR
text, or writes files/DB rows. The normal summary needs no database or logs.
Omitting `--data-root` reads existing platform settings without creating them.
Recognized legacy metadata can be summarized without restoring legacy app
storage. Invalid records are counted separately, not silently called healthy.

It preserves Richard's totals for jobs, matched/mismatched pages, errors,
Markdown fallback/truncation and tiling recovery, plus our newer duplicate-ID
and fewer-generated-than-input flags. **`jobs_full_ok` is the source metric:**
page counts explicitly match and no error, summary or truncation flag is set.
Tiling alone does not fail that metric; the newer flags are reported separately.
Unknown expected page counts are not full-ok. Non-full-ok IDs are limited to
50, with an explicit total; untrusted IDs are escaped for terminal output.

`metadata_only_unverified True` means sidecar freshness, digest/provenance and
transcription quality are **not verified**. A stale sidecar can still describe
an old result, and zero issue flags cannot certify current complete OCR.

`--flagged-only` uses existing DB IDs and R-17b's scoped, rotated-log parser in
the **same selected root**. Only final Markdown truncation markers qualify;
nontruncated summaries stay excluded even if the reset tool's inclusion
environment variable is enabled. Ambiguous/missing log evidence is excluded
as described above. Missing/unreadable filter prerequisites fail explicitly.
Linked sidecars/jobs directories and concurrent sidecar replacement are
refused. Exit codes preserve the source: 0 summary generated, 2 no valid
matching records (also invalid arguments), 1 operational/safety failure.

## Manual generated-input Kosmos smoke probes

Close Textum and run these explicitly in the intended model environment.
They can be slow and consume substantial RAM/VRAM. No inference runs on import,
`--help`, or automatic test discovery. `--run-model` acknowledges the manual
run; weights must already exist in the normal local resources directory.

```sh
python scripts/smoke_kosmos_synth.py --run-model
python scripts/smoke_kosmos_truncation_recovery.py --run-model --pages 2
```

Both generate non-sensitive inputs and retain artifacts in a newly allocated
OS temporary directory, printed at startup. `--output-dir /path/to/NEW-dir`
instead selects a new directory with an existing parent; existing paths are
never reused/overwritten. `--font /path/to/font.ttf` selects a local font.
No installed settings/jobs are read or changed, and no downloads are attempted.
Run each CLI as its own process: controlled flags are process-wide, temporarily
overridden and restored, not an API for concurrent application workers.

The image probe requires one nonempty valid schema-v2 page, no active error or
summary/partial output, and recognition of the generated “Hello World 123”
reference phrase. Its `result_summary.json` contains counts, not OCR text.
Successful runs also retain schema-v2 `result.json` and its integrity sidecar
in the new artifact directory (inside each off/on directory for PDF attempts).
These results contain only OCR of the generated non-sensitive input.
This narrow sanity check is not a quality/completeness benchmark.

The dense-PDF probe runs identical generated pages in separate off/on output
directories. Recovery is explicitly `0` then `1` (unsetting it would now leave
it enabled). Screening/preflight skips are disabled to exercise OCR. Default
comparison requires full output, keeps Markdown fallback off and full-result
enforcement on. `--allow-md-summary` explicitly enables the source optional
summary/partial path only in recovery-on; summary/partial page counts are
reported as such, **not full transcriptions**. Inference uses current local-only
loaders with Hugging Face/Transformers offline flags set. No generation budget
or production OCR behavior is patched to manufacture a successful comparison.

`summary.json` records both attempts and their conclusion. Exit 0 requires a
recognized truncation failure with recovery off, valid complete page coverage
with recovery on, and successful tiling/summary recovery evidence. Exit 2 means
the input did not reproduce truncation (inconclusive, **not a pass**), or invalid
arguments; exit 1 means failure. The simple probe uses 0 for pass, 1 for failure,
2 for invalid arguments. Synthetic input may not trigger truncation on every
model/environment. Mocked CLI tests do not establish real pretrained quality,
CUDA behavior or successful recovery; record actual manual results separately.

## Resource and external-input diagnostics

```sh
python scripts/check_ocr_resources.py
python scripts/check_ocr_resources.py --model trocr --require-cuda
python scripts/check_ocr_resources.py --run-model --engine churro3b
python scripts/check_ocr_resources.py --run-model --engine trocr --image /path/to/document.png
python scripts/check_ocr_resources.py --enhancement-comparison --image /path/to/faint-page.png
```

Default mode checks the current resource policy for Kosmos, TrOCR, YOLO and
Churro, reporting device/reason and heuristic model memory requirements. It
also reports the source RGB-fp32 arithmetic for 512, 2048, 3500 and 4096-square
inputs **without allocating those tensors**. It loads no models, reads no
documents/settings/jobs and creates no artifact directory. Normal CPU fallback
is successful; CUDA query failures, a latched context fault, invalid policy
results, or unmet `--require-cuda` fail. That option checks selected preflight
decisions, not whether later inference really used CUDA. `--model` is repeatable.
Estimates/snapshots are not reservations, peak-VRAM guarantees or proof that
arbitrarily large inputs fit. The existing PDF render safety budget remains.

Inference requires both `--run-model` and `--engine` (one of the four names).
Close Textum first; it may be slow and use substantial RAM/VRAM. Without an
explicit `--image`, it generates a non-sensitive printed page. External images
are read-only; **their OCR/comparison artifacts may contain sensitive content**.
Outputs stay in a new retained OS temporary directory or `--output-dir NEW-dir`
with an existing parent; existing directories are never reused/overwritten.
Ultralytics configuration is isolated under that artifact directory. Current
local model loaders and Hugging Face offline flags are used; installed Textum
settings/jobs and external source files are not modified.

OCR checks require one nonempty valid v2 page with no active error, skip,
summary or truncation; successful results include `result.json`, integrity
sidecar and a count report. YOLO requires nonempty detections with valid crops
and boxes, not OCR text. Empty/malformed results and inference/write failures
return nonzero. `--enhancement-comparison` saves original/enhanced/side-by-side
PNGs using current preprocessing without loading models or asserting better
detection. It can run alone or alongside inference. Counts/images demonstrate
execution and output structure, not transcription or faint-text accuracy.

Exit 0 means requested checks completed, 1 means failure, 2 invalid arguments.
Real-model/CUDA/quality gates remain in TODO; automated tests mock inference
and generate their inputs rather than restoring historical JPEG fixtures.

## Integration verification handoff (2026-10-17)

The Richard/Wilhelm semantic implementation and scoped local history/preservation
audit are summarized in the [integration inventory](documentation/docs/internal/richard-wilhelm-integration.md).
This is not certification of full OCR parity or release readiness; real-model,
Windows/CUDA, native/offline builds, licensing and revisit checks remain in
[TODO](documentation/docs/internal/TODO.md). No rebase/merge/push was performed during the audit.

The fresh final suite passes 573 tests using the declared dependency stack in
a separate requirements-constrained overlay. The development venv remains on
its earlier baseline; do not mistake that for the upgraded requirements.
Temporary overlays are disposable: an old directory existed but had lost its
package bodies/metadata, causing the first audit rerun to fail before rebuilding
it. Verify versions/import paths and install the intended requirements into a
deliberately chosen environment before reproducing checks. Do not reuse an
old temporary path solely because it still exists. Audit evidence, exact test
commands and remaining gates are in the linked plan.

## building

building takes a long time due to complex dependency trees and large packages (torch, transformers). nuitka compiles python to C then to native machine code.

installing ccache can help with build time. consider using the cluster build scripts if available.

### linux build
- run `bash build.sh`
- uses nuitka to compile python to standalone executable
- requires torch_shm_manager binary from torch package
- excludes unused transformers models via `--nofollow-import-to` flags
- generates `dist/textum.dist/` folder with executable and dependencies
- creates `dist/textum-dist-linux.tar.gz` archive

### windows build
- install python 3.12.10 via powershell:
    - `Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe" -OutFile "python-installer.exe"`
    - `Start-Process -FilePath .\python-installer.exe -ArgumentList "/quiet InstallAllUsers=1 PrependPath=1" -NoNewWindow -Wait`
- install microsoft's cpp runtime:
    - `Invoke-WebRequest "https://aka.ms/vs/16/release/vc_redist.x64.exe" -OutFile "vc_redist.x64.exe"; Start-Process .\vc_redist.x64.exe "/install /quiet /norestart" -Wait`
- run `.\build_and_run.ps1 -Install` to setup venv
- run `.\build_and_run.ps1 -Build` to build executable
- uses nuitka with mingw64 compiler (gcc for windows)
- prompts for version confirmation before build
- generates `dist/textum.dist/` folder
- creates versioned zip archive: `dist/textum-dist-windows-<VERSION>.zip`

### build scripts
- `app/__version__.py`: canonical fallback app version (builds prefer an exact Git semver tag such as `v0.3.0` when present, and stamp `resources/build_info.json` with version and short commit hash)
- `packaging/nuitka-common-args.txt`: shared cross-platform Nuitka flags
- `packaging/nuitka-exclusions.txt`: single module exclusion list (`--nofollow-import-to`) read by Linux and Windows builds
- `packaging/required-resources.txt`: non-model resource files verified before and after packaging
- `packaging/linux/common.sh` and `packaging/windows/common.ps1`: shared build helpers used by both local and CI entrypoints
- `build.sh`: local Linux standalone build script (calls `packaging/linux/common.sh`)
- `build_and_run.ps1`: local Windows install/build/run script (calls `packaging/windows/common.ps1`)
- `.github/workflows/build.yml`: unified Windows and Linux CI build and gated release workflow (`test` -> `build-windows` / `build-linux` -> `publish`)
- `.github/workflows/scripts/`: shared cross-platform CI helpers (`inspect_archive.py`, `upload_hf_release.py`, `create_draft_release.py`) plus OS-specific runner scripts in `windows/` and `linux/`

### a note on uv
Create virtual environments with regular `python -m venv` (not `uv venv`) because Nuitka works most reliably with standard Python venvs, then use `uv pip sync` to install and keep dependencies in sync. Install `uv` from https://docs.astral.sh/uv/getting-started/installation/.

## project structure

### app/
- `controller/`: business logic for jobs and exports
- `models/`: database models (jobs, settings)
- `modules/`: text recognition pipeline components
  - `kosmos.py`: kosmos-2.5 multimodal model
  - `trocr.py`: TrOCR handwriting recognition model
  - `churro3b.py`: Churro3B whole-page handwriting recognition model
  - `yolo_segmentation.py`: YOLO-based line and region detection
  - `preprocessing.py`: image preprocessing and stroke enhancement
  - `postprocessing.py`: text postprocessing and spell checking. bounding box fixups
- `utils/`: helper utilities (resource path resolution)
- `views/`: PySide6 UI components
  - `home_view.py`: main landing page
  - `job_control_view.py`: job queue and execution view
  - `review.py`: results review and correction interface
  - `settings_view.py`: app settings configuration
  - `export_dialog.py`: export format selection
  - `preview_widget.py`: image preview component

### scripts/
development and debugging utilities:
- `block-imports.py`: runs python scripts with blocked module imports for dependency testing (defaults to `packaging/nuitka-exclusions.txt`)
- `fetch_models.py`: downloads pretrained model weights from Hugging Face
- `seed_jobs.py`: seeds `jobs.db` (and optional v2 result JSONs + integrity sidecars) for UI development
- `audit_broken_jobs.py`, `reset_jobs_with_final_truncation.py`, `summarize_integrity_manifest.py`, `migrate_job_schema_v1_to_v2.py`: offline job maintenance and audit tools
- `check_ocr_resources.py`, `smoke_kosmos_synth.py`, `smoke_kosmos_truncation_recovery.py`: manual OCR diagnostics and smoke probes

### resources/
- `models/`: pretrained model weights
  - `kosmos-2.5/`: layout detection model
  - `trocr/`: handwriting recognition model
  - `yolo/`: line and region segmentation models
- `words/`: spell check wordlist pickles (DE, EN, NL)
- `branding/`: application icons and splash screen
- `sfx/`: notification sound effects
- `TEST_HTR/`: sample test images for development

## running
- development: `python textum.py` (linux) or `.\build_and_run.ps1 -Run` (windows)
- production: run the compiled executable from `dist/textum.dist/`

## notes
- multiple instances running at the same time are untested, you may lose all data!
- if building on linux and you get "no space left on device" errors, your tmpfs partition might be too small. nuitka uses /tmp extensively during compilation.
- if building on windows and you get errors like `...\AppData\Local\Temp\1` file not found etc., this might be due to windows defender deleting the assembly files produced by Scons during build
