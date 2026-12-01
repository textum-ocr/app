# Integration TODOs

Updated 2026-12-01. Outstanding follow-ups, not evidence that checks passed.
The completed implementation sequence is recorded in the
[integration inventory](richard-wilhelm-integration.md). This document
tracks remaining open verification gates and benchmark/revisit decisions.

## High-priority release gates

- [ ] **TrOCR — verify whether the earlier model-publication TODO is resolved.**
  The existing ignored `CODE_REVIEW/TODO.md` says to make
  `textum-org/trocr-diaries-poc` public. Check current visibility and whether
  ordinary unauthenticated users can fetch it via Model Hub before arranging
  any change.

- [ ] **R-24 — run resource/external-input diagnostics with real models/hardware.**
  `scripts/check_ocr_resources.py` is implemented, and actual macOS CPU
  preflight was checked without loading models. CUDA fit/query decisions in
  automated tests use mocked hardware and inference contract tests mock local
  models. Run supported NVIDIA/Windows/Linux cases and explicitly supplied
  documents for Kosmos/TrOCR/Churro/YOLO, and review boxes/text and
  faint-stroke comparisons. Preserve source inputs, protect sensitive output
  artifacts, and record actual versions/devices/results. Nonempty output or a
  comparison image is not proof of transcription/detection quality or an
  unlimited-image-size guarantee.

- [ ] **R-23 — run both generated-input Kosmos smoke CLIs with real local weights.**
  The scripts are implemented, and automated contract tests mock OCR rather
  than proving real inference. Follow the README manual commands in supported
  CPU/CUDA environments, retain summaries, and record versions/devices/timings.
  A dense run that does not reproduce truncation exits 2 (inconclusive), not a
  pass. Default recovery comparison requires full transcription, and explicitly
  selected Markdown summary/partial output must remain labeled and must not be
  counted as full-transcription parity.

- [ ] **Real-model OCR parity.** Run representative image/folder/PDF documents
  through Kosmos, TrOCR, YOLO, and Churro. Check normal, split/rotated, blank,
  long/truncated, and repeated-region pages, along with text, boxes, language
  processing, edits/Done state, save/reload, and exports. Tiny models,
  synthetic processors, and mocks do not establish pretrained OCR quality.

- [ ] **Actual Windows/CUDA lifecycle and recovery.** Validate supported GPU,
  insufficient VRAM/OOM, poisoned-context CPU continuation/restart notice,
  failed CPU retry, cancellation, queue admission, and review rerun admission.
  Check Windows restart deletion/file locks, completion/shutdown, and native UI
  responsiveness. Record hardware, environment, and results rather than
  inferring them from macOS CPU/offscreen tests.

## Lower-priority revisits and cleanup

- [ ] **R-19 — benchmark the always-on `CUDA_LAUNCH_BLOCKING=1` default.**
  Implemented under `Semantic-ID: R-19`. Retaining the synchronous default
  improves error attribution but reduces CPU/GPU overlap and may slow OCR.
  Benchmark representative CUDA workloads in fresh blocking-on/off processes
  (throughput, responsiveness, and error attribution) and consider making it
  opt-in diagnostics. `CUDA_DEVICE_ORDER=PCI_BUS_ID` is also a default only.
  Startup-order/override tests are not real CUDA performance/error-reporting
  evidence. Allocator tuning stays default-off under the separate W-06
  decision. See the
  [accepted trade-off](richard-wilhelm-integration.md#decisions-and-adaptations).

- [ ] **W-06 — revisit optional expandable-segments tuning after benchmarking.**
  Tracked under `Semantic-ID: W-06`. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
  stays off by default and explicit user allocator settings are preserved.
  Benchmark supported Linux CUDA builds with representative varying-page
  workloads (OOM rate, allocated/reserved memory, and elapsed time) in fresh
  on/off processes. Verify build/platform support before considering a default
  change, as standard PyTorch 2.8 Windows builds do not implement this feature.
  This is independent of working CPU recovery and cannot fix insufficient VRAM
  or CUDA poisoning. See the
  [integration decisions](richard-wilhelm-integration.md#decisions-and-adaptations).

- [ ] **R-13 — revisit the optional Markdown fallback's summary prompt.**
  Commit: `dfe59a1` (`Semantic-ID: R-13`). The prompt explicitly asks for a
  concise summary rather than every word of the document. Evaluate with
  representative real documents whether summary recovery is appropriate for OCR
  or should instead attempt full transcription. Keep fallback opt-in, disabled
  by default, and clearly labeled, without relaxing full-result enforcement or
  changing defaults without a decision. See the
  [accepted behavior](richard-wilhelm-integration.md#decisions-and-adaptations).

- [ ] **Optional baseline debug-script cleanup — do not restore old fixtures.**
  Unchanged `scripts/debug_htr.py` still hardcodes historical user/document
  paths and `resources/TEST_HTR`. Modernize explicit input handling or remove
  it if no longer needed, as the newer manual tools already accept
  selected/generated inputs. No old JPEGs were restored by the integration.
