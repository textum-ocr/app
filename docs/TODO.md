# Integration TODOs

Updated 2026-10-17. Outstanding follow-ups, not evidence that checks passed.
The completed implementation sequence is recorded in the
[integration inventory](richard-wilhelm-integration.md). This document
collects revisit decisions, model-hosting work and verification/release gates.

## Existing `[REVISIT]` commits

- [ ] **R-19 — benchmark the always-on `CUDA_LAUNCH_BLOCKING=1` default.**
  Implemented; locate the owning `[REVISIT]` commit via `Semantic-ID: R-19`.
  User approved retaining Richard's synchronous default for now, preserving
  explicit overrides. It improves error attribution but reduces CPU/GPU
  overlap and may slow OCR. Benchmark representative CUDA workloads in fresh
  blocking-on/off processes: throughput, responsiveness and error attribution;
  consider making it opt-in diagnostics. `CUDA_DEVICE_ORDER=PCI_BUS_ID` is
  also a default only. Startup-order/override tests are not real CUDA
  performance/error-reporting evidence; those checks remain unrun. Allocator
  tuning stays default-off under the separate W-06 decision. See the
  [accepted trade-off](richard-wilhelm-integration.md#decisions-and-adaptations).

- [ ] **W-06 — revisit optional expandable-segments tuning after benchmarking.**
  Locate the owning `[REVISIT]` commit via `Semantic-ID: W-06` in its body.
  User decision: leave `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` off
  by default; do not replace explicit user allocator settings. Wilhelm's
  attempted global default is deliberately not restored. Benchmark supported
  Linux CUDA builds with representative varying-page workloads: OOM rate,
  allocated/reserved memory and elapsed time, in fresh on/off processes.
  Verify build/platform support before considering a default change; standard
  PyTorch 2.8 Windows builds do not implement this feature. This is independent
  of working CPU recovery and cannot fix insufficient VRAM or CUDA poisoning.
  See the [integration decisions](richard-wilhelm-integration.md#decisions-and-adaptations).

- [ ] **R-13 — revisit the optional Markdown fallback's summary prompt.**
  Commit: `dfe59a1` (`Semantic-ID: R-13`). Richard's prompt explicitly asks
  for a concise summary rather than every word of the document. Evaluate with
  representative real documents whether summary recovery is appropriate for
  OCR or should instead attempt full transcription. Keep fallback opt-in,
  disabled by default and clearly labeled; do not relax full-result enforcement
  or change defaults without a decision. See the
  [accepted behavior](richard-wilhelm-integration.md#decisions-and-adaptations).

- [ ] **W-03 — confirm Churro weight provenance and redistribution license.**
  Locate the owning commit via `Semantic-ID: W-03`.
  Ask Wilhelm for the original model URL, upstream/base model attribution and
  license terms for `textum-org/churro3b` at revision
  `2e9b52d8d8456f86f7b431e54e9a4f873d1ab773`. The inspected upload has no
  README, LICENSE file or license metadata. Do not infer a weight license from
  the Qwen architecture or Transformers source-code license. Verify permission
  and required notices, then update `NOTICES.md` before distributing a bundle
  containing these weights. User approved deferring this check as a TODO;
  this is not confirmation of redistribution rights.

## Hugging Face uploads and notices

- [ ] **Churro — complete the `textum-org/churro3b` upload documentation.**
  After provenance/license confirmation above, arrange a model card with
  original/base model attribution, verified license information, intended use,
  checkpoint revision and loading instructions. Include applicable license/
  notice files. Do not publish a guessed license. If the upload changes,
  deliberately review/update `CHURRO_REVISION` in `scripts/fetch_models.py`
  and repeat offline-delivery checks; the existing pin will not automatically
  receive newly uploaded documentation. No hosting change has been made.

- [ ] **TrOCR — verify whether the earlier model-publication TODO is resolved.**
  The existing ignored `CODE_REVIEW/TODO.md` says to make
  `textum-org/trocr-diaries-poc` public. Check current visibility and whether
  ordinary unauthenticated users can fetch it before arranging any change.
  This historical note is not evidence that it is still private, or approval
  to change repository visibility.

- [ ] **Refresh `NOTICES.md` against the actual shipped resources/dependencies.**
  Include verified Churro attribution/license once established and retain the
  license-report workflow. Check the existing Wortschatz `.pkl` resource
  references against the refactored plaintext dictionaries; fix stale notice
  paths rather than restoring pickle files. Review notices for the W-02
  dependency upgrades against the final packaged environment.

## Outstanding verification and delivery gates

- [x] **P-02 — scoped local history/file/security-preservation audit recorded.**
  Reviewed local main `2a3ae6f` through the original implementation tip;
  the audit and its detailed file manifest are available in Git history. The
  current ID/commit mapping is in the integration inventory.
  Fresh repaired-overlay suite: 573 passing cases. This is NOT a completed
  real-document, comprehensive security, CUDA/Windows/build or license audit.

- [ ] **Reproduce validation in a deliberately selected current environment.**
  The old temporary candidate overlay lost files/metadata and its first fresh
  audit run failed with 16 import/setup errors. A new separate constrained
  overlay passed; `.venv-macos` itself remains the baseline. Check actual
  imports/versions against requirements before manual runs, preserve setup
  commands and don't assume temporary directories/caches will survive.

- [ ] **Optional baseline debug-script cleanup — do not restore old fixtures.**
  Unchanged `scripts/debug_htr.py` still hardcodes historical user/document
  paths and `resources/TEST_HTR`. Modernize explicit input handling if that
  old standalone script is needed; the new manual tools already accept
  selected/generated inputs. No old JPEGs were restored by the integration.

- [ ] **R-24 — run resource/external-input diagnostics with real models/hardware.**
  `scripts/check_ocr_resources.py` is implemented; actual macOS CPU preflight
  was checked without loading models. CUDA fit/query decisions in automated
  tests use mocked hardware and inference contract tests mock local models.
  Run supported NVIDIA/Windows/Linux cases and explicitly supplied documents
  for Kosmos/TrOCR/Churro/YOLO; review boxes/text and faint-stroke comparisons.
  Preserve source inputs, protect sensitive output artifacts and record actual
  versions/devices/results. Nonempty output or a comparison image is not proof
  of transcription/detection quality or an unlimited-image-size guarantee.

- [ ] **R-23 — run both generated-input Kosmos smoke CLIs with real local weights.**
  The scripts are implemented; automated contract tests mock OCR and are not
  inference evidence. Follow the README manual commands in supported CPU/CUDA
  environments, retain summaries and record versions/devices/timings. A dense
  run that does not reproduce truncation exits 2 (inconclusive), not a pass.
  Default recovery comparison requires full transcription; explicitly selected
  Markdown summary/partial output must remain labeled and must not be counted
  as full-transcription parity. No real-model run was performed during R-23.

- [ ] **Real-model OCR parity.** Run representative image/folder/PDF documents
  through Kosmos, TrOCR, YOLO and Churro. Check normal,
  split/rotated, blank, long/truncated and repeated-region pages; text, boxes,
  language processing, edits/Done state, save/reload and exports. Tiny models,
  synthetic processors and mocks do not establish pretrained OCR quality.

- [ ] **Actual Windows/CUDA lifecycle and recovery.** Validate supported GPU,
  insufficient VRAM/OOM, poisoned-context CPU continuation/restart notice,
  failed CPU retry, cancellation, queue admission and review rerun admission.
  Check Windows restart deletion/file locks, completion/shutdown and native UI
  responsiveness. Record hardware, environment and results; do not infer these
  results from macOS CPU/offscreen tests.

- [ ] **Native builds and packaged offline delivery.** Run the Linux and
  Windows builds in their supported environments, including PowerShell/Nuitka
  execution. Verify model/tokenizer/processor resources load without network or
  a warm Hugging Face cache and missing resources fail clearly. The W-03
  build-contract tests and synthetic offline processor probe are not actual
  packaged/pretrained-model checks. Shipping Churro weights still requires
  resolution of the license TODO.

- [ ] **Triage persistent test/runtime warnings.** Investigate recorded
  dependency deprecations, Qt/font messages and shutdown garbage-collection
  warnings in the intended runtime, separating baseline warnings from port
  regressions. Do not treat a passing suite as proof these are harmless.

- [ ] **Remaining sign-off and explicitly authorized integration workflow.**
  P-02's scoped local audit is recorded, but the real-model/platform/license
  gates above remain open. Human-review the changes and the documented R-15
  wording-follow-up exception (`4f061bf` + `bc476d4`); do not silently rewrite
  it. Before eventual integration, refresh main, obtain scoped permission for
  any needed rebase/history cleanup, compare `git range-diff`, rerun affected
  checks and use the reviewed fast-forward workflow. No rebase, merge, push
  or source-branch rewrite was performed as part of P-02.
