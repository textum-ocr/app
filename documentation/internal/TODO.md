# Integration TODOs

Updated 2026-12-01. Outstanding follow-ups, not evidence that checks passed.
The completed implementation sequence is recorded in the
[integration inventory](richard-wilhelm-integration.md). This document
tracks remaining open verification gates and benchmark/revisit decisions.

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

- [ ] **Subprocess OCR workers for instant Stop-job termination.**
  OCR jobs currently run in in-process `QThread` workers (`JobWorker`).
  Cooperative per-token `StoppingCriteria` cancels `model.generate()` quickly
  once decoding begins, and app exit enforces a 3-second grace period before
  `os._exit(0)`. However, clicking **Stop** on a running job cannot safely
  force-kill an in-process Python/PyTorch thread if it is blocked inside a long
  native call such as `from_pretrained()` or CPU vision prefill. Moving OCR
  execution into a dedicated worker subprocess (with a Nuitka-compatible worker
  entrypoint and lightweight IPC for status/fallback notices) would allow
  **Stop** to wait for a short grace period and then terminate the child process
  cleanly without affecting the GUI process.
