# Richard–Wilhelm port: behavior decisions and source context

## P-02 audit handoff and remaining decisions, 2026-10-17

All previously approved product decisions are implemented, not newly inferred: Churro missing-key default, sticky CPU after poisoned CUDA with restart notice, discard-on-restart, opt-in labeled Markdown summary, GPU-admitted review reprocessing, default-off allocator optimization and temporary synchronous CUDA startup default. Their real-platform/quality evidence and four revisit evaluations remain open in [TODO](TODO.md); implementation is not approval to ship unverified model weights.

The [final local audit](richard-wilhelm-integration-plan.md#p-02-final-history-and-preservation-audit-2026-10-17) records exact commits, unchanged resources/TXT/DB/export invariants, a fresh 573-test constrained-stack pass and the repaired temporary-environment failure. R-15 has a documented user-requested wording follow-up; deciding whether to keep or combine it belongs to a separately authorized history review, not an automatic squash. No rebase/merge/push or colleague-branch changes occurred. Remote freshness, licensing, model/Windows/CUDA/native-build checks remain unverified. Any future clarifying question must wait for the user's response rather than treating a timeout as agreement.

## R-19 implementation and verification, 2026-10-16

Ported only the approved startup environment defaults from Richard's `b4ab04335f1491965d6d1e659270d3667c22e7eb`: `CUDA_LAUNCH_BLOCKING=1` and `CUDA_DEVICE_ORDER=PCI_BUS_ID`, both via `setdefault` in `textum.py` before the first third-party import (Ultralytics, which can import PyTorch). Explicit values, including empty strings, are preserved; missing keys default independently. No platform-based branch, direct CUDA call, logging/debug/rotation/shutdown change, old cleanup import, helper/config/schema/dependency or resource restoration. Allocator tuning remains default-off under the separate W-06 decision and explicit allocator values are untouched.

**Required revisit notice:** retain the synchronous default for now per user decision, but revisit always-on `CUDA_LAUNCH_BLOCKING=1`: clearer GPU error attribution costs CPU/GPU overlap and may slow OCR. Benchmark representative workloads with blocking on/off in fresh processes and consider opt-in diagnostics. This is not OOM/poison recovery, debug logging or proven performance improvement. Owning commit must start `[REVISIT] `, carry `Semantic-ID: R-19` and include this follow-up in its body; the existing [TODO](TODO.md) is moved from planned to implemented-revisit, still unchecked. No actual CUDA performance/error-reporting experiment is claimed.

The approved `tests/test_cuda_startup.py` executes the REAL entry-point code in isolated child environments and intercepts the first non-stdlib import before it runs. Verify defaults/order, both overrides, independent missing keys, explicit empty values, allocator absence/preservation, existing JIT/offline defaults/overrides and unchanged parent environment. No GUI/Ultralytics/PyTorch/model initialization, installed settings/jobs or persistent launcher changes. R-22 is `6009fe2`; next is P-02, the final semantic/history/security audit and documentation of remaining platform gates, NOT an automatic merge/rebase or claim of full hardware parity. R-25 remains excluded.

Verification: all 573 candidate-stack unittest cases pass (565 prior + eight startup contracts); all eight focused startup cases pass on the unchanged baseline environment. Child-process probes stop before the first third-party import and confirm no PyTorch/Qt initialization, default/override/empty-value ordering, preserved existing offline/JIT behavior, default-off/explicit allocator behavior and unchanged parent environment. All 61 Python ASTs and whitespace checks pass. No app launch, installed settings/jobs, model inference, real CUDA synchronization/error attribution/throughput or native packaging is claimed. Existing SWIG/dependency/shutdown warnings remain. Logs: `/tmp/textum-r19-focused.log`, `/tmp/textum-r19-suite.log`.

## R-22 implementation and verification, 2026-10-16

Ported exactly Richard's eight `d8f33a2190ac01724a1ad2f6287c97b015002da1` model-format rules into the existing empty `.gitattributes`: onnx, pb, h5, safetensors, pt, pth, bin, ckpt, each with `filter=lfs diff=lfs merge=lfs -text`. No weight/config/fixture files, new source filenames, Git LFS hooks/filter installation, unignore operation, renormalization, history rewrite, upload or download. Existing `resources/models/` ignore and external Hugging Face fetch remain unchanged; ordinary setup has no new required LFS object checkout. Deliberately committing matching formats would separately require configured LFS and reviewed storage/licensing, not inferred permission here.

Existing `tests/test_model_delivery.py` now exercises Git itself in disposable repositories, with external Git config/attributes isolated: all eight rules resolve on root/nested/space-containing paths; code/plaintext/config/image/pickle paths remain unaffected; all four external download destinations remain ignored; the real index has no tracked model-directory contents. No LFS executable/network or actual model binaries are needed for these attribute-resolution checks. They do not establish native Windows or end-to-end LFS storage/transfer behavior. Only `.gitattributes`, existing model-delivery tests, README and five integration docs change. R-24 is `8edbfd3`; locate this commit with `Semantic-ID: R-22`. Next: R-19, the approved startup CUDA diagnostic defaults with required `[REVISIT]` notice. R-25 remains excluded.

Verification: all 565 candidate-stack unittest cases pass (562 prior + three Git-attribute contracts); all seven focused model-delivery tests pass on the unchanged baseline environment. Git resolves all eight formats correctly on 24 synthetic root/nested/space-containing paths; nonmodel paths remain unspecified and external-model destinations ignored. Direct read-only worktree attribute checks and tracked-model absence agree. All 60 Python ASTs and whitespace checks pass. No model files/downloads, LFS filters/hooks, history/index renormalization, application/runtime/dependency or installed-data changes. Native Windows and end-to-end LFS transfer are not validated; existing SWIG/dependency/shutdown warnings remain. Logs: `/tmp/textum-r22-focused.log`, `/tmp/textum-r22-suite.log`.

## R-24 implementation and verification, 2026-10-16

Ported the useful `2233f3c723724d007d80ba126da98ee4f7b5e958` resource-test scenarios into manifest-approved `scripts/check_ocr_resources.py` and existing `tests/test_ocr_smoke_tools.py`. Default CLI calls the CURRENT per-load policy for all four model families, prints selected device/reason/heuristic required bytes and source RGB-fp32 arithmetic for 512/2048/3500/4096-square inputs WITHOUT allocating large tensors. CPU-only/insufficient-memory fallback is normal; query failures, latched poison, invalid decisions and an unmet explicit CUDA requirement fail. This is preflight, not actual allocation/inference proof. No old singleton/input-estimator application API, substring-only checks, unconditional success, hardware-fit promises or removal of main's PDF render budget.

Explicit `--run-model --engine NAME` supports current Kosmos/TrOCR/Churro/YOLO image entry points with a generated input or explicit read-only external image. OCR requires one nonempty valid v2 page, excludes error/skip/summary/partial output and persists new v2 result/sidecar/count artifacts. YOLO requires nonempty valid crops/boxes. Reuses R-23's adapter with an engine-name parameter (Kosmos default unchanged). Existing per-engine resource/load/retry, callback, fault-fence, preprocessing and enhancement-routing tests already cover useful source unit scenarios; do not re-add old API-presence tests or historical JPEGs.

The source stroke-enhancement visual comparison is retained as optional `--enhancement-comparison` in this single approved CLI, not restored as an obsolete test script. Save original/enhanced/side-by-side PNGs in a NEW retained temporary/explicit directory; validate output shape/type and propagate write errors without claiming improved detection. Inference/configuration stays in that new artifact directory; controlled offline/screening flags restore afterward. Explicit external inputs are never modified, but OCR/comparison artifacts can be sensitive. Source limited-size tensor arithmetic does not certify arbitrary-image support, pretrained accuracy or peak VRAM.

An initial focused import attempted an Ultralytics settings write outside temporary storage; the sandbox blocked it. Corrected BOTH CLI and test isolation to use an existing artifact-local `YOLO_CONFIG_DIR` before import; subsequent focused run creates configuration only inside the temporary fixture. No installed Textum jobs/settings were scanned/changed; no weights, JPEG fixtures, pickle/old schemas, new dependencies or production OCR/resource policy changes. Real pretrained/CUDA/Windows/quality tests remain open in [TODO.md](TODO.md). R-23 is `6fbf0b1`; locate this commit with `Semantic-ID: R-24`. R-25 stays excluded; next implementation is R-22, model-format LFS attributes.

Verification: all 562 candidate-stack unittest cases pass (545 prior + 17 resource-tool cases); all 43 focused smoke/resource contracts pass in the candidate environment. Real current-policy CPU/no-memory-query, supported-CUDA fit boundary/insufficiency with mocked hardware, query failure/poison fences, arithmetic/no-large-allocation, invalid decisions, argument/no-model gates, actual generated-image enhancement/comparison dimensions, invalid outputs/write failures, read-only explicit source input, local/offline restoration, all three mocked OCR routes with v2/sidecars and YOLO nonempty box/crop checks pass. A direct unchanged-baseline macOS CLI preflight selected CPU for TrOCR with no CUDA available, no inference/artifact/settings work. All 60 Python ASTs, standalone CLI help and whitespace checks pass. Pretrained inference remains mocked/unrun, and native Windows/CUDA/quality gates remain in TODO; existing SWIG/dependency/shutdown warnings persist. Logs: `/tmp/textum-r24-focused.log`, `/tmp/textum-r24-suite.log`.

## R-23 implementation and verification, 2026-10-16

Ported Richard's `2233f3c723724d007d80ba126da98ee4f7b5e958` generated-image and dense-PDF smoke probes as the two manifest-approved `scripts/smoke_kosmos_*.py` CLIs, with contracts in the approved `tests/test_ocr_smoke_tools.py`. Local inference requires explicit `--run-model`; imports/help and automatic tests never run pretrained OCR. Generated PNG/PDF inputs, successful schema-v2 results/integrity sidecars and count/comparison reports stay in a new retained OS temporary directory or explicit NEW output directory. No installed settings/jobs are read/changed, existing probe directories overwritten, model downloads or committed image/model/pickle assets. Input fonts are portable/sized with an explicit local-font option; generated PDFs retain correct A4-like physical size rather than an accidental oversized 72-DPI page.

Uses current Kosmos API signatures and the same ordinary-page diagnostic defaults as JobWorker, preserves explicit maps/raw annotations/recovery metadata, validates wrapped v2 output and rejects cancellation/wrong count, duplicate IDs, active errors, skipped/empty/malformed pages. The simple probe also requires the generated reference phrase, not just any successful return. Off/on comparison explicitly sets recovery `0`/`1` rather than unsetting a default-on switch, disables screening/preflight skips and forces local-only/offline model loading. Default is full transcription with Markdown fallback off; `--allow-md-summary` explicitly enables the source optional summary/partial path only on recovery-on, reporting those counts as NOT full transcription. Controlled process-global environment keys restore on success/failure; CLIs are separate manual processes, not a concurrent in-app API. No production inference budget/engine code is patched.

Recovery comparison exits 0 only for an app-classified truncation failure (including wrapped causes) with recovery off, valid expected page coverage with recovery on and recorded successful tiling/summary recovery evidence. Exit 2 means truncation was not reproduced (inconclusive, NOT success) or invalid arguments; exit 1 covers failures. Both attempts/conclusion are retained; the simple probe returns nonzero for OCR/reference failures. This intentionally replaces source's unconditional success, obsolete arguments/schema and ineffective off toggle without claiming model parity. Actual pretrained CPU/CUDA runs, output quality/completeness and timing remain UNTESTED; the new explicit manual verification gate is in [TODO.md](TODO.md). R-17c is `08e1b0c`; locate this commit with `Semantic-ID: R-23`. Next: R-24, generated-input/resource diagnostics.

Verification: all 545 candidate-stack unittest cases pass (519 prior + 26 smoke-tool contracts); all 26 focused cases pass on the unchanged baseline environment. Tests generate actual PNGs/two-page PDFs and verify physical dimensions/nonblank input, portable fallback fonts, NEW-directory protection, no-model import/help/acknowledgement, environment restoration/offline/exact off-on flags, plain-engine defaults and current API signatures, v2 results/sidecars/maps, wrong counts/duplicates/skips/empty/errors/summaries/partials, required reference phrase, wrapped truncation/cause cycles, recovery evidence and nonzero failure/inconclusive reports. OCR is mocked in these contracts; no actual pretrained smoke inference, installed data mutation, model/fixture downloads or production OCR/dependency/schema changes. All 59 Python ASTs, both CLI help and whitespace checks pass. Prior dependency/SWIG/shutdown warnings remain. Logs: `/tmp/textum-r23-focused.log`, `/tmp/textum-r23-verified-suite.log`. Manual pretrained/platform gates remain unchecked in TODO.

## R-17c implementation and verification, 2026-10-16

Ported Richard's `2233f3c723724d007d80ba126da98ee4f7b5e958` summary as `scripts/summarize_integrity_manifest.py`. Normal mode reads only direct `jobs/*.integrity.json` sidecars in the explicit or existing-settings data root; no DB/log requirement, OCR result/image open/stat/hash, writes or GUI/OCR imports. Current v1 and recognized unversioned source metadata are supported without migration. Validate consumed IDs/types/count relationships and distinguish legacy unknown-zero from current known-zero expected pages. Invalid records are counted with bounded escaped IDs rather than silently certified; linked/non-regular sidecars/jobs directories and detected changes during a sidecar read fail explicitly.

Preserves source counters, the first 50 non-full-ok IDs and the exact `jobs_full_ok` predicate: matched page counts and no error/Markdown fallback/truncation. Tiling alone does not fail that metric; current duplicate-ID/fewer-generated flags have separate counters, not a silent redefinition of the source metric. Output contains counts/IDs only, never input paths, OCR or arbitrary sidecar fields. `metadata_only_unverified True` explicitly means no result digest/freshness/provenance or transcription-quality verification; stale metadata and later edits cannot be inferred. Malformed records are not treated as healthy, and zero flags is not certification.

`--flagged-only` reuses R-17b's scoped/rotated parser and existing read-only DB IDs in the SAME selected root, correcting the source custom-root bug. Only final Markdown truncation qualifies, independent of the reset CLI's optional-summary environment switch; ambiguity/incomplete/missing-attempt exclusions remain R-17b's. Missing filter prerequisites are operational failures, not silent empty success. Source exit codes remain 0 summary generated and 2 no valid matching records; operational/safety failures return 1, argparse errors 2. New file is exactly the approved script; remaining changes are existing diagnostics tests, README and five integration docs. No installed jobs/settings scanned or changed, model/assets/pickle restoration, schema/dependency or OCR runtime changes. Native Windows/live maintenance remains unverified. R-17b is `804837d`; locate this commit with `Semantic-ID: R-17c`. Next: R-23, generated-input Kosmos smoke probes.

Verification: all 519 candidate-stack unittest cases pass (495 prior + 24 summary cases); all 85 focused diagnostic cases pass on the unchanged baseline venv. Temporary-data tests cover actual current-builder and source metadata, source counters/full-ok semantics, extra flags, zero/unknown/mismatched counts, invalid shapes/IDs/versions/booleans, missing records/DB/logs, read-only/no-result-open-or-stat contracts, stale metadata, sensitive-output suppression/escaped and bounded IDs, linked paths, unreadable/changed sidecars, selected-root rotated-log filtering, summary exclusion despite reset env override and prefix collisions with sidecarless jobs. All 56 Python ASTs, standalone CLI help and whitespace checks pass. Existing SWIG/dependency/shutdown warnings remain; no real Windows/live-maintenance claim. Logs: `/tmp/textum-r17c-focused.log`, `/tmp/textum-r17c-final-suite.log`.

## R-17b implementation and verification, 2026-10-16

Ported Richard's `2233f3c723724d007d80ba126da98ee4f7b5e958` metadata-only reset as `scripts/reset_jobs_with_final_truncation.py`. It reuses the existing read-only settings/data-root/SQLite helpers without constructing Settings/JobDB or creating schema. It reads only DB metadata and regular `log.txt`/`log.txt.N` files, oldest first across rotation boundaries; no OCR JSON, sidecar or image is opened. Default preview/`--dry-run` shows IDs/counts only. Final Markdown truncation flags completed pages; `--include-md-fallback` also flags nontruncated summaries, preserving the default-off source environment switch and an explicit negative override.

Current logs use unique eight-character DB prefixes, matching full IDs in page-start paths and job-start/page-finish pairs. Interleaved scoped jobs/pages remain independent. Serial legacy full-ID jobs and matching page-start/done markers are supported; overlapping unscoped work is excluded, including unknown/deleted jobs. Missing attempt starts, incomplete/rejected pages, ambiguous prefixes and review-only OCR outside active job runs cannot trigger resets. A new identifiable job attempt supersedes prior warnings, and clean page retries replace prior page flags. Log evidence remains heuristic: retained logs cannot establish current OCR contents or later manual edits, and zero findings is not an integrity guarantee. Unattributed event counts are reported.

Apply requires exact repeatable full IDs, current findings and `--app-closed` acknowledgement. Under SQLite BEGIN IMMEDIATE, any running job, changed ID set/selected rows/log snapshot or unexpected DB trigger blocks the operation. Only selected rows become pending with cleared start/end/error/result-path fields. No files are moved/deleted, no OCR is launched; the next normal worker run discards previous results/edits under the already-approved R-09 behavior. Tests touch temporary data only, never installed jobs. Native Windows locking/junction and live maintenance remain unverified. New files are limited to the manifest-approved script; other changes are existing diagnostic tests, README and these five integration docs. No new schema/dependency/OCR runtime code, old assets or pickle support. R-17a is `b21b968`; locate this commit with `Semantic-ID: R-17b`. Next: R-17c, integrity-sidecar summary.

Verification: all 495 candidate-stack unittest cases pass (464 prior + 31 reset-tool cases). All 61 focused diagnostic cases pass on the unchanged baseline environment. Tests cover read-only/default and explicit apply, exact selection/argument guards, current/interleaved/legacy/rotated logs, ambiguous/mismatched/invalid IDs, unknown overlapping jobs, incomplete/rejected/retried/cancelled pages, later clean attempts, review-only exclusion, summary environment/CLI overrides, no result-file access, running jobs, changed logs/rows/ID set and transactional rollback. All 55 Python ASTs, standalone CLI help and whitespace checks pass. Prior dependency/SWIG/shutdown warnings persist. Logs: `/tmp/textum-r17b-focused.log`, `/tmp/textum-r17b-final-suite.log`. No hardware/native Windows/live-maintenance claim.

## R-17a implementation and verification, 2026-10-16

Ported Richard's May `b4ab04335f1491965d6d1e659270d3667c22e7eb` audit capability as `scripts/audit_broken_jobs.py`, not its unsafe path/deletion defaults. The CLI opens an existing SQLite DB read-only for audit, reads existing platform settings without constructing Settings/JobDB or creating directories/schema, supports explicit `--data-root` and repeatable `--job-id`, and writes reports only with explicit `--report` to a new non-artifact/non-settings file. It detects unreadable JSON, invalid v2 structures/maps, active page errors and the source's five text-error signatures. Text matches are labeled heuristics with bounded previews; legitimate OCR may contain those phrases. Recognized legacy `text` payloads are inspected only, not migrated or restored in the app. Recovered diagnostics do not count as active errors. Missing/unrecorded results remain skipped, as in the source.

Apply requires `--apply --app-closed --job-id ID`; IDs without current findings, any running DB row, redirected DB/artifact/quarantine paths, unsafe IDs/types, source overlap and changed selected rows/artifacts are refused. It validates the whole selection under SQLite BEGIN IMMEDIATE, stages canonical JSON/sidecar/images by same-filesystem rename into unique quarantine, then commits selected DB changes. Quarantine defaults to error status; explicit `--requeue` sets pending without launching OCR. Explicit `--purge` permanently deletes staging after DB commit. Pre-commit failures attempt file/DB rollback without overwriting originals; post-commit purge failure reports the remaining staging location and leaves committed DB changes. This is not a cross-resource atomic transaction or protection against arbitrary concurrent filesystem replacement: close Textum first; `--app-closed` is an acknowledgement, not process detection.

All 464 candidate-stack unittest cases pass (434 prior + 30 new diagnostic cases); all 30 focused cases also pass on the unchanged baseline venv. Tests use temporary SQLite/source/generated-artifact files only and cover source/legacy/v2 detection, recovery-history exclusion, read-only defaults, explicit reports/argument/scope checks, platform-root lookup, canonical paths/symlinks/all-recorded-input preservation, changed rows/artifacts, quarantine/sidecar/images, purge/requeue, running jobs, move/commit rollback and purge-failure recovery. AST/whitespace and standalone CLI help pass. No installed settings/jobs were scanned or changed. No GUI/OCR imports, pretrained/fixture downloads, schema/dependency changes or old assets/pickle loaders are introduced. New files are exactly the manifest-proposed script and `tests/test_diagnostic_scripts.py`; remaining edits are README/five integration docs. Terminal previews escape control characters; reports contain OCR previews and must be treated as sensitive. Exit codes preserve source success-on-findings: 0 completed, 1 operational/safety failure, 2 invalid arguments. Real Windows file locking/junction behavior and live native maintenance remain unverified. W-06 is `0be20e2`; locate this commit via `Semantic-ID: R-17a`. Next: R-17b, scoped truncation-log reset.

## W-06 implementation and verification, 2026-10-16

Implemented Wilhelm's `ed67362`, `dce57c8`, `6ba7aad` and duplicate final `3b30b01` retry capability as one semantic change. A CUDA/OOM failure in segmentation, model/processor load, transfer, generation or decode gets one complete fresh CPU page attempt, after leaving the failed exception handler and collecting released objects. CPU segmentation recomputes boxes; original processed image/page identity, raw annotations, line maps and language marking are retained. Remaining pages in that job stay CPU. OOM alone is job-local; poisoned contexts retain process-wide CPU and restart notice. Successful retry records a typed `cpu_retry` event, not an active error. CPU retry failure reports both reasons and prevents a partial job save; ordinary non-CUDA errors and known already-CPU load/recognition failures do not trigger a second attempt. Cancellation/lock wait can abort retry without returning a successful prefix.

Verification: 434 candidate-stack unittest cases pass (412 previous + 21 Churro retry methods + one shared OOM-classification method). Baseline focused Churro suite: 55 cases pass with one existing Transformers-5 tiny-model probe skipped. New tests cover full-pipeline CPU boxes, later-page failures/order, job-local versus sticky CPU behavior, all major failure stages, wrapped/typed/OOM word-order variants, CPU failure/no-third-attempt, already-CPU boundaries, cancellation before/during retry/CPU load-lock wait, scoped CPU notice, actual image/folder/PDF worker success and failed-retry no-save/integrity consumers, and unchanged allocator environment values. Existing cyclic weak-reference poison tests now exercise successful CPU recovery with failed-object release before resegmentation. AST/whitespace pass; no real CUDA or pretrained recovery claim. Logs: `/tmp/textum-w06-final-suite.log`, `/tmp/textum-w06-baseline.log`.

**Approved revisit decision:** do not restore Wilhelm's attempted `expandable_segments:True` environment default. Preserve explicit user allocator settings and document supported-Linux opt-in; benchmark before considering a default. The W-06 commit must start `[REVISIT]` and explain this deliberate source departure in its body, alongside `Semantic-ID: W-06` and source provenance. See the [allocator assessment](richard-wilhelm-decision-context.md#w-06-allocator-assessment-and-user-decision-2026-10-16) and [TODO](TODO.md). R-19's separately approved launch-blocking decision is unchanged.

Changed only existing Churro engine/test, shared CUDA classifier/test, README, TODO and five integration docs. The shared classifier preserves source's CUDA-plus-OOM word-order condition without treating ordinary CPU OOM as CUDA poisoning. No new path, weights/fixtures, installed user data, schema/DB/dependency/old UI/pickle restoration or development-package update. Real pretrained quality/completeness, memory pressure/VRAM release, Windows/CUDA/native UI/Nuitka packaging remain open; prior warnings persist. W-05 is `b756074`; next is R-17a, the v2-aware broken-result audit/quarantine tool.

## W-06 allocator assessment and user decision, 2026-10-16

Wilhelm's `dce57c8`/`3b30b01` adds
`os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")`
without importing `os`. Repairing that import would request a process-wide
allocator change, not CPU retry or a Churro-only setting. His Windows build
script installs torch 2.8.0; the committed code does not establish which local
settings he tested.

PyTorch 2.8 documents expandable segments as experimental/default-off, intended
to reduce fragmentation as allocation sizes vary. It does not add physical
VRAM. [Versioned documentation](https://docs.pytorch.org/docs/2.8/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf).
Its implementation notes slower initial allocation; standard Windows builds
lack the driver-API support flag, so the guard warns and returns false.
[Allocator implementation](https://github.com/pytorch/pytorch/blob/v2.8.0/c10/cuda/CUDACachingAllocator.cpp),
[build flag](https://github.com/pytorch/pytorch/blob/v2.8.0/c10/cuda/CMakeLists.txt#L65-L68),
[support guard](https://github.com/pytorch/pytorch/blob/v2.8.0/c10/cuda/CUDAAllocatorConfig.h#L28-L36).
Linux suitability for varying OCR-page allocations is a hypothesis, not a
Textum benchmark result. It cannot repair a poisoned CUDA context.

**User decision:** leave it off by default; document supported-Linux opt-in,
preserve explicit user settings, and prefix the W-06 commit with `[REVISIT]`.
The body must explain this intentional source departure and link the benchmark
follow-up in [TODO.md](TODO.md). Do not silently defer or enable it in R-19:
R-19's separate accepted launch-blocking default is unchanged. No allocator
environment default or runtime allocator mutation is added by W-06.

## W-05 implementation and verification, 2026-10-16

Implemented Wilhelm's `ed67362c073f1ebdb48de4672d8fe1f410407344` per-page lifetime separately from its CPU-retry changes (W-06). Every processed page now segments first, keeps only detector boxes, then owns a fresh Churro model/processor/prompt. Recognition tensors and model arguments are cleared in the inference helper; the page owner releases references and collects before GPU-only, poison-guarded cache cleanup and the next segmentation. No process-wide stream redirection, GPU-to-CPU model transfer or retry loop is introduced. Cancellation after segmentation/load/prompt/inputs/generation/decode or during lock wait discards the run rather than returning a successful prefix; native inference itself is not interrupted. Prompts/parser/generation options, bfloat16 dtype, page identity/order, raw boxes/maps and editable language marking are unchanged.

All 412 candidate-stack unittest cases pass (400 previous + 12 lifecycle methods). Weak-reference/cyclic-object tests use plain factories, not Mock call histories that retain models: all three input routes release models/processors, generated tensors/views and detector crops before the next page; normal CUDA cleanup observes released references. Tests also cover cancellation at boundaries including final-page decode, partial processor-load and prompt failures, original-error preservation when cache cleanup fails, no post-poison cleanup/query, and stream identity. The baseline development stack passes all 34 focused Churro cases with its one existing Transformers-5 tiny-model probe skipped. Existing actual tiny native Qwen CPU loading/inference, worker persistence/failure, review/Done/export and source-option checks stay green on the candidate stack. AST/whitespace checks pass. Logs: `/tmp/textum-w05-suite.log`, `/tmp/textum-w05-baseline.log`.

Changed only the existing Churro engine/test, README and five integration docs; no new path, model/fixture download, settings/DB/schema/dependency/postprocessing/UI edits, pickle or historical assets. Development packages remain unchanged. Weak references establish Python ownership, not actual hardware VRAM release. Error tracebacks from third-party inference may retain objects until unwinding; no early-release guarantee is claimed for those frames. Real pretrained quality/completeness, CUDA/Windows/native UI/Nuitka offline packaging and Churro licensing TODO remain open. W-04 is `3564627`; find this commit via `Semantic-ID: W-05` in its body. Next: W-06 full-page CUDA/OOM CPU retry.

## W-04 implementation and verification, 2026-10-14

Churro recognition and the saved Churro3B/TrOCR dropdown are implemented from Wilhelm's `701dd9cc907b5fc51ded195e7a6cc38991898733` and `85151445810aacb04bcd442dab39f4493af9c11f`. New and existing settings missing `use_churro3b` default to Churro; saved false retains TrOCR. Controller reloads settings and snapshots selection at worker start, including queued/restarted jobs; running jobs keep their engine and printed jobs retain Kosmos. No DB/schema change or settings-file rewrite merely to read a missing key. Find the owning commit via `Semantic-ID: W-04` in its body.

All 400 candidate-stack unittest cases pass (370 prior + 22 Churro + eight settings/routing cases). Baseline development-stack verification also passes all 400 cases with one deliberate skip for the real tiny Qwen test requiring W-02's Transformers 5 stack (399 executed); development packages remain untouched. Coverage includes exact source prompts/parser (also AST-compared), source generation options/new-token slicing, boxes/unmapped extra lines, raw annotation versus editable language marking, all image/folder/PDF worker routes, failure without partial saves, cancellation boundaries, job-scoped CPU notices, actual review edits/Done/reload/text export and integrity persistence. A real tiny generated Qwen model and processor are saved/reloaded through the actual native local app loader and run bfloat16 CPU image inference; its test bounds random generation to two tokens/one beam for speed and does not establish pretrained quality or 800-token/four-beam parity. All source/test AST and whitespace checks pass. No model/fixture download, installed settings/job mutation, pickle/old UI/schema restoration, or development-venv upgrade. Historical TrOCR worker fixtures explicitly select TrOCR.

Source job-owned loading and bfloat16 on both devices remain here; W-05 owns per-page model lifetime, W-06 automatic CPU retry. Source's 8 GiB Churro estimate joins the existing resource policy (heuristic, not reservation). Existing fault fences and cancellable load lock are reused; inference errors retain page context/causes and abort the job. Images close explicitly. Native inspected Qwen architecture needs no remote code, so loads use `trust_remote_code=False` and `local_files_only=True`; global stdout/stderr filtering and the late source's broken unbound `os` initializer are not restored. Real pretrained generation/completeness/quality, GPU resource pressure/poisoned-CUDA behavior, native UI/Windows/Linux/Nuitka offline packaging remain open, with prior dependency/Qt/font/shutdown warnings. Churro upload/license follow-up remains in [TODO.md](TODO.md); no distribution permission is inferred. Next: W-05.

## W-03 delivery implementation, 2026-10-12

Implemented and tested; license/provenance follow-up deferred by user to [TODO.md](TODO.md). Locate the semantic commit via `Semantic-ID: W-03` in its body. Source: Wilhelm's `d01c958d1f50ab635977e1ad591c49836aac576c` (`Wilhelm <w.p.jostes@gmail.com>`). Fetch adds `textum-org/churro3b` at `resources/models/churro3b/`, pinned to inspected revision `2e9b52d8d8456f86f7b431e54e9a4f873d1ab773`; the three existing download declarations and ignore patterns remain unchanged. Linux/Windows builds explicitly include `transformers.models.qwen2_5_vl`, `qwen2_vl`, and `qwen2`, removing only their conflicting exclusions from both build scripts and the blocklist. Existing resources-directory bundling remains unchanged. Other Qwen families remain excluded.

The [public snapshot metadata](https://huggingface.co/api/models/textum-org/churro3b) lists config, generation config, processor config, tokenizer config/JSON, chat template and a single safetensors weight file (about 7.52 GB repository storage). Its [model config](https://huggingface.co/textum-org/churro3b/blob/2e9b52d8d8456f86f7b431e54e9a4f873d1ab773/config.json) selects Qwen2.5-VL with Transformers 5.10.2; its [processor config](https://huggingface.co/textum-org/churro3b/blob/2e9b52d8d8456f86f7b431e54e9a4f873d1ab773/processor_config.json) requires Qwen2-VL image/video processors, and tokenizer config selects Qwen2Tokenizer. Architecture alone does not establish weight licensing. No README/LICENSE or license metadata is present in this revision. User approved recording the missing license/provenance as a TODO rather than blocking the code commit. This does not confirm redistribution rights; resolve the [W-03 TODO](TODO.md) and required NOTICES before shipping weights. Real packaged/offline pretrained-model verification remains open.

The already-manifested `tests/test_model_delivery.py` adds four passing contracts: exact four download destinations/Churro revision/existing behavior, failure propagation, both build declarations/resources/exclusion consistency, and blocklist consistency. No downloads occur in tests; directories are temporary. No weights, tokenizer/config dumps, JPEG fixtures, pickle paths, application settings/DB/UI or development-venv changes are added. All 370 candidate-stack unittest cases pass (366 prior + four delivery tests). A synthetic Qwen2.5-VL processor/tokenizer saved and reloaded with local_files_only=True under HF_HUB_OFFLINE=1 successfully preprocesses a generated image; this is not a pretrained model or packaged-binary test. Bash syntax, AST parsing and whitespace checks pass; PowerShell/native Windows/Linux/Nuitka execution remains unverified. Temporary probe/logs are outside the repo under /tmp/textum-w03-Gh0WI6/.

Updated 2026-10-16. These excerpts come from Richard's final branch tip `3b30b01fcc026371879a36e740ae8a0a06ae4036`, which includes Wilhelm's merged work. They describe source behavior, not blanket implementation status. R-01 memory preflight, W-01 capability checks, R-02 CUDA concurrency limits, R-08 per-job CPU notices, R-03 process fault state/restart notice, R-04 YOLO CUDA propagation/CPU controls, R-05 per-page TrOCR lifetime, R-20 TrOCR error propagation, R-21 Kosmos error propagation, I-01 typed v2 diagnostics, R-06 TrOCR whole-page CPU retry (`57e169d`), R-07 Kosmos CPU retry (`cbd8eda`), R-09 scoped restart/run-time cleanup (`95f9350`), R-18 bulk cancelled/error restart (`1f2be06`), R-10 bounded PDF rendering (`f70f159`), R-11 Kosmos context/truncation guards (`91a3a09`), R-12 Kosmos adaptive tiling (`cd3b4fc`), R-13 optional Markdown summary/full-result gating (`10d7a90`), R-14 printed text-region screening (`76d0368`), R-16 completeness/recovery sidecars (`c96d316`) and R-15 asynchronous forced-page OCR are implemented. W-02 upgrades the five assessed model-dependency pins, preserving platform markers and license tooling. All 366 candidate-environment tests pass; the development virtual environment is unchanged; real CUDA/Windows/model parity remains unverified. W-03 is 97011c0; W-04 implements the approved selector and recognition. W-05 per-page lifetime is implemented with 412 candidate tests passing. W-06 CPU retry is implemented and verified above; expandable segments remain default-off by user decision. Startup diagnostics remain future work. R-13 carries the approved summary-prompt revisit notice; defaults still reject summary/partial output, including forced-page runs. See the semantic inventory for verification status. R-07 retains the source initial-load/already-CPU fail-fast boundaries, continues recovered jobs on CPU and preserves the approved process restart notice after poisoning; no additional product decision is inferred. R-09 implements the approved discard-before-retry policy, including prior edits and the canonical integrity sidecar; deletion failures prevent OCR rather than being silently ignored. R-15 confirms replacement of only the selected page's OCR/Done state, keeps unrelated edits and original counts/history, and reports nontransactional result/sidecar save failure with a reload instruction.

## Recorded user decisions

R-15 GPU admission decision: user chose the GPU route. Implemented one shared, cancellable FIFO execution gate for normal workers and review-page OCR, rather than CPU-only review or an independent queue. Slot ownership lasts through cleanup. CPU-only and fault-latched runs bypass serialization; loaders still select the actual device. Review explicitly shows waiting, with cooperative cancellation/close. Tests use actual normal/review QThreads in both directions plus resource-gate concurrency doubles; real CUDA remains unverified.

| Decision | User direction | Port consequence |
| --- | --- | --- |
| Handwritten model selector/default | Keep Wilhelm's dropdown; Churro is the default for new and existing settings lacking the key. | Add `use_churro3b` with default `True`; an explicit saved `False` continues to select TrOCR. |
| Poisoned CUDA context | Continue on CPU and show a restart notice. | Disable GPU operations/transfers/cleanup and Textum-controlled CUDA queries after a context fault; allow subsequent CPU jobs and keep restart notice until restart. User clarification 2026-10-08 permits library-internal availability checks, not GPU operations. R-03 provides process policy; engine-specific page retries remain later commits. A CPU retry failure still remains an error. |
| Restart outputs | Keep source behavior: discard previous results on restart. | Explain the discard in the restart action; remove only the selected job's generated JSON/images/sidecar. Do not retain a backup awaiting success. |
| Optional Kosmos summary fallback | Include Richard's behavior; put a notice to revisit it in the owning commit. | Keep it opt-in, disabled by default, subject to full-result enforcement, and explicitly identified as summary/partial output. Prefix the commit subject with `[REVISIT] ` and add the follow-up notice below to its body. |
| CUDA launch blocking | Include Richard's synchronous default for now; flag the owning commit for revisiting. | Set `CUDA_LAUNCH_BLOCKING` to `1` before CUDA initialization using `setdefault`, preserving explicit environment overrides. Prefix the commit subject with `[REVISIT] ` and document the performance/debugging trade-off below. |
| Deliberate main removals/security fixes | Do not reintroduce things removed or fixed in the refactoring, including pickle dictionaries/conversion and bulk test JPEGs. | Keep TXT-only corpora; exclude R-25 and all 13 historical test images. Check main history before each port and ask before any unclear restoration. Generate test inputs or use explicit external documents. |

Required notice in the commit that introduces this fallback:

```text
[REVISIT] feat(kosmos): add opt-in Markdown summary fallback

Follow-up: Revisit the Markdown fallback's summarization prompt. It requests
a concise summary rather than a full transcription. Confirm whether this
is the behavior we want for OCR recovery before changing its defaults.
```

## CUDA startup diagnostics: accepted for now

Richard's `textum.py` sets these before importing model libraries:

```python
os.environ.setdefault('CUDA_LAUNCH_BLOCKING', '1')
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
```

Keep these source defaults for now, including explicit environment override precedence. Launch blocking makes CUDA calls synchronous for clearer error attribution; it reduces CPU/GPU overlap and may slow OCR. It is not an OCR-quality improvement or a replacement for CPU recovery. Textum's actual performance impact remains unmeasured. See [PyTorch's asynchronous execution documentation](https://docs.pytorch.org/docs/2.14/notes/cuda.html#asynchronous-execution).

Required subject and follow-up in R-19, alongside provenance and validation:

```text
[REVISIT] chore(cuda): configure startup error-reporting diagnostics

Follow-up: Revisit the always-on CUDA_LAUNCH_BLOCKING=1 default. It improves
GPU error attribution but reduces CPU/GPU overlap and may slow OCR.
Benchmark representative workloads and consider making it opt-in diagnostics.
```

All commits carrying revisit notices must start their subject with `[REVISIT] `.

## Optional Kosmos fallback: what the source actually does

Normal printed OCR uses `<ocr>` and returns text plus bounding boxes. If it reaches the decoder limit without an end-of-sequence token, it reports an error rather than treating the result as complete. The source then attempts overlapping crops: horizontal splits of 2, 4, 8, 12, followed by vertical splits of 2, 4, 8, 12.

When every crop strategy still truncates, the optional last attempt sends **the same page to Kosmos with a different prompt**, asking for a concise summary rather than all text. This is not an extra model or a dropdown. The source controls it using environment variables:

| Variable | Source default | Effect |
| --- | --- | --- |
| `TEXTUM_KOSMOS_TRUNCATION_RECOVERY` | `1` | Try crop-based recovery after normal OCR truncates. |
| `TEXTUM_KOSMOS_TRUNCATION_MD_FALLBACK` | `0` | Allow the final `<md>` summary attempt. |
| `TEXTUM_REQUIRE_FULL_RESULTS` | `1` | Reject any `md_fallback` or `md_truncated` result. |

Thus the default settings never accept a summary as completed OCR. To accept this alternative, the source needs both Markdown fallback enabled and full-results enforcement disabled. The resulting page has **no bounding boxes**, `md_fallback=True`, and potentially `md_truncated=True`. It can contain shortened content and is not equivalent to preserving all document text. Whether the model obeys the summarization instruction requires an inference run.

A further source issue: the low-level `<md>` path returns truncated output with a flag but no `error`. The Markdown helper's crop retry branch checks `error`, so ordinary capped Markdown output can bypass those retries and return partial output. This must be accounted for in the final contract.

### Feature flags — exact source

`app/modules/kosmos.py:117`

```python
def _kosmos_truncation_tiling_recovery_enabled() -> bool:
    """Enable optional recovery for truncation via page tiling.

    Default is enabled to avoid hard-failing jobs on dense pages.
    Set TEXTUM_KOSMOS_TRUNCATION_RECOVERY=0 to disable.
    """
    return environ.get("TEXTUM_KOSMOS_TRUNCATION_RECOVERY", "1").strip() in {"1", "true", "yes", "on"}
```

`app/modules/kosmos.py:126`

```python
def _kosmos_truncation_md_fallback_enabled() -> bool:
    """Enable optional <md> fallback (no regions) when truncation persists after tiling.

    Default is disabled because <md> fallback cannot produce full region OCR.
    Set TEXTUM_KOSMOS_TRUNCATION_MD_FALLBACK=1 to enable.
    """
    return environ.get("TEXTUM_KOSMOS_TRUNCATION_MD_FALLBACK", "0").strip() in {"1", "true", "yes", "on"}
```

`app/modules/kosmos.py:135`

```python
def _require_full_results_enabled() -> bool:
    """Require full (non-partial) OCR outputs.

    When enabled, any result that indicates markdown fallback or truncated markdown output
    is treated as an OCR failure so jobs cannot complete with partial outputs.

    Default is enabled. Set TEXTUM_REQUIRE_FULL_RESULTS=0 to allow partial outputs.
    """
    return environ.get("TEXTUM_REQUIRE_FULL_RESULTS", "1").strip() in {"1", "true", "yes", "on"}
```

### How failed full-transcription crops reach the summary — exact source

`app/modules/kosmos.py:414`

```python
def _run_ocr_on_image_path_with_truncation_recovery(
    image_path: str,
    model,
    processor,
    device: str,
    dtype,
    language: str = "Unset",
) -> Dict[str, Any]:
    """Best-effort recovery for truncation by trying multiple tiling strategies."""
    strategies: list[tuple[str, list[int]]] = [
        # Prefer coarse->fine splits. Finer splits can be expensive but are
        # required for very dense pages that still truncate after basic tiling.
        ("horizontal", [2, 4, 8, 12]),
        ("vertical", [2, 4, 8, 12]),
    ]
    last_result: Dict[str, Any] | None = None
    for axis, tile_counts in strategies:
        for tiles in tile_counts:
            logger.info(
                f"Kosmos truncation recovery: trying {axis} tiling with {tiles} tiles for path={image_path}"
            )
            candidate = _run_ocr_on_image_path_with_tiling(
                image_path,
                model,
                processor,
                device,
                dtype,
                language,
                tile_axis=axis,
                tile_count=tiles,
            )
            last_result = candidate
            err = (candidate or {}).get("error")
            if not err:
                # annotate that this was chosen via adaptive attempts
                try:
                    candidate.setdefault("tiling_recovery", {})
                    candidate["tiling_recovery"]["adaptive_attempts"] = True
                except Exception:
                    pass
                return candidate

            # If tiling failed for a non-truncation reason, don't keep retrying.
            if not _is_kosmos_truncation_error_message(str(err)):
                return candidate

    if _kosmos_truncation_md_fallback_enabled():
        logger.warning(
            f"Kosmos truncation persisted after tiling attempts; attempting <md> fallback (no regions) for path={image_path}"
        )
        return _run_md_fallback_on_image_path(image_path, model, processor, device, dtype, language)

    return last_result or {
        "text": ["Could not extract text. truncation recovery failed"],
        "with_regions": [],
        "image_path": image_path,
        "error": "truncation recovery failed",
    }
```

### Summary prompt and result flags — exact source

`app/modules/kosmos.py:474`

```python
def _run_md_fallback_on_image_path(
    image_path: str,
    model,
    processor,
    device: str,
    dtype,
    language: str = "Unset",
) -> Dict[str, Any]:
    """Run Kosmos with <md> prompt and return text-only output (no regions).

    If the full-page <md> output still truncates, optionally try tiling with <md>
    and merge the per-tile markdown into a single text output.
    """
    md_prompt = "<md> Summarize the visible text content concisely. Do not transcribe all text."

    image = None
    try:
        image = PIL_Image.open(image_path).convert("RGB")
        result = _run_ocr_on_pil_image(image, model, processor, device, dtype, language, prompt=md_prompt)
        result["image_path"] = image_path
        result["md_fallback"] = True

        # If even <md> truncates on a dense page, try <md> with tiling.
        err = (result or {}).get("error")
        if err and _is_kosmos_truncation_error_message(str(err)):
            strategies: list[tuple[str, list[int]]] = [
                ("horizontal", [2, 3, 4, 6, 8]),
                ("vertical", [2, 3, 4, 6]),
            ]
            last_candidate: Dict[str, Any] | None = None
            for axis, tile_counts in strategies:
                for tiles in tile_counts:
                    candidate = _run_ocr_on_image_path_with_tiling(
                        image_path,
                        model,
                        processor,
                        device,
                        dtype,
                        language,
                        prompt=md_prompt,
                        tile_axis=axis,
                        tile_count=tiles,
                    )
                    last_candidate = candidate
                    cand_err = (candidate or {}).get("error")
                    if not cand_err:
                        candidate["image_path"] = image_path
                        candidate["md_fallback"] = True
                        # Ensure consumers don't expect regions.
                        candidate["with_regions"] = []
                        try:
                            candidate.setdefault("tiling_recovery", {})
                            candidate["tiling_recovery"]["adaptive_attempts"] = True
                        except Exception:
                            pass
                        return candidate

                    if not _is_kosmos_truncation_error_message(str(cand_err)):
                        candidate["image_path"] = image_path
                        candidate["md_fallback"] = True
                        candidate["with_regions"] = []
                        return candidate

            return last_candidate or result

        return result
    except Exception as e:
        logger.error(f"Kosmos <md> fallback failed for image {image_path}: {e}")
        return {
            "text": [f"Could not extract text. {str(e)}"],
            "with_regions": [],
            "image_path": image_path,
            "error": str(e),
        }
    finally:
        if image is not None:
            try:
                image.close()
            except Exception:
                pass
```

### Treatment of output that still reaches the limit — exact source excerpt

`app/modules/kosmos.py:804`

```python
        if truncated:
            generated_new_tokens = max(0, int(generated_ids.shape[1]) - max(0, input_len))
            # For <md> fallback, prefer returning partial output with an explicit marker
            # rather than failing the whole job (still opt-in via env var).
            if not (task_prompt.lower().startswith("<md>") and _kosmos_truncation_md_fallback_enabled()):
                raise RuntimeError(
                    "Kosmos generation likely truncated before completion: "
                    f"generated_new_tokens={generated_new_tokens}, max_new_tokens={max_new_tokens}, "
                    f"input_len={input_len}, max_positions={max_positions}, eos_ids={sorted(eos_token_ids) if eos_token_ids else 'unknown'}"
                )
            logger.warning(
                "Kosmos <md> output truncated; returning partial markdown output because "
                "TEXTUM_KOSMOS_TRUNCATION_MD_FALLBACK is enabled. "
                f"generated_new_tokens={generated_new_tokens}, max_new_tokens={max_new_tokens}"
            )

        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)

        if task_prompt.lower().startswith("<md>"):
            text = generated_text[0] if generated_text else ""
            if text.lower().startswith("<md>"):
                text = text[4:]
            lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
            if truncated:
                lines = ["[TRUNCATED OUTPUT: decoder context limit hit]"] + lines
            output = {"with_regions": [], "text": lines, "md_truncated": bool(truncated)}
            output = apply_language_processing(output, language)
            return output
```

### Guard against accepting partial/regionless results — exact source

`app/modules/kosmos.py:643`

```python
def _raise_if_ocr_error(result: Dict[str, Any], image_path: str, page_id: str = "", page_index: int = 0, total_pages: int = 0) -> None:
    """Fail fast on OCR errors to avoid silent missing/corrupt pages in output."""
    page_fragment = f" page_id={page_id}" if page_id else ""
    index_fragment = f" image {page_index}/{total_pages}" if page_index and total_pages else ""

    if _require_full_results_enabled():
        if (result or {}).get("md_fallback"):
            raise RuntimeError(
                f"Kosmos OCR produced <md> fallback output (no regions) on{index_fragment}{page_fragment} path={image_path}. "
                "TEXTUM_REQUIRE_FULL_RESULTS is enabled."
            )
        if (result or {}).get("md_truncated"):
            raise RuntimeError(
                f"Kosmos OCR produced truncated <md> output on{index_fragment}{page_fragment} path={image_path}. "
                "TEXTUM_REQUIRE_FULL_RESULTS is enabled."
            )

    error = (result or {}).get("error")
    if not error:
        return

    if _is_cuda_context_error_message(str(error)):
        raise RuntimeError(
            f"Kosmos CUDA failure on{index_fragment}{page_fragment} path={image_path}: {error}"
        )

    raise RuntimeError(
        f"Kosmos OCR failure on{index_fragment}{page_fragment} path={image_path}: {error}"
    )
```

## Churro default: source configuration

Wilhelm's settings addition writes this in a **new** settings file:

```python
"use_churro3b": True
```

The getter and setter from `app/models/settings.py` also make an **existing** settings file without the key select Churro:

```python
@property
def use_churro3b(self) -> bool:
    return self.settings.get("use_churro3b", True)

@use_churro3b.setter
def use_churro3b(self, value: bool) -> None:
    self.settings["use_churro3b"] = bool(value)
    self.save()
```

The source settings view creates a `ComboBox` with `["churro3B", "TrOCR"]`, selects based on that boolean, and saves whether the chosen text equals `"churro3B"`. The controller passes `self.settings.use_churro3b` when creating a handwritten worker; the worker dispatches image, folder or PDF to the selected engine. This is a global setting read at job start, not a model choice stored separately on each job.
