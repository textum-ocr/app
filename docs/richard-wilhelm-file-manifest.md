# Richard–Wilhelm integration: proposed file manifest

## P-02 actual changed paths, 2026-10-17

Verified against local main `2a3ae6f` at implementation tip `e830acd`: 55 changed paths, all accounted for by this manifest; 54 relative to the preserved macOS prerequisite `59c8178` (only its `.gitignore` path drops out). No new audit/helper/source files are added by P-02, only existing docs/README/TODO updates. Resources, TXT corpora, old deleted JPEGs/pickles and model weights remain unchanged/absent; see the [preservation evidence](richard-wilhelm-integration-plan.md#p-02-final-history-and-preservation-audit-2026-10-17). No paths authorize a wholesale legacy-file restore.

```text
.gitattributes
.gitignore
README.md
app/controller/job.py
app/models/job_result.py
app/models/settings.py
app/modules/churro3b.py
app/modules/kosmos.py
app/modules/preprocessing.py
app/modules/trocr.py
app/modules/yolo_segmentation.py
app/utils/gpu_resource_manager.py
app/utils/ocr_integrity.py
app/views/job_card_delegate.py
app/views/job_control_view.py
app/views/job_list_model.py
app/views/review.py
app/views/settings_view.py
build.sh
build_and_run.ps1
docs/TODO.md
docs/richard-wilhelm-assessment-notes.md
docs/richard-wilhelm-decision-context.md
docs/richard-wilhelm-file-manifest.md
docs/richard-wilhelm-integration-plan.md
docs/richard-wilhelm-semantic-inventory.md
requirements.txt
scripts/audit_broken_jobs.py
scripts/blocklist.conf
scripts/check_ocr_resources.py
scripts/fetch_models.py
scripts/reset_jobs_with_final_truncation.py
scripts/smoke_kosmos_synth.py
scripts/smoke_kosmos_truncation_recovery.py
scripts/summarize_integrity_manifest.py
tests/test_churro.py
tests/test_cuda_startup.py
tests/test_diagnostic_scripts.py
tests/test_gpu_resource_manager.py
tests/test_job_notices.py
tests/test_job_restart.py
tests/test_job_result_diagnostics.py
tests/test_job_scheduling.py
tests/test_kosmos_recovery.py
tests/test_model_delivery.py
tests/test_model_dependency_compatibility.py
tests/test_model_settings.py
tests/test_ocr_integrity.py
tests/test_ocr_smoke_tools.py
tests/test_pdf_render_budget.py
tests/test_printed_page_screening.py
tests/test_review_reprocessing.py
tests/test_trocr_cpu_retry.py
tests/test_yolo_cpu_retry.py
textum.py
```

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

## W-05 implementation and verification, 2026-10-16

Implemented Wilhelm's `ed67362c073f1ebdb48de4672d8fe1f410407344` per-page lifetime separately from its CPU-retry changes (W-06). Every processed page now segments first, keeps only detector boxes, then owns a fresh Churro model/processor/prompt. Recognition tensors and model arguments are cleared in the inference helper; the page owner releases references and collects before GPU-only, poison-guarded cache cleanup and the next segmentation. No process-wide stream redirection, GPU-to-CPU model transfer or retry loop is introduced. Cancellation after segmentation/load/prompt/inputs/generation/decode or during lock wait discards the run rather than returning a successful prefix; native inference itself is not interrupted. Prompts/parser/generation options, bfloat16 dtype, page identity/order, raw boxes/maps and editable language marking are unchanged.

All 412 candidate-stack unittest cases pass (400 previous + 12 lifecycle methods). Weak-reference/cyclic-object tests use plain factories, not Mock call histories that retain models: all three input routes release models/processors, generated tensors/views and detector crops before the next page; normal CUDA cleanup observes released references. Tests also cover cancellation at boundaries including final-page decode, partial processor-load and prompt failures, original-error preservation when cache cleanup fails, no post-poison cleanup/query, and stream identity. The baseline development stack passes all 34 focused Churro cases with its one existing Transformers-5 tiny-model probe skipped. Existing actual tiny native Qwen CPU loading/inference, worker persistence/failure, review/Done/export and source-option checks stay green on the candidate stack. AST/whitespace checks pass. Logs: `/tmp/textum-w05-suite.log`, `/tmp/textum-w05-baseline.log`.

Changed only the existing Churro engine/test, README and five integration docs; no new path, model/fixture download, settings/DB/schema/dependency/postprocessing/UI edits, pickle or historical assets. Development packages remain unchanged. Weak references establish Python ownership, not actual hardware VRAM release. Error tracebacks from third-party inference may retain objects until unwinding; no early-release guarantee is claimed for those frames. Real pretrained quality/completeness, CUDA/Windows/native UI/Nuitka offline packaging and Churro licensing TODO remain open. W-04 is `3564627`; find this commit via `Semantic-ID: W-05` in its body. Next: W-06 full-page CUDA/OOM CPU retry.

## W-04 implementation and verification, 2026-10-14

W-04 creates only the already-proposed engine and two test paths:
`app/modules/churro3b.py`, `tests/test_churro.py`, `tests/test_model_settings.py`.
Existing edits: controller/settings/settings view, GPU estimates and their test,
four historical worker fixture tests, README and the five planning documents.
No review/export/postprocessing source edit is required. The prior TODO checklist
update is separate documentation work, not a Churro implementation change.

Churro recognition and the saved Churro3B/TrOCR dropdown are implemented from Wilhelm's `701dd9cc907b5fc51ded195e7a6cc38991898733` and `85151445810aacb04bcd442dab39f4493af9c11f`. New and existing settings missing `use_churro3b` default to Churro; saved false retains TrOCR. Controller reloads settings and snapshots selection at worker start, including queued/restarted jobs; running jobs keep their engine and printed jobs retain Kosmos. No DB/schema change or settings-file rewrite merely to read a missing key. Find the owning commit via `Semantic-ID: W-04` in its body.

All 400 candidate-stack unittest cases pass (370 prior + 22 Churro + eight settings/routing cases). Baseline development-stack verification also passes all 400 cases with one deliberate skip for the real tiny Qwen test requiring W-02's Transformers 5 stack (399 executed); development packages remain untouched. Coverage includes exact source prompts/parser (also AST-compared), source generation options/new-token slicing, boxes/unmapped extra lines, raw annotation versus editable language marking, all image/folder/PDF worker routes, failure without partial saves, cancellation boundaries, job-scoped CPU notices, actual review edits/Done/reload/text export and integrity persistence. A real tiny generated Qwen model and processor are saved/reloaded through the actual native local app loader and run bfloat16 CPU image inference; its test bounds random generation to two tokens/one beam for speed and does not establish pretrained quality or 800-token/four-beam parity. All source/test AST and whitespace checks pass. No model/fixture download, installed settings/job mutation, pickle/old UI/schema restoration, or development-venv upgrade. Historical TrOCR worker fixtures explicitly select TrOCR.

Source job-owned loading and bfloat16 on both devices remain here; W-05 owns per-page model lifetime, W-06 automatic CPU retry. Source's 8 GiB Churro estimate joins the existing resource policy (heuristic, not reservation). Existing fault fences and cancellable load lock are reused; inference errors retain page context/causes and abort the job. Images close explicitly. Native inspected Qwen architecture needs no remote code, so loads use `trust_remote_code=False` and `local_files_only=True`; global stdout/stderr filtering and the late source's broken unbound `os` initializer are not restored. Real pretrained generation/completeness/quality, GPU resource pressure/poisoned-CUDA behavior, native UI/Windows/Linux/Nuitka offline packaging remain open, with prior dependency/Qt/font/shutdown warnings. Churro upload/license follow-up remains in [TODO.md](TODO.md); no distribution permission is inferred. Next: W-05.

## W-03 delivery implementation, 2026-10-12

User-requested documentation addition: new tracked `docs/TODO.md` records
W-03 license/provenance and pre-distribution notice requirements. No
model artifact is created. The pre-existing ignored TODO remains untouched.

Implemented and tested; license/provenance follow-up deferred by user to [TODO.md](TODO.md). Locate the semantic commit via `Semantic-ID: W-03` in its body. Source: Wilhelm's `d01c958d1f50ab635977e1ad591c49836aac576c` (`Wilhelm <w.p.jostes@gmail.com>`). Fetch adds `textum-org/churro3b` at `resources/models/churro3b/`, pinned to inspected revision `2e9b52d8d8456f86f7b431e54e9a4f873d1ab773`; the three existing download declarations and ignore patterns remain unchanged. Linux/Windows builds explicitly include `transformers.models.qwen2_5_vl`, `qwen2_vl`, and `qwen2`, removing only their conflicting exclusions from both build scripts and the blocklist. Existing resources-directory bundling remains unchanged. Other Qwen families remain excluded.

The [public snapshot metadata](https://huggingface.co/api/models/textum-org/churro3b) lists config, generation config, processor config, tokenizer config/JSON, chat template and a single safetensors weight file (about 7.52 GB repository storage). Its [model config](https://huggingface.co/textum-org/churro3b/blob/2e9b52d8d8456f86f7b431e54e9a4f873d1ab773/config.json) selects Qwen2.5-VL with Transformers 5.10.2; its [processor config](https://huggingface.co/textum-org/churro3b/blob/2e9b52d8d8456f86f7b431e54e9a4f873d1ab773/processor_config.json) requires Qwen2-VL image/video processors, and tokenizer config selects Qwen2Tokenizer. Architecture alone does not establish weight licensing. No README/LICENSE or license metadata is present in this revision. User approved recording the missing license/provenance as a TODO rather than blocking the code commit. This does not confirm redistribution rights; resolve the [W-03 TODO](TODO.md) and required NOTICES before shipping weights. Real packaged/offline pretrained-model verification remains open.

The already-manifested `tests/test_model_delivery.py` adds four passing contracts: exact four download destinations/Churro revision/existing behavior, failure propagation, both build declarations/resources/exclusion consistency, and blocklist consistency. No downloads occur in tests; directories are temporary. No weights, tokenizer/config dumps, JPEG fixtures, pickle paths, application settings/DB/UI or development-venv changes are added. All 370 candidate-stack unittest cases pass (366 prior + four delivery tests). A synthetic Qwen2.5-VL processor/tokenizer saved and reloaded with local_files_only=True under HF_HUB_OFFLINE=1 successfully preprocesses a generated image; this is not a pretrained model or packaged-binary test. Bash syntax, AST parsing and whitespace checks pass; PowerShell/native Windows/Linux/Nuitka execution remains unverified. Temporary probe/logs are outside the repo under /tmp/textum-w03-Gh0WI6/.

Updated 2026-10-12. This is a reviewable **scope manifest**, not a completed integration diff. It enumerates intended changes against current main plus the user's existing macOS prerequisite. R-01 implements only `app/utils/gpu_resource_manager.py`, the three existing OCR/detector modules, `tests/test_gpu_resource_manager.py`, README policy documentation, and status updates in these planning documents. W-01 changes only the same helper/tests, README and status documents. R-02 edits `app/controller/job.py`, creates the already-proposed `tests/test_job_scheduling.py`, and updates README/status documents. R-08 edits the existing resource helper, controller, `job_control_view.py`, `job_list_model.py` and `job_card_delegate.py`, creates the already-proposed `tests/test_job_notices.py`, adds the notice signal to the scheduling-test worker double, and updates README/status documents. No unlisted source path is added. Remaining proposed files are not created. Read with the [semantic inventory](richard-wilhelm-semantic-inventory.md).

R-03 edits only existing `app/utils/gpu_resource_manager.py`, `app/controller/job.py`, the three OCR/detector modules, `app/views/job_control_view.py`, and the existing resource/scheduling/notice tests, plus README and planning-status documents. No new file, dependency, settings/database field, model asset or third-party patch is added. Process fault state stays in the resource helper as planned. The restart-notice ownership is explicitly recorded under R-03 in the tables below.

R-04 edits only existing `app/modules/yolo_segmentation.py` and `app/utils/gpu_resource_manager.py`, creates the already-proposed `tests/test_yolo_cpu_retry.py`, and updates README/status documents. Its generated images live only in test temporary directories; no fixture/model asset or other source path is added. No TrOCR/Kosmos retry implementation, screening policy or third-party patch is included.

R-05 edits only existing `app/modules/trocr.py`, creates the already-proposed `tests/test_trocr_cpu_retry.py`, and updates README/status documents. Images, including debug JPEG output, are generated only in temporary test directories; no tracked fixture, weights, dependency, persistence/schema or obsolete source file is restored. This commit owns page lifetime only, not automatic retries or general error hardening.

R-20 edits only existing `app/modules/trocr.py` and `tests/test_trocr_cpu_retry.py`, plus README/status documents. Existing worker/controller failure handling is exercised without changing it. No new path, result schema/diagnostic persistence field, asset, settings/dependency or automatic retry is introduced.

R-21 edits only existing `app/modules/kosmos.py`, creates the already-proposed `tests/test_kosmos_recovery.py`, and updates README/status documents. A checked page helper stays inside the existing module. Existing worker/controller consumers are tested without editing them. Generated images/configuration are temporary only; no new fixture, model asset, persistence/schema field, dependency, old inspect patch or retry/recovery policy is imported.

I-01 edits only existing `app/models/job_result.py`, `app/controller/job.py`, `app/views/review.py`, creates proposed `tests/test_job_result_diagnostics.py`, and updates README/status documents. No DB schema, export implementation, model/detector module, dependency or new helper path is changed. Optional typed diagnostics extend wrapped v2 only. Worker job-wide CPU observations use its existing callbacks; review preserves metadata without adding new summary/skip UI. Runtime-generated images/settings/results/exports stay temporary. The test-only macOS native-decoration/cleanup-prompt stubs do not patch shipped application code.

R-06 edits only existing `app/modules/trocr.py`, `tests/test_trocr_cpu_retry.py` and the preflight test double in `tests/test_gpu_resource_manager.py`, plus README/status documents. The complete-attempt helper stays inside TrOCR. Existing YOLO forced CPU APIs and I-01 schema/worker persistence are used without new source paths, settings, dependencies or schema/DB changes. Generated fallback/debug images remain temporary; no assets or old branch snapshots are added.

R-07 edits only existing `app/modules/kosmos.py` and `tests/test_kosmos_recovery.py`, plus README and these five status documents. Its shared job-model owner remains inside Kosmos; GPU failures replace it with fresh CPU weights, using existing resource callbacks/lock/schema/worker contracts without editing those consumers. Fourteen new tests bring the suite to 206 passing cases; generated input/settings/results remain temporary. No new file, asset, dependency, schema/DB/UI change, old inspect patch or pickle path is added. Real Windows/CUDA/model parity remains open. Next: R-09.

R-09 (2026-10-09) edits existing `app/controller/job.py` and `app/views/job_control_view.py`, creates the already-proposed `tests/test_job_restart.py`, and updates README/five status docs. Existing `tests/test_kosmos_recovery.py`, `tests/test_trocr_cpu_retry.py`, `tests/test_job_result_diagnostics.py` and `tests/test_job_notices.py` receive fixture-only changes: workers now use canonical, isolated jobs/images directories rather than sharing the input directory. This is necessary to exercise actual consumers under the new deletion safety boundary; no old test is removed or weakened. The cleanup helper stays inside the controller, with no new helper source file. All 225 tests pass; generated deletion targets are temporary only, never installed jobs. No schema/DB/asset/dependency/pickle or obsolete UI change is included. Next: R-18.

R-18 (2026-10-09) edits only existing `app/controller/job.py`, `app/views/job_control_view.py`, `tests/test_job_restart.py`, README and these five status documents. Controller batch state/signals and timer steps stay inside the current controller; the header control uses the current virtualized model/list/coalesced refresh. No new file, DB query/schema, settings/dependency/helper/asset or old widget restoration is needed. All 239 tests pass, with temporary deletion targets only; no installed jobs are changed. UI yields between jobs, not during a single synchronous cleanup. Next: R-10.

R-10 (2026-10-09) edits only existing `app/modules/preprocessing.py`, creates the already-proposed `tests/test_pdf_render_budget.py`, and updates README/five status docs. Budget/math helpers remain inside preprocessing; no new source helper or caller/schema/settings/dependency change is needed. All 255 tests pass. Generated PDF/JPEG fixtures are temporary only; no historical image, model asset, old preprocessing snapshot or pickle path is restored. Per-page bounds are not a whole-document memory guarantee. Next: R-11.

R-11 (2026-10-09) edits only existing `app/modules/kosmos.py`, `tests/test_kosmos_recovery.py`, README and these five status documents. Budget/EOS helpers remain within Kosmos; no new file, model/caller/schema/settings/dependency change or old patch restoration. Sixteen guard methods bring the suite to 271 passing cases, with actual CPU tensors/config and worker routes but offline model doubles. The R-21 stage double is adjusted only to supply native token output under the new guard. Generated inputs/settings/results remain temporary; no real weights/CUDA/Windows/quality/package parity is claimed. Next: R-12.

R-12 (2026-10-09) edits existing `app/modules/kosmos.py`, `tests/test_kosmos_recovery.py`, `app/controller/job.py`, README and these five status documents. Helpers stay inside Kosmos; the worker's small required adaptation preserves explicit mixed regional/regionless line maps instead of rebuilding an incorrect identity map. Its existing cancellation lifecycle, current schema/v2 validation and I-01 diagnostics remain unchanged. Eighteen new methods bring the suite to 289 tests; two existing R-11 public failure cases explicitly disable tiling to keep guard-only coverage. Crops/images/settings/results are generated temporarily; no new file, asset, dependency/schema/settings/helper/UI/pickle or historical snapshot restoration. All eight source strategies, crop offsets/order/overlap/content, cancellation/error/no-partial-save and CPU retry/event composition are exercised offline. Real weights/quality/completeness/CUDA/Windows/package parity remain open. Next: R-13.

R-13 (2026-10-09) edits existing `app/modules/kosmos.py`, `app/views/review.py`, `tests/test_kosmos_recovery.py`, `tests/test_job_result_diagnostics.py`, README and these five status documents. Helpers remain in Kosmos; summary/partial notice uses the current review layout/widgets/state. Existing I-01 diagnostics and R-12 map persistence suffice, with no worker/schema/DB/settings/export change or new file. Twelve new methods bring the suite to 301; R-12 fixture flag pinning isolates existing tests rather than weakening them. Runtime-generated images/jobs/settings stay temporary. Defaults reject summaries; explicit allowance returns labeled regionless summary/partial with recovery history. No historical UI, assets/model resources, source snapshot, pickle or dependency restoration. Offscreen review edits/load/switch and actual worker gate/save/load are exercised, not real weights/prompt adherence/quality/CUDA/Windows/native visual UI/package parity. The owning commit includes `[REVISIT] ` and the user-approved summary-prompt follow-up. Next: R-14.

R-14 (2026-10-09) edits existing `app/modules/yolo_segmentation.py`, `app/modules/preprocessing.py`, `app/modules/kosmos.py`, `app/views/review.py`, `tests/test_kosmos_recovery.py`, `tests/test_job_result_diagnostics.py`, README and these five status docs, and creates already-proposed `tests/test_printed_page_screening.py`. The preprocessing hook is invoked only by printed modes; shared page identification/handwritten paths remain unchanged. A screening-only detector error keyword prevents failed detection from being treated as blank. Current I-01 diagnostics/worker persistence/review notice/export consumers need no schema/worker/export implementation edits. Seventeen tests bring the suite to 318; existing Kosmos inference fixtures bypass the new hook to isolate their original tests. All images/settings/jobs/exports are temporary generated data; no historical fixture/model/pickle/source snapshot, new helper/dependency/DB/settings/UI restoration. CPU-only screening is tested without GPU queries/ops/cleanup or misleading fallback notices; real weights/faint-text/false-negative/CUDA/Windows/native UI/package parity remain open. Next: R-16 sidecars/counts, then R-15 forced review OCR.

R-16 (2026-10-12) creates already-proposed `app/utils/ocr_integrity.py` and `tests/test_ocr_integrity.py`, and edits existing `app/controller/job.py`, `app/models/job_result.py`, `app/views/job_list_model.py`, `app/views/job_card_delegate.py`, `tests/test_job_result_diagnostics.py`, README/five docs. Shared-helper extraction is justified by worker/model/review save and UI/script consumers. R-16 additionally owns optional typed job-level count/type fields in `job_result.py` and the count role/cache in the current list/delegate; existing review save paths update sidecars through `save_job` without a new shipped review edit. Thirteen new tests bring the suite to 331; existing actual review coverage is extended for preserved original counts and summary refresh. Runtime data/sidecars/images/PDFs remain temporary. Individual atomic writes, digest/file-signature provenance and unknown/stale states are explicit; no false two-file transaction or result-derived expectation. No assets/DB/settings/dependencies/old schema/UI/resource restoration or unlisted helper. Real models/CUDA/Windows/file-lock/native UI/package parity remain open. Next R-15.

R-15 (2026-10-12) edits existing `app/modules/kosmos.py`, `app/views/review.py`, `app/views/job_control_view.py`, `app/controller/job.py`, `app/utils/gpu_resource_manager.py`, `tests/test_gpu_resource_manager.py`, README/five docs and creates already-proposed `tests/test_review_reprocessing.py`. Kosmos additionally owns the processed-page force entry point; job control passes existing saved language/type and relays review CUDA faults into the persistent process notice. QThread remains in existing review source, not a new unlisted helper/controller. The existing resource helper owns cancellable FIFO GPU execution admission shared with normal workers through cleanup; CPU-only/fault-latched runs remain concurrent. Six gate tests and 25 review tests cover this adaptation. Shared v2 writer refreshes sidecars without changing models/schema/DB/settings. Thirty-one new tests bring the suite to 362; runtime images/results/sidecars stay temporary. No assets/dependencies/pickles/old-schema or old-UI restoration. Next W-02; real models/CUDA/Windows/native visual UI/package parity remain open.

Sections 1–3 are the proposed source-file scope. Test/helper names are proposed, not facts already frozen by implemented code. Do not silently add files outside this manifest: document the reason and ask before expanding it. Existing files must be edited selectively, never replaced with old branch snapshots. No tracked file deletion or rename is currently planned.

## 1. Existing tracked files expected to be modified

| File | Owning semantic changes / reason | Main behavior to retain |
| --- | --- | --- |
| `app/controller/job.py` | R-02/03/08/09/18, I-01, R-16, W-04: scheduling, fault events, restart coordination, Churro routing, v2 diagnostics/integrity | Cancellation, orphan recovery, logging, thread lifecycle, v2 writes, input modes |
| `app/models/job_result.py` | I-01: typed optional OCR diagnostics and validated round-trip | Wrapped v2 only; immutable annotations, page IDs, editable lines/maps |
| `app/models/settings.py` | W-04: saved Churro selector with approved default | TXT/security-related behavior, paths, debug settings, existing keys |
| `app/modules/kosmos.py` | R-01/03/07/11/12/13/14/15/21: preflight, errors, CPU retry, generation limits, crops, optional summary, screening, processed-page force OCR | Cancellation, input modes, boxes, original/editable text separation |
| `app/modules/trocr.py` | R-01/03/05/06/20: preflight, per-page lifetime, propagated errors and CPU retry | Line processing, locks, contrast/debug options, annotations and cancellation |
| `app/modules/yolo_segmentation.py` | R-01/03/04/14: preflight, precision/errors/retry and printed screening support | Both detector paths, classes, geometry and color handling |
| `app/modules/preprocessing.py` | R-10/14: bounded PDF rendering and printed-page screening hook | RGB/BGR fix, rotation, split pages, lazy processing |
| `app/views/job_control_view.py` | R-03/08/09/18/16/15: fallback/restart notices, safe cleanup and bulk restart, completeness display, review language/type/fault relay | Virtualized list, refresh/pagination/scroll, existing actions |
| `app/views/job_list_model.py` | R-08/16: lightweight per-job notices/counts in model roles or keyed state | Summary-based loading; no full-result loading per card |
| `app/views/job_card_delegate.py` | R-08/16: draw notices/counts and accessible status text | Current delegate rendering/actions/accessibility |
| `app/views/review.py` | I-01, R-13/14/15/16: preserve diagnostics, show skipped/summary state, async forced OCR | Immutable originals, live line maps, edits, overlays, image loading |
| `app/views/settings_view.py` | W-04: Churro/TrOCR dropdown | Existing controls, appearance, save behavior |
| `textum.py` | R-19: approved startup CUDA defaults, with `[REVISIT]` commit | Current logging/debug initialization and shutdown; no old cleanup import |
| `requirements.txt` | W-02: compatible Churro dependencies, validated across existing engines | User's Darwin markers and `pip-licenses` |
| `scripts/fetch_models.py` | W-03: externally download Churro and explain required resources | Existing model delivery; no committed weights/config/tokenizer dumps |
| `scripts/blocklist.conf` | W-03: allow actual required Churro/Qwen imports | Remaining justified packaging exclusions |
| `build.sh` | W-02/03: Unix packaging import/resource compatibility | Existing packaging and notices workflow |
| `build_and_run.ps1` | W-02/03: Windows packaging import/resource compatibility | Existing Windows build/run workflow |
| `.gitattributes` | R-22: assessed model-format LFS patterns | External weights policy; no tracking/migration of actual weights |
| `README.md` | Feature documentation: selector, CPU/restart notices, summary warning, flags, diagnostics/tests | Current URLs, installation and refactored architecture instructions |

## 2. Existing files that may need narrow edits, not automatic restoration

W-02 (2026-10-12) changes only the five assessed pins in `requirements.txt`, creates newly listed `tests/test_model_dependency_compatibility.py`, and updates README/five docs. This new focused test is justified by the major dependency upgrade: real tiny CPU model generation/local model load and processor/API round-trip contracts cannot be established by the existing mocked-loader tests alone. Current application/build code passes candidate tests without edits. Platform markers/license tooling and separate Windows torch installation remain intact. Candidate packages, generated model tensors/images, resolve logs and processor probes are temporary and external to the repo; development environment is untouched. All 366 candidate tests and four baseline compatibility tests pass; platform resolution includes Windows build torch pins. No assets/pickles/DB/settings/old schema/UI restoration. Real pretrained-model/CUDA/native Windows/Linux/Nuitka checks remain open; next W-03.

R-15 approved GPU admission additionally edits existing `app/controller/job.py`, `app/utils/gpu_resource_manager.py` and `tests/test_gpu_resource_manager.py`. Coordinated admission requires both normal and review callers to use the same resource-helper gate, through cleanup; the focused review test verifies the actual normal worker as well. No new unlisted helper/controller, schema, dependency, setting or asset is introduced.

These are conditional scope, not instructions to change them without a demonstrated caller/contract need.

| File | When an edit would be justified |
| --- | --- |
| `app/models/job_db.py` | If summary/diagnostic queries or bulk restart require it; no DB-schema change is assumed and no old DB implementation may replace it. |
| `app/controller/export.py` | If explicit skipped/summary notices require an export adjustment; preserve v2 line-based export and current marker options. |
| `app/modules/postprocessing.py` | Only if Churro needs a narrow interface adaptation; retain TXT loading/cache and marking only editable lines. No pickle support. |
| `app/utils/file_io.py` | Only if integrity output needs an additional reusable atomic-write primitive; existing JSON writer may suffice. |
| `tests/test_line_tracking.py` | Additional v2 diagnostic/annotation regression cases if appropriate; existing cases must remain. New focused test modules may suffice. |
| `NOTICES.md` | Only if inspected Churro/dependency licenses require updated notices; do not copy the old branch's licenses/tool deletion. |
| `.gitignore` | Only for narrowly scoped generated test/diagnostic artifacts if existing ignore rules are insufficient; preserve the user's changes. |

## 3. New tracked source files proposed

### Application and diagnostic scripts

These paths reuse contributor naming where useful; **none authorizes copying the old implementation wholesale**.

| New file | Purpose and constraints |
| --- | --- |
| `app/modules/churro3b.py` | W-04/05/06: new engine adapted to current v2/annotation/cancellation contracts, corrected imports/errors and CPU retry. |
| `app/utils/gpu_resource_manager.py` | R-01/03/04, W-01: tested resource/capability/fault policy and forced CPU/error interfaces; not the old callback singleton or post-fault CUDA cleanup. Keep state here unless another file is explicitly justified. |
| `app/utils/ocr_integrity.py` | Proposed R-16 shared metadata-only builder/validation for worker, review and scripts; create only if those consumers justify extracting it. Filename is provisional. |
| `scripts/audit_broken_jobs.py` | R-17a: v2-aware corruption audit with validated job paths and explicit apply/quarantine/purge/requeue. |
| `scripts/reset_jobs_with_final_truncation.py` | R-17b: safe log-driven reset; portable selected data root and explicit apply/dry-run. |
| `scripts/summarize_integrity_manifest.py` | R-17c: metadata-only summary, consistent data root, meaningful exit codes. |
| `scripts/smoke_kosmos_synth.py` | R-23: explicit manual real-model smoke test with runtime-generated inputs. |
| `scripts/smoke_kosmos_truncation_recovery.py` | R-23: controlled off/on recovery comparison with meaningful assertions. |
| `scripts/check_ocr_resources.py` | R-24: proposed location/name for useful resource diagnostics instead of restoring root `test_resource_management.py`; external fixture paths, no bundled JPEGs. |

### New focused tests — proposed names

Test code is written against current main. Preserve useful source scenarios, not substring-only checks or old-schema assumptions. Tiny images/PDFs are generated at runtime into temporary directories; no binary fixtures are tracked.

| New file | Scenarios / IDs |
| --- | --- |
| `tests/test_gpu_resource_manager.py` | R-01/03, W-01: memory/capability checks, per-job callbacks, poisoned state |
| `tests/test_job_scheduling.py` | R-02/03/18: effective concurrency, queue/cancellation, duplicate workers |
| `tests/test_job_notices.py` | R-03/08/16: job-specific fallback, persistent restart notice and summary display |
| `tests/test_job_restart.py` | R-09/18: scoped generated-output cleanup, races and discard behavior |
| `tests/test_yolo_cpu_retry.py` | R-04: both detectors, dtype/errors, successful/failed retry |
| `tests/test_trocr_cpu_retry.py` | R-05/06/20: page lifetime, error propagation, full pipeline retry |
| `tests/test_kosmos_recovery.py` | R-07/11/12/13/21: errors, context/EOS, crops/offsets/dedupe, summary/full-result guard |
| `tests/test_pdf_render_budget.py` | R-10: valid/invalid budget, geometry and hard bound |
| `tests/test_job_result_diagnostics.py` | I-01: schema validation, metadata round-trip and annotation invariants |
| `tests/test_printed_page_screening.py` | R-14: thresholds, blank/faint pages, detector errors and flags |
| `tests/test_review_reprocessing.py` | R-15: off-thread rerun, page identity, unrelated edits and history |
| `tests/test_ocr_integrity.py` | R-16: expected counts, stale sidecars and event retention |
| `tests/test_churro.py` | W-04/05/06: parsing/boxes, lifetime, fault/OOM retry and errors |
| `tests/test_model_dependency_compatibility.py` | W-02: real tiny CPU model generation/local reload, processor round-trip and required import/API contracts; generated temporary models only, no pretrained fixtures or weights |
| `tests/test_model_settings.py` | W-04: missing key defaults to Churro; saved False selects TrOCR |
| `tests/test_diagnostic_scripts.py` | R-17a/b/c: custom roots, dry-run/apply, scoped IDs, exit codes |
| `tests/test_ocr_smoke_tools.py` | R-23/24: flags genuinely off/on, generated inputs, meaningful failures |
| `tests/test_model_delivery.py` | W-02/03, R-22: fetch declarations, required imports/external resources |
| `tests/test_cuda_startup.py` | R-19: startup order and explicit environment override precedence |

Splitting or combining these test modules is a layout choice, not a change to semantic commit boundaries; update this manifest before changing the proposed filenames. No `pytest.ini`, `tests/__init__.py`, or new test framework dependency is currently required by the existing unittest runner. If discovery genuinely requires an adjustment, explain it first.

### Planning and verification documentation

These files were committed in P-01 (`56f49c2`) and are updated as implementation/verification progresses:

```text
docs/richard-wilhelm-integration-plan.md
docs/richard-wilhelm-assessment-notes.md
docs/richard-wilhelm-semantic-inventory.md
docs/richard-wilhelm-decision-context.md
docs/richard-wilhelm-file-manifest.md
```

Use these and README for accurate final documentation rather than adding old implementation-summary documents.

## 4. Explicitly excluded historical files — do not create or restore

### Pickle format and converter (main removal `54e2dd6`)

```text
resources/words/ws_DE.pkl
resources/words/ws_EN.pkl
resources/words/ws_NL.pkl
scripts/txt2pickle.py
```

No replacement pickle loader/converter under a different name. Existing `resources/words/ws_DE.txt`, `ws_EN.txt`, `ws_NL.txt` stay unchanged; their contents already match the source corpora.

### Deleted test JPEGs (main removal `6f003cd`)

```text
resources/TEST_HTR/0003_Kucera_03.jpg
resources/TEST_HTR/0003_Kucera_03_BINA.jpg
resources/TEST_HTR/0005_CLICFOTO p 13.jpg
resources/TEST_HTR/0005_CLICFOTO p 13_BINA.jpg
resources/TEST_HTR/0005_CLICFOTO p 13_CROP.jpg
resources/TEST_HTR/0005_CLICFOTO p 13_CROP_BINA.jpg
resources/TEST_HTR/0006_p006.jpg
resources/TEST_HTR/0006_p006_BINA.jpg
resources/TEST_HTR/0006_p006__inc-contrast-by50.jpg
resources/TEST_HTR/0007_Seite 6.jpg
resources/TEST_HTR/0007_Seite 6_FIRST.jpg
resources/TEST_HTR/0095_p095.1.jpg
resources/TEST_HTR/SNG_116_09.TIF.jpg
```

No copied replacements under another directory or LFS. Test documents are opt-in external inputs, not mandatory Git assets.

### Model config/tokenizer files reintroduced by their branches

These 14 source additions are **not new tracked integration files**. They belong to the existing external model-download mechanism:

```text
resources/models/kosmos-2.5/config.json
resources/models/kosmos-2.5/generation_config.json
resources/models/kosmos-2.5/preprocessor_config.json
resources/models/kosmos-2.5/special_tokens_map.json
resources/models/kosmos-2.5/tokenizer.json
resources/models/kosmos-2.5/tokenizer_config.json
resources/models/trocr/added_tokens.json
resources/models/trocr/config.json
resources/models/trocr/generation_config.json
resources/models/trocr/preprocessor_config.json
resources/models/trocr/special_tokens_map.json
resources/models/trocr/tokenizer.json
resources/models/trocr/tokenizer_config.json
resources/models/trocr/vocab.json
```

Likewise, no weights/config/tokenizer artifacts under `resources/models/churro3b/` will be committed. Its actual downloaded file list depends on inspection of the selected model revision; do not invent a fixed list before that check. The fetch step creates these ignored local files and packaging may include them without making them tracked source assets.

### Old docs and test scaffolding not restored verbatim

```text
docs/CPU_FALLBACK_IMPLEMENTATION_SUMMARY.md
docs/CPU_FALLBACK_TECHNICAL.md
docs/CPU_FALLBACK_USER_NOTICE.md
test_resource_management.py
pytest.ini
tests/__init__.py
tests/test_cpu_fallback.py
tests/test_cuda_cpu_retry.py
tests/test_kosmos_fail_fast.py
```

These are not promised additions. Useful scenarios/text are adapted into the specific new tests/docs above. This is not a claim that pytest or package initializer files are intrinsically unsafe; they are simply unnecessary under the current proposed layout.

## 5. Existing files expected to remain unchanged

Among application/scripts files, these have no currently justified integration edit:

```text
app/controller/__init__.py
app/utils/__init__.py
app/utils/model_lock.py
app/utils/log_context.py
app/utils/resource_path.py
app/views/home_view.py
app/views/preview_widget.py
app/views/job_list_view.py
app/views/export_dialog.py
scripts/block-imports.py
scripts/debug_htr.py
scripts/seed_jobs.py
scripts/test_stroke_enhancement.py
scripts/migrate_job_schema_v1_to_v2.py
CONTRIBUTING.md
LICENSE
```

In particular, source diffs in `home_view.py` and `preview_widget.py` reverse refactoring rather than supply missing functionality. Do not restore them. Existing branding/sound assets and TXT dictionaries remain unchanged. Conditional files are listed separately above, not silently included here.

## 6. Local/generated files versus source control

The integration will also generate temporary test images/PDFs, build output, downloaded model artifacts, and runtime result JSON/images/integrity sidecars in the selected data directory. Their individual filenames depend on jobs and model revision; they are not Git additions. Diagnostic tests use temporary databases/logs, never real user jobs. Existing installation settings and job data must not be overwritten during development checks.

`agent-plans/`, its archived prototype/feeds, and `/Users/nils/SDU_TEXTUM` remain evidence/reference inputs, not source files to commit or modify. The user's existing macOS prerequisite commit is retained, not reapplied as a new port commit.

## Review gate

Validate both **paths and content**. A permitted existing path can still contain an impermissible rollback, such as restoring v1 result loading or pickle deserialization. Before each semantic commit, compare its changes with main-history fixes and this manifest. Before delivery, compare the full branch diff against main, inspect every added path, and reconcile any difference with this document. Ask the user before an ambiguous restoration or new out-of-manifest file; this list is not blanket authorization to mutate user data or external systems.
