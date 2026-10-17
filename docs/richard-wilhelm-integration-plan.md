# Richard and Wilhelm integration: assessment and commit plan

## P-02 final history and preservation audit, 2026-10-17

**Disposition: implementation and scoped local audit complete; NOT a declaration of 100% functional parity or release/merge readiness.** This is a history, file-scope and preserved-security-invariant audit plus automated regression checks, not an exhaustive vulnerability or real-document quality review. No rebase, squash, merge, push, source-branch rewrite or remote refresh was performed.

### Exact snapshot and history

- Local main and merge base: `2a3ae6f656cb7c2a57b3362afd40aa6234356ec6`.
- Implementation tip reviewed: `e830acd8ba2a76551b152d53eb67134a9bb3dc3a`; P-02 itself is a subsequent docs-only commit, discoverable by its body ID.
- Before P-02: 37 commits ahead of local main, zero merges. Main is an ancestor locally, but remote freshness was NOT checked. The pre-port macOS prerequisite is `59c8178`; the selective port starts with `56f49c2`, not a wholesale legacy merge.
- All 32 contributor feature IDs (26 Richard, six Wilhelm), P-01 and I-01 map to commits with searchable body IDs. R-25 is explicitly excluded; W-07 was assessed into W-06. See the [actual commit map](richard-wilhelm-semantic-inventory.md#p-02-verified-commit-map-2026-10-17). All 12 unique source hashes declared in commit provenance resolve to local commit objects.
- Primary R-* authors are Richard; W-* use Wilhelm/the source `wjostes` identity. I-01/P-01 are integration work. R-15 deliberately has the user-requested wording follow-up `2dd6a74` after `77125da`; no historical squash/rewrite was attempted. `7027cfb` is supplemental TODO documentation, not an unaccounted feature.
- All four required `[REVISIT]` subjects have body follow-ups and unchecked TODOs: R-13 `10d7a90`, W-03 `97011c0`, W-06 `0be20e2`, R-19 `e830acd`. R-20's actual commit is `59c191c`; stale typo references were corrected.

### Scope and preservation evidence

There are 55 changed paths against local main, all explicitly mentioned in the approved manifest; the macOS prerequisite accounts for the otherwise-unmodified `.gitignore` and Darwin dependency markers. The port changes 54 paths relative to that prerequisite. All added paths across the series are source/tests/docs; no binary additions, restored deleted resource paths or new symlink entries were found. See the [exact changed-path list](richard-wilhelm-file-manifest.md#p-02-actual-changed-paths-2026-10-17).

The COMPLETE `resources/` tree is identical in main and the reviewed tip: tree object `526b89c9a3379e6778fceb4e4b480a347405ff37`. This is stronger than checking file extensions: dictionaries, branding, model/resource contents and deleted assets were not changed. The three deleted corpus pickles and `scripts/txt2pickle.py` from `54e2dd6`, plus all 13 JPEGs deleted by `6f003cd`, remain absent; no application/script pickle loader was introduced. `postprocessing.py`, `file_io.py`, `job_db.py` and `export.py` remain byte-identical to local main: TXT corpus loading/cache, atomic JSON writes, current DB schema and existing export implementation are preserved. Optional v2 diagnostics extend the current result model, not a legacy-format restoration. No tracked model-directory contents or required LFS object checkout were added.

The R-15 temporary always-visible control is gone: visibility again requires a skipped printed page, with the requested label `Re-run OCR on this page`; this is checked by current review tests. Churro missing settings default to True and explicit False still selects TrOCR. Local model paths/offline loads remain in place, Churro remote code is disabled, and the reviewed dependency/build changes are the assessed pins/Qwen inclusion adjustments rather than old build replacements.

**Baseline debt, not a port restoration:** unchanged `NOTICES.md` still names the old pickle resource paths, and unchanged `scripts/debug_htr.py` still contains hardcoded historical document paths. Track notice cleanup and optional debug-script modernization without restoring those resources. Native build/license and live maintenance checks are NOT implied by these preservation checks.

### Reproducibility and validation limits

The first fresh rerun using the old `/tmp/textum-w02-8DnIa7/packages` failed: 266 discovered/executed cases with 16 import/setup errors, NOT a pass. The overlay directories remained but package bodies/METADATA were missing; imports fell through to baseline Transformers 4.56.1 while broken overlay metadata reported `tqdm` version None. This was a damaged temporary environment, not evidence of a source fix. The unchanged development venv is still the earlier baseline, not the declared upgraded stack.

Rebuilt a SEPARATE temporary overlay at `/tmp/textum-p02-env-Mj3eWM/validated`, using the five approved pins and `--constraint requirements.txt`; the development venv was not installed into or upgraded. Resolved Transformers 5.10.2, Hub 1.26.1, Tokenizers 0.22.2, Regex 2026.7.19, hf-xet 1.6.0, NumPy 2.2.6 and tqdm 4.67.1 were verified from that overlay. Package downloads were required after offline cache recovery failed; no model weights/fixtures were downloaded. Temporary overlays/logs may disappear: rebuild and check imports, do not silently reuse a directory merely because it exists.

Fresh repaired-overlay verification: **573 cases pass**, no skipped-case qualifier, in `/tmp/textum-p02-validated-suite.log`. The failed first rerun is retained separately in `/tmp/textum-p02-suite.log`; it is not counted as passing evidence. All 61 Python files parse, `bash -n build.sh` passes, all six manual diagnostic CLIs return 0 for `--help`, and `git diff --check main...HEAD` plus current docs whitespace checks pass. Prior SWIG/dependency/Qt/font/shutdown warnings remain untriaged; they are not proof of harmlessness. No installed jobs/settings were audited or mutated. Tests use mocks/generated fixtures/tiny local models, not pretrained OCR or real CUDA fault injection.

To reproduce in another NEW temporary overlay (Fish; requires the other project dependencies already in the base venv):

```fish
set audit_env (mktemp -d /tmp/textum-audit-XXXXXX)
uv pip install --python .venv-macos/bin/python --target "$audit_env/packages" --constraint requirements.txt transformers==5.10.2 huggingface-hub==1.26.1 tokenizers==0.22.2 regex==2026.7.19 hf-xet==1.6.0
env PYTHONPATH="$audit_env/packages" HF_HUB_OFFLINE=1 QT_QPA_PLATFORM=offscreen .venv-macos/bin/python -m unittest discover -s tests
```

Inspect resolved versions/import paths before accepting results; this is a requirements-constrained overlay, not a complete transitive lockfile or reproducible packaged build. The old failed overlay must not be mixed into `PYTHONPATH`.

### Outstanding gates and next action

[TODO.md](TODO.md) is the remaining-work checklist: real representative OCR/boxes/language/edit/export parity; Windows/CUDA OOM/poison/retry/admission and file locking; native UI; Linux/Windows packaged offline loading; actual smoke/resource runs; warning triage; Churro weight license/provenance/model card/NOTICES and earlier hosting follow-ups; four revisit evaluations. No qualitative or platform gate is checked off by mocked/tiny-model tests.

Next is human review and explicitly scheduled real-platform/model validation, with recorded environment, inputs, outputs and failures. Before eventual integration, refresh main under the intended workflow, decide whether the small R-15 wording follow-up should remain separate, obtain scoped permission for any history rewrite, compare `git range-diff` after an authorized rebase, rerun affected checks and use the reviewed fast-forward workflow. Preserve colleague branches. Local structural fast-forward possibility is not approval to merge. If a decision needs clarification, wait for the user's answer; do not treat a question timeout as consent.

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

Churro recognition and the saved Churro3B/TrOCR dropdown are implemented from Wilhelm's `701dd9cc907b5fc51ded195e7a6cc38991898733` and `85151445810aacb04bcd442dab39f4493af9c11f`. New and existing settings missing `use_churro3b` default to Churro; saved false retains TrOCR. Controller reloads settings and snapshots selection at worker start, including queued/restarted jobs; running jobs keep their engine and printed jobs retain Kosmos. No DB/schema change or settings-file rewrite merely to read a missing key. Find the owning commit via `Semantic-ID: W-04` in its body.

All 400 candidate-stack unittest cases pass (370 prior + 22 Churro + eight settings/routing cases). Baseline development-stack verification also passes all 400 cases with one deliberate skip for the real tiny Qwen test requiring W-02's Transformers 5 stack (399 executed); development packages remain untouched. Coverage includes exact source prompts/parser (also AST-compared), source generation options/new-token slicing, boxes/unmapped extra lines, raw annotation versus editable language marking, all image/folder/PDF worker routes, failure without partial saves, cancellation boundaries, job-scoped CPU notices, actual review edits/Done/reload/text export and integrity persistence. A real tiny generated Qwen model and processor are saved/reloaded through the actual native local app loader and run bfloat16 CPU image inference; its test bounds random generation to two tokens/one beam for speed and does not establish pretrained quality or 800-token/four-beam parity. All source/test AST and whitespace checks pass. No model/fixture download, installed settings/job mutation, pickle/old UI/schema restoration, or development-venv upgrade. Historical TrOCR worker fixtures explicitly select TrOCR.

Source job-owned loading and bfloat16 on both devices remain here; W-05 owns per-page model lifetime, W-06 automatic CPU retry. Source's 8 GiB Churro estimate joins the existing resource policy (heuristic, not reservation). Existing fault fences and cancellable load lock are reused; inference errors retain page context/causes and abort the job. Images close explicitly. Native inspected Qwen architecture needs no remote code, so loads use `trust_remote_code=False` and `local_files_only=True`; global stdout/stderr filtering and the late source's broken unbound `os` initializer are not restored. Real pretrained generation/completeness/quality, GPU resource pressure/poisoned-CUDA behavior, native UI/Windows/Linux/Nuitka offline packaging remain open, with prior dependency/Qt/font/shutdown warnings. Churro upload/license follow-up remains in [TODO.md](TODO.md); no distribution permission is inferred. Next: W-05.

## W-03 delivery implementation, 2026-10-12

Implemented and tested; license/provenance follow-up deferred by user to [TODO.md](TODO.md). Locate the semantic commit via `Semantic-ID: W-03` in its body. Source: Wilhelm's `d01c958d1f50ab635977e1ad591c49836aac576c` (`Wilhelm <w.p.jostes@gmail.com>`). Fetch adds `textum-org/churro3b` at `resources/models/churro3b/`, pinned to inspected revision `2e9b52d8d8456f86f7b431e54e9a4f873d1ab773`; the three existing download declarations and ignore patterns remain unchanged. Linux/Windows builds explicitly include `transformers.models.qwen2_5_vl`, `qwen2_vl`, and `qwen2`, removing only their conflicting exclusions from both build scripts and the blocklist. Existing resources-directory bundling remains unchanged. Other Qwen families remain excluded.

The [public snapshot metadata](https://huggingface.co/api/models/textum-org/churro3b) lists config, generation config, processor config, tokenizer config/JSON, chat template and a single safetensors weight file (about 7.52 GB repository storage). Its [model config](https://huggingface.co/textum-org/churro3b/blob/2e9b52d8d8456f86f7b431e54e9a4f873d1ab773/config.json) selects Qwen2.5-VL with Transformers 5.10.2; its [processor config](https://huggingface.co/textum-org/churro3b/blob/2e9b52d8d8456f86f7b431e54e9a4f873d1ab773/processor_config.json) requires Qwen2-VL image/video processors, and tokenizer config selects Qwen2Tokenizer. Architecture alone does not establish weight licensing. No README/LICENSE or license metadata is present in this revision. User approved recording the missing license/provenance as a TODO rather than blocking the code commit. This does not confirm redistribution rights; resolve the [W-03 TODO](TODO.md) and required NOTICES before shipping weights. Real packaged/offline pretrained-model verification remains open.

The already-manifested `tests/test_model_delivery.py` adds four passing contracts: exact four download destinations/Churro revision/existing behavior, failure propagation, both build declarations/resources/exclusion consistency, and blocklist consistency. No downloads occur in tests; directories are temporary. No weights, tokenizer/config dumps, JPEG fixtures, pickle paths, application settings/DB/UI or development-venv changes are added. All 370 candidate-stack unittest cases pass (366 prior + four delivery tests). A synthetic Qwen2.5-VL processor/tokenizer saved and reloaded with local_files_only=True under HF_HUB_OFFLINE=1 successfully preprocesses a generated image; this is not a pretrained model or packaged-binary test. Bash syntax, AST parsing and whitespace checks pass; PowerShell/native Windows/Linux/Nuitka execution remains unverified. Temporary probe/logs are outside the repo under /tmp/textum-w03-Gh0WI6/.

## Objective and current state

Preserve all existing functionality of refactored `main` and all distinct intended functionality contributed by Richard and Wilhelm. Implement the assessed changes as a linear sequence of semantic commits on `integration/richard-wilhelm-port`, then rebase that sequence onto current `main` and merge by fast-forward through the normal reviewed PR workflow. Do not squash the series.

**Reset completed on 2026-10-01.** The previous prototype was removed before this series began. Preserve the user's `59c8178` macOS development-environment prerequisite and its `.gitignore` change, based on main `2a3ae6f`. Implementation started on 2026-10-08: P-01 planning documents are committed as `56f49c2`; R-01 now adds memory preflight to the existing loaders, not the reset prototype. The prototype's seven source files, tracked-file patch, and previous plan remain backed up locally under `agent-plans/richard-wilhelm-prototype-2026-10-01/`. That ignored directory is reference material, not approved implementation.

This document is the plan for assessing and implementing the port. The source-level inventory and architecture mapping are recorded in the assessment notes. The [semantic inventory](richard-wilhelm-semantic-inventory.md) defines the authoritative dependency-ordered commit series and implementation/verification status, superseding the original candidate table below. Product decisions are recorded in [the decision context](richard-wilhelm-decision-context.md). R-01 (`1dc72b1`), W-01 (`1198a79`), R-02 (`9b3550a`), R-08 (`58095d2`), R-03 (`36d7974`), R-04 (`64fb13a`), R-05 (`58fbe7e`), R-20 (`59c191c`), R-21 (`d8e6dfa`), I-01 (`cf8ae29`), R-06 (`57e169d`), R-07 (`cbd8eda`), R-09 (`95f9350`), R-18 (`1f2be06`), R-10 (`f70f159`) R-11 Kosmos context/truncation guards (`91a3a09`), R-12 Kosmos adaptive tiling (`cd3b4fc`), R-13 optional Markdown summary/full-result gating (`10d7a90`), R-14 printed text-region screening (`76d0368`) and R-16 completeness/recovery sidecars and job-list counts are implemented and tested. Churro automatic retry and real Windows/CUDA verification remain open.

The [proposed file manifest](richard-wilhelm-file-manifest.md) separates existing-file edits, new source/tests/docs, conditional edits, and explicitly excluded historical assets. Review it before implementation; update and explain any new path before adding it, and ask before ambiguous restoration or scope expansion.

Assessment started on 2026-10-01. Source-backed findings, candidate behavior IDs, current-main dispositions, merge reconciliation, and remaining decisions are recorded in [the assessment notes](richard-wilhelm-assessment-notes.md). A "port" disposition means missing behavior, not implementation status.

## 1. Establish the evidence and scope

### Source snapshots

These are the locally inspected tips; verify remote tips before freezing the implementation baseline.

| Source | Snapshot | Purpose |
| --- | --- | --- |
| Refactored Codeberg main | `2a3ae6f656cb7c2a57b3362afd40aa6234356ec6` | Architecture and existing functionality to preserve |
| Old SDU main, clone at `/Users/nils/SDU_TEXTUM` | `551b2c3d583faef12181c94aea4857d4a9177dc7` | Old-host source baseline |
| Codeberg equivalent for SDU application/scripts | `ffa80af7922d263ddd483e1330973c3c8f03808a` | Every tracked `app/` and `scripts/` blob matches the SDU tip |
| Richard's May snapshot | `b4ab04335f1491965d6d1e659270d3667c22e7eb` | Mixed snapshot containing additions and reversals of refactored files |
| Wilhelm before Richard's merge | `ed67362c073f1ebdb48de4672d8fe1f410407344` | Initial Churro series and per-page fallback |
| Richard's merge | `ddd1f41`, parents `2233f3c` and `ed67362` | Inspect resolution choices as well as both parents |
| Richard branch tip | `3b30b01fcc026371879a36e740ae8a0a06ae4036` | Final Richard-branch behavior |
| Wilhelm branch tip | `6ba7aadefaaf4f53b708cddd86bf0d554d8a332e` | Final Wilhelm-branch behavior |

`b4ab043` has only one parent, refactored `main`. Its history does not identify Richard's old working-tree base. The SDU baseline is available, but another deleted origin or local edits could account for some differences. Mark such attribution as uncertain rather than inventing an ancestor.

The SDU and `ffa80af` complete trees differ in README/model assets; their equality is verified only for `app/` and `scripts/`. Use the SDU tree itself for other paths.

Richard's branch contains Wilhelm's earlier commits through the merge. `3b30b01`, although on Richard's branch, is authored by Wilhelm. The two final Churro module blobs match; the whole branches do not.

### Assessment sequence — before application edits

1. Record worktree state and freeze the baseline/tip SHAs. Read applicable repository instructions. Keep unrelated user edits outside the integration series.
2. Enumerate **every changed path** across SDU, refactored main, Richard's May snapshot, each subsequent non-merge commit, the merge, and both final tips. Include build files, dependencies, settings, scripts, tests, docs, resources, and deletions.
3. For Richard's May snapshot, compare old SDU code to `b4ab043`, then compare both with refactored `main`. A raw `ffa80af..b4ab043` diff includes refactoring artifacts too; it is not automatically a pure Richard patch.
4. For Wilhelm's series, inspect parent-to-child patches from `9f83f27` through `ed67362`, and both later OOM commits. Read bodies and code, not just titles.
5. For Richard's later commits, inspect each against its actual parent. Do not compare `ed67362` directly to Richard's pre-merge commit and interpret all differences as Richard's additions.
6. Inspect `ddd1f41` against both parents, using a remerge diff where available. Identify behavior introduced, discarded, or modified during conflict resolution.
7. Reconcile both final tips. Count shared work once and record whether follow-up commits supersede earlier implementations. Intermediate bugs need not be recreated to reproduce history.
8. Trace each behavior from trigger through model/controller/storage/UI/export. Identify both intended functionality and bugs in the source implementation. Run small source probes where feasible; inability to run old code is an evidence limitation, not proof that a feature is unnecessary.
9. Map each behavior into current main and define observable acceptance checks. Resolve source conflicts and product choices that would change user-visible behavior before implementing the affected item.

**Deliverable:** a versioned semantic inventory with no unexplained changed paths or merge resolutions. Every relevant diff hunk must map to a behavior or a documented non-functional/history-only change. Commit messages alone cannot establish completeness.

## 2. Define the semantic inventory and parity requirements

Give every distinct behavior a stable ID (`R-...`, `W-...`, or a shared ID retaining both authors). Each inventory record must contain:

- Source commit(s), author(s), paths/functions, final source behavior, and attribution confidence.
- Concrete trigger and observable result, including defaults, settings, error behavior, fallback, persistence, UI messages, and export effects.
- What current main already does; evidence for any claimed equivalent implementation.
- Target modules and interfaces in the refactored architecture.
- Dependencies on other semantic changes.
- Acceptance scenarios, fixtures, required platforms/hardware, and comparison evidence.
- Disposition, planned commit title, implementation SHA, and verification status.
- Any deliberate implementation difference and proof that it preserves functionality, or the explicit decision needed if behavior conflicts.

Allowed dispositions:

| Disposition | Required evidence |
| --- | --- |
| Port | Missing behavior, defined target and tests |
| Already provided by main | Specific current code plus a matching acceptance scenario |
| Shared or superseded | Link to the final behavior's inventory ID and all contributing commits |
| Internal/storage adaptation | Same observable capability through current architecture; migration/round-trip checks where needed |
| Source defect | Record the intended behavior and regression test; fix while preserving the capability |
| Needs decision | State the conflict and impact; leave the affected item open |
| Non-functional artifact | Explain why it adds no capability, or where an equivalent resource/tool is supplied |

“Too hard,” “large diff,” or “old architecture” are not reasons to drop functionality. A missing implementation is not “excluded” just because the prototype omitted it.

### What 100% functionality means for this port

The target is current main's functionality plus the contributors' distinct intended capabilities, subject to main's deliberate removals and security fixes. It is not the union of every historical script, asset or implementation. It includes all input modes, model choices, line overlays, settings/defaults, cancellation/restart, errors/retries, metadata, diagnostics, review actions, export, and platform behavior.

Preserve the existing schema v2, immutable original annotations, line mapping and editable text, atomic result writes, cancellable model locks, job/page logging context, and virtualized job list. Extend their contracts where needed to carry new behavior. Check schema normalization, save/reload, review, and export so new integrity or skip metadata is not silently dropped.

Do not restore pickle dictionaries/loading or `txt2pickle.py` (deliberately removed in main `54e2dd6`), the 13 test JPEGs (deleted in `6f003cd`), or model weights. Preserve TXT-only dictionary loading and external model delivery. Use generated small inputs and opt-in external documents for testing; preserving a test scenario does not require recommitting old binaries.

Do not silently change Wilhelm's default model, discard Churro line boxes, reduce error visibility, alter retry semantics, or declare dependency upgrades unnecessary. Each needs an explicit comparison and resolution. OCR output need not be byte-identical where inference is nondeterministic, but any accepted output/quality tolerance must be documented with representative fixtures.

“100% preserved” is a completion criterion, not a claim available from syntax checks. Untested Windows/CUDA behavior remains an open gate.

## 3. Map behavior into the refactored architecture

| Area | Current owner | Integration requirement |
| --- | --- | --- |
| Scheduling and worker lifetime | `app/controller/job.py` | Preserve cancellation, startup recovery, thread lifecycle, refresh, logging; add resource/fault policies without duplicated state machines |
| Model resource choice and retry | OCR modules and a justified GPU utility | Distinguish no GPU, unsupported hardware, insufficient memory, recoverable OOM, and poisoned context; define per-page/per-job policy |
| Model-load coordination | `app/utils/model_lock.py` | Retain cancellable acquisition and bounded waits; verify release on every exit |
| OCR page contract | OCR modules → `build_fresh_page_result` | Preserve text, immutable annotations, boxes, page IDs, line mapping, errors, skip/recovery metadata |
| Persistence | `app/models/job_result.py`, `app/utils/file_io.py` | Extend validation/normalization intentionally; atomic writes and backwards-compatible loading |
| Job summaries and notices | `JobDB`, `JobSummary`, list model/delegate, job view | Surface fallback/integrity status in the current virtualized UI; preserve refresh/performance/accessibility |
| Review and export | `app/views/review.py`, `app/controller/export.py` | Preserve edits and overlays; implement skipped-page actions and metadata updates without data loss |
| Model settings and delivery | Settings, settings view, fetch/build scripts | Define defaults and existing-install migration; verify model/package/offline availability on supported platforms |
| Diagnostics and recovery scripts | `scripts/` and tests | Use current schema and safe job targeting; retain every useful audit/recovery capability |

For each inventory item, inspect actual callers and data flow before choosing a helper or abstraction. A common GPU helper is justified only by the assessed consumers; its presence in a source branch is not sufficient reason to copy its design.

## 4. Freeze a dependency-ordered commit series

The following is the **original candidate order**, retained as planning history. Use the finalized [semantic inventory](richard-wilhelm-semantic-inventory.md) instead: it replaces placeholders with concrete behaviors and combines superseded Churro recovery changes. These rows are not the execution checklist.

| Order / candidate | Source | Intended semantic boundary and dependency |
| --- | --- | --- |
| P-01 assessment record | Integration | Commit completed inventory, architecture mapping, test matrix, and finalized sequence |
| R-01 GPU resource preflight | `b4ab043` | Memory/resource-based device selection for existing OCR consumers, with tests of the policy and wiring |
| W-01 CUDA capability checks | `fc6782b` | Add supported-device decision to preflight; preserve legitimate CPU-only operation |
| R-02 GPU job scheduling | `b4ab043` | CUDA concurrency cap with queued/cancelled/live-worker cases; distinguish configured and effective limits |
| R-03 CUDA fault lifecycle | `b4ab043`, later fixes | Shared process fault handling and job-start/restart policy; classify recoverable versus fatal failures |
| R-04 YOLO recovery | May and `2233f3c` | Detection error propagation, CPU retry, dtype/resource cleanup; preserve existing segmentation |
| R-05 TrOCR lifetime | `b4ab043` | Per-page model lifetime/resource release while preserving line processing and cancellation |
| R-06 TrOCR recovery | May and `2233f3c` | CPU retries and page/job error semantics, including failed retries |
| R-07 Kosmos recovery | May and `2233f3c` | Device fallback and safe cleanup; preserve cancellation and page identity |
| R-08 Fallback visibility | May and September | Worker/controller event propagation and notices in existing job UI, connected to real fallback producers |
| R-09 Restart cleanup | `b4ab043` | Handle stale generated outputs without erasing inputs, edits, or unrelated jobs; preserve responsiveness |
| R-10 PDF render guard | `2233f3c` | Pixel-budget/DPI behavior for oversized PDF pages, including invalid configuration and extreme sizes |
| R-11 Kosmos token/truncation detection | May and September | Context budget, EOS handling, dtype correctness, and explicit incomplete-result errors |
| R-12 Kosmos adaptive tiling | `2233f3c` | Recovery attempts, tile coordinate offsets, reading order and overlap handling; depends on R-11 |
| R-13 Kosmos Markdown fallback | `2233f3c` | Optional fallback and explicit regionless/partial-output semantics; depends on R-11/R-12 |
| R-14 Printed-page screening | `2233f3c` | Text detection, skip decisions, feature flags, persisted reasons; depends on YOLO and schema mapping |
| R-15 Skipped-page review | `2233f3c` | Display skip reasons and rerun as text, preserving edits/page identity; depends on R-14 |
| R-16 Integrity reporting | `2233f3c` | Expected/actual counts, recovery events, persistence, job/review display; complete producer-to-consumer behavior |
| W-02 Churro dependency support | `9f83f27` | Resolve package requirements and compatibility with all existing models and Windows packaging |
| W-03 Churro model delivery | `d01c958` | Fetch/offline model availability and resource paths; include source/license implications as applicable |
| W-04 Churro recognition and selection | `701dd9c` | Runnable image/folder/PDF path with settings, original prompt, output parsing, boxes, schema v2, review/export, and defined default |
| W-05 Churro per-page lifetime | `ed67362` | Preserve per-page resource lifecycle and cancellation in load/processing; depends on W-04 |
| W-06 Churro CUDA CPU fallback | `ed67362` | Retry behavior and connected notices using shared policies; depends on W-05 and relevant R items |
| W-07 Churro OOM handling | `dce57c8`, `6ba7aad`, `3b30b01` | One final semantic OOM change, with provenance to both branch histories and CPU-failure checks |
| R-17 Operational diagnostics | May and September scripts | Split audit, reset, and manifest-summary capabilities into separate commits after assessing each; preserve safe targeting and schema compatibility |
| A-01 Remaining behavior | Any source | Add separately identified job UI, preview, startup/shutdown, config, build, or other behavior uncovered by the audit; this is not a catch-all implementation commit |
| A-02 Repository/dependency policy | `d8f33a2`, `ca1e023`, other assets | Resolve LFS/resource and license-tool behavior separately; preserve delivery/tooling rather than blindly restoring files |
| P-02 Final parity evidence | Integration | Record verified inventory closure and results; no feature implementation hidden in this commit |

The broad order is reliability for existing engines, printed-text recovery/integrity, then Churro support. Dependencies may move an individual item earlier. The inventory must replace the placeholder rows with concrete commits before implementation.

Notes for the assessment:

- `8515144` removes a debug print; use the final Churro behavior and record that cleanup as covered instead of adding and removing the print in new history.
- `ca1e023` says “Added dependency pip-licenses” but actually removes the requirement. Decide from tooling behavior, not its title.
- `ddd1f41` is a source merge, not a feature to reproduce as a new merge commit. Any unique resolution behavior needs its own inventory entry.
- Changes that merely preserve main's refactor are invariants, not newly credited Richard/Wilhelm features.

## 5. Rules for each semantic commit

A semantic commit has one independently explainable purpose. It includes all code, interfaces, tests, and documentation needed for that behavior to work at that point in the series. It may touch several layers. It must not expose a setting whose engine does not work or add a schema field that normalization drops.

Before implementing an item:

1. Confirm its inventory contract, dependencies, target files, defaults, and acceptance scenarios. Inspect main's history for these paths/behaviors, including deletions and renames. Record already-fixed or intentionally removed behavior; ask before any unclear restoration. Check added paths for forbidden assets/formats before committing.
2. Add a focused failing test or reproducible probe for missing behavior where practical. Establish that existing relevant behavior passes on main.
3. Implement the behavior in the current architecture. Use source patches as evidence and credit, not as authority to replace refactored files.
4. Run focused tests and relevant existing regressions. Inspect the diff for unrelated changes and source-branch reversals.
5. Stage explicit paths/hunks for this item only. Commit with its inventory ID and provenance; record validation and limitations.

Multiple old commits may have refined the **same behavior**; produce one final semantic commit citing all of them. Conversely, split a large old commit such as `2233f3c` into its independent behaviors. Do not combine unrelated changes solely because they share a file. A necessary internal prerequisite may get its own tested commit when it has a clear purpose; do not add speculative unused infrastructure.

Preserve original author attribution where the new commit principally ports that author's change; otherwise retain accurate authorship and use appropriate co-author attribution. Every commit body records, for example:

```text
fix(kosmos): recover truncated pages with adaptive tiling

Semantic-ID: R-12
Source-Commits: <full original SHA(s)>
Architecture: <how this uses the current page/schema contract>
Validation: <focused checks and actual result>
```

Do not invent identities or assign all work on Richard's branch to Richard. Amend/fix up mistakes into their owning semantic commit before final review so each final commit is usable. No blanket squash of the series.

Every commit carrying a revisit notice must start its subject with `[REVISIT] `. This currently applies to R-13 (Richard's opt-in Markdown summary fallback) W-03 (Churro weight license/provenance), W-06 (default-off allocator optimization pending benchmarks), and planned R-19 (Richard's synchronous CUDA startup default, kept for now). Include the concern and next evaluation step in each commit body, as specified in the semantic inventory; the prefix does not replace source provenance or validation.

## 6. Verification and parity gates

### Establish the baseline first

Set up a reproducible development/test environment using the repository's supported Python and package configuration. Record main's existing failures separately. Validate dependency changes against Kosmos, TrOCR, YOLO, and Churro; a Churro upgrade must not quietly break printed OCR.

Use tiny synthetic fixtures for deterministic logic tests and representative real documents for inference/quality comparisons. Preserve any indispensable source test capability without importing large binaries by default. Mocks can verify control flow but cannot establish hardware/model parity.

### Required behavior matrix

For every affected model and input mode, cover the applicable cases:

- Single image, image folder, PDF; normal/split pages; rotation; language postprocessing.
- Normal CPU and supported CUDA; no CUDA, unsupported GPU, insufficient VRAM, CUDA OOM, poisoned context, and failed CPU retry.
- Cancellation before start, during lock wait, between pages and during retry; restart after cancellation/error; startup recovery; concurrency/queue behavior.
- Empty/no-text pages, oversized PDF geometry, long/truncated text, repeated tile overlaps, regionless fallback, corrupt inputs, and partial results.
- Save/reload schema v2, old schema compatibility where currently supported, line boxes/maps, edits and annotations, done state, errors, skip/recovery/integrity metadata, and export.
- Settings/default migration, job notices/refresh, skipped-page rerun, diagnostic/reset scripts, packaged/offline model access, and Windows completion/shutdown.

Each inventory row lists which scenarios establish parity and the evidence location. Require actual Windows and relevant CUDA/model runs for platform claims; unavailable hardware leaves those specific gates pending. Do not mark them passed from compilation or mocks.

### Completion gate

All semantic IDs have an implementation commit or evidenced equivalent/superseded disposition. All current-main invariants and applicable parity scenarios pass. No unexplained source hunks, silent functionality omissions, unresolved decisions, or unreported runtime gaps remain.

## 7. Rebase and fast-forward delivery

1. Keep implementation on the feature branch, preserving both contributors' original branches.
2. Keep the finalized semantic series linear and reviewable. Audit each commit's scope and provenance, and verify the series at meaningful boundaries.
3. Once functional verification is complete, update the main reference and rebase **the new integration series** onto it. Resolve conflicts according to the inventory and refactored architecture.
4. Compare pre/post-rebase series with `git range-diff`; repeat checks affected by conflict resolutions or changes in main. Confirm main is an ancestor of the branch and the integration range has no merge commits.
5. Open/update the PR with the semantic inventory and parity evidence. Follow `CONTRIBUTING.md`: reviewed PR into main, no direct push to main.
6. Merge the reviewed series by fast-forward, retaining the semantic commits. If hosting settings do not allow that exact operation, resolve the repository workflow explicitly; do not silently choose squash or a merge commit.
7. Do not delete or rewrite colleagues' branches or close their PRs as an incidental part of the port.

## Effort estimate: coding agent plus human review

Planning estimate as of 2026-10-02, not a measured delivery promise: **40–70 hours of focused collaborative work** to implement, review and verify this scope. The inventory contains 35 proposed commits after excluding R-25 (including two documentation commits); several behaviors cut across worker lifecycle, schema, UI and multiple engines. Source assessment is already done and is not charged again here.

| Work | Focused session hours |
| --- | ---: |
| Agent-assisted implementation and focused tests, including commit boundaries/provenance | 18–28 |
| Human diff/design review and resulting correction loops | 8–12 |
| Hands-on GUI/OCR checks, Windows/CUDA recovery and packaged/offline runs, including debugging | 10–20 |
| Final regression checks, history cleanup/rebase and handoff evidence | 4–8 |
| Total | 40–68, rounded to 40–70 |

These are sequential work-session estimates, not a sum of agent compute time and human time for the same session. Expect roughly **12–22 hours of active human attention within that total**, principally review, test setup, qualitative OCR comparison and final approval. Agent automation can run unattended for part of the rest; actual human attention depends on how closely each change is reviewed.

Assumptions: one coding agent, incremental review, ready access to a Windows machine and a supported NVIDIA GPU, available model weights and representative documents, no substantial upstream model/API incompatibility, and no change in approved scope. macOS-only mocked tests cannot establish Windows/CUDA parity. Machine-only download/build/inference waits and coordination delays are excluded, so elapsed calendar time can be longer; budget about 5–9 full focused working days, not a commitment to consecutive days.

Largest uncertainties: Transformers/Churro compatibility and packaging, reliable poisoned-CUDA isolation versus ordinary OOM, and preservation of schema/edit/annotation state through retries and manual reprocessing. If model/build issues require substantial redesign, allow another **10–20 focused hours** rather than silently cutting checks. Re-estimate after the first GPU lifecycle commits and the first real packaged Churro run. A code-complete branch with mocks but without hardware checks is an intermediate milestone, not completed integration.

## Next action

**R-15 GPU decision implemented:** use one process-local FIFO admission gate shared by normal job workers and processed-page review OCR. Acquire before preprocessing/model loading and retain through cleanup; no GPU-capable overlap. Waiting is cancellable without a model-load timeout; CPU-only hosts and latched CUDA faults bypass serialization. Unknown availability serializes conservatively. FIFO is worker arrival order, not a second scheduler or strict ordering of every pending DB job. A normal worker may retain its existing running status while waiting for review; review explicitly shows Waiting for GPU. No settings/DB schema changes.

P-02 scoped local audit/documentation is recorded above for implementation tip e830acd; all planned feature ports are implemented and R-25 remains excluded. Next: human diff review and deliberate real-model/platform/license validation using TODO. No rebase/merge/push has occurred or is authorized by this audit. Refresh main and obtain scoped approval before any eventual history cleanup/integration; retain the documented R-15 wording-follow-up exception unless an authorized review decides otherwise. This is not a claim of full functional parity or shipping readiness.
