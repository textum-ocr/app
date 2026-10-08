# Richard and Wilhelm port: assessment notes

Status: source assessment and behavior decisions updated on 2026-10-02. The assessed semantic commit sequence is in [the inventory](richard-wilhelm-semantic-inventory.md); source context and user decisions are in [the decision context](richard-wilhelm-decision-context.md). Application implementation and runtime parity remain open. No application files have been changed in this assessment.

## Evidence and method

- Current integration branch points at `59c8178`, the user's `fix: allow running from dev env on macos` commit; `main` and `origin/main` remain at `2a3ae6f`. That existing commit adds Darwin torch/torchvision dependency markers and `.DS_Store` ignoring; preserve it as the prerequisite for this assessment environment. The tracked worktree is clean and the planning documents are untracked. This updates the earlier 2026-10-01 snapshot where HEAD equalled main and `.gitignore` was modified.
- Remote references verified over HTTPS on 2026-10-02: main `2a3ae6f`, Richard `3b30b01`, Wilhelm `6ba7aad`, matching the local source snapshots. SSH closed the connection; the first HTTPS approval review timed out, but the permitted retry succeeded. No fetch or remote mutation was performed.
- Old SDU clone: `/Users/nils/SDU_TEXTUM`, `HEAD=551b2c3`. Its tracked `app/` and `scripts/` blobs match Codeberg `ffa80af`, as verified previously. Its worktree contains an unrelated untracked `DELETEME`, which was not opened or changed.
- Richard's May `b4ab043` has one parent, refactored `main`. Later source sequence: `d8f33a2` → `ca1e023` → `2233f3c` → merge `ddd1f41` → `3b30b01`.
- Wilhelm's sequence after `b4ab043`: `9f83f27` → `701dd9c` → `8515144` → `fc6782b` → `d01c958` → `ed67362` → `dce57c8` → `6ba7aad`.
- Read-only comparisons used old SDU/`ffa80af`, `main`, `b4ab043`, commit parents, both merge parents, and both branch tips. On 2026-10-02, a shared disposable clone under `/private/tmp/textum-assessment-pKRba2/repo` allowed a complete `git show --remerge-diff ddd1f41`: its diff is empty. The synthetic merge reproduces the stored result, so there is no extra resolution behavior to port. The workspace `.git` was not changed.

The tables below separate **observed source behavior** from **integration disposition**. A disposition of "port" identifies missing functionality, not completed work. Nothing is marked implemented or runtime-verified.

## May snapshot: distinguishing additions from old-file replacements

Blob-ID comparison of `b4ab043` against SDU `551b2c3` and refactored `main`:

| Path group | Relationship | Assessment consequence |
| --- | --- | --- |
| `app/controller/export.py`, `app/models/job_db.py`, `app/models/settings.py`, `app/modules/postprocessing.py`, `app/modules/preprocessing.py`, `app/views/home_view.py`, `app/views/preview_widget.py`, `app/views/review.py`, `app/views/settings_view.py` | Identical to SDU blobs | May snapshot reverted these refactored files. Inspect old-only behavior against current main, but their wholesale diff is not evidence of newly added Richard functionality. |
| `app/controller/job.py`, `app/modules/kosmos.py`, `app/modules/trocr.py`, `app/modules/yolo_segmentation.py`, `app/views/job_control_view.py`, `textum.py`, `README.md` | Different from both old SDU and refactored main | Likely mix of Richard's additions, residual refactor changes, and reversals. Requires function-level attribution. |
| `app/utils/gpu_resource_manager.py`, `scripts/audit_broken_jobs.py` | Absent from old SDU and main, present in May snapshot | Candidate new functionality; inspect consumers and script safety. |
| `app/models/job_result.py`, `app/utils/file_io.py`, `app/utils/log_context.py`, `app/utils/model_lock.py`, `app/views/job_card_delegate.py`, `app/views/job_list_model.py`, `app/views/job_list_view.py`, `scripts/fetch_models.py`, `scripts/migrate_job_schema_v1_to_v2.py` | Same blob as main | Refactored files remained in the snapshot. Their presence does not mean the old worker/UI used them correctly. |
| Tracked model tokenizers/config files | Added to `b4ab043` relative to main | Resource delivery needs assessment. Raw repository size is not a semantic measure. |

One concrete inconsistency: the final Richard branch contains main's `app/models/job_result.py` (which expects wrapped schema v2), but its worker writes the raw OCR result list with `atomic_write_json` (`app/controller/job.py`, around line 341 at `3b30b01`). The Wilhelm tip writes the same raw list with `json.dump` (around line 229). The port must supply an explicit schema v2 adaptation through review and export; copying either worker would break current persistence behavior.

### Candidate May behaviors observed in source

| ID | Evidence | Observed behavior / open mapping question |
| --- | --- | --- |
| R-M01 | `b4ab043:app/utils/gpu_resource_manager.py`; Kosmos/TrOCR/YOLO loaders | Query GPU memory and estimate model needs before choosing CUDA; report CPU fallback. Need verify resource estimates, callback lifetime, model coverage, and current equivalents. |
| R-M02 | `b4ab043:app/controller/job.py` | Effective concurrency becomes one when CUDA is available; configured setting remains separate. Need evaluate CPU jobs sharing that limit, queued jobs, and already-running jobs. |
| R-M03 | same worker/controller | Detect a CUDA context fault, stop new jobs in-process, prompt restart. Need compare with later page-level CPU continuation: these policies may conflict. |
| R-M04 | worker, controller, old job view | Emit fallback reason per job and show it while running. Need map into current virtualized delegate/model and decide persistence/expiry. |
| R-M05 | worker | Remove previous processed-image directory and JSON before a restart, within the worker. Need inspect how to preserve existing edits and avoid deleting a good prior result if a retry fails. |
| R-M06 | old job view | Bulk restart cancelled/error jobs, targeted card refresh, and recovery of load-more button state. Need compare with current job view features and add only missing behavior. |
| R-M07 | Kosmos module | Guard generation token budget, detect missing EOS at cap, fail on OCR error, avoid cleanup exceptions on faulted CUDA. Need check current model API and page error contract. |
| R-M08 | TrOCR module | Resource preflight, per-page/per-line model lifetime, CUDA retry on CPU. Need preserve segmentation, boxes, language processing, cancellation. |
| R-M09 | YOLO module | Resource-aware CPU choice and propagation of CUDA detection errors for retry. Need verify both region and line detection call paths. |
| R-M10 | audit script | Detect unreadable JSON and OCR text matching error signatures, report previews, optionally quarantine/purge and mark error/requeue. Source skips absent JSON paths/files; it does **not** implement missing-result detection. Adapt to schema v2 and safe targeting. |
| R-M11 | old preview/home/review/postprocessing/textum diffs | Mixed old behavior, UI changes, corpus handling, CUDA environment settings. Need trace individual visible changes before accepting or dismissing them. |

## Wilhelm's branch: observed changes

| ID | Source commits | Observed behavior / open mapping question |
| --- | --- | --- |
| W01 | `9f83f27` | Upgrade `transformers` 4.56.1 → 5.10.2, `huggingface-hub` 0.34.4 → 1.26.1, plus `hf-xet`, `regex`, `tokenizers`. Need test all existing models/builds with these exact pins or find compatible equivalents. |
| W02 | `701dd9c` | Add Churro page transcription, prompt and output parsing, handwritten job routing, persisted `use_churro3b` setting and selector. Source defaults Churro on. Need map text/boxes/errors to schema v2 and check existing settings migration. |
| W03 | `701dd9c`, `8515144` | Source Churro prompt, cleanup of output tags, line segmentation/box assignment; later removal of one debug print. Check inference results and line-to-box relation rather than treating parser as cosmetic. |
| W04 | `fc6782b` | Reject CUDA devices whose compute capability is absent from PyTorch's supported architecture list; use CPU fallback. Need verify no-CUDA and architecture-query failure behavior. |
| W05 | `d01c958` | Fetch `textum-org/churro3b` into `resources/models/churro3b`. Check availability, local/offline packaging, and license/resource requirements. |
| W06 | `ed67362` | Move Churro model loading to per-page work, add CPU fallback after CUDA errors. Inspect lock, cleanup, cancellation, annotations, and the actual fallback helper name. |
| W07 | `dce57c8`, `6ba7aad`, `3b30b01` | Evolve CUDA OOM detection. Final branch module blobs are identical (`72b9039...`) and `3b30b01` is authored by Wilhelm. The final change also corrects a fallback helper call from `_run_churro3b_page_cpu_fallback` to `_run_churro3b_on_image_cpu_fallback`; this is functional, not just another OOM string. |

Wilhelm's `6ba7aad` and Richard branch's `3b30b01` make the same final five-line module change relative to their immediate predecessors. Count the final semantic behavior once, with both source histories recorded.

## Richard's September series: observed changes

| ID | Source commits | Observed behavior / open mapping question |
| --- | --- | --- |
| R-S01 | `d8f33a2` | Add LFS attributes for model formats. Decide based on current external model delivery and build/test needs. |
| R-S02 | `ca1e023` | Despite its title, removes `pip-licenses==5.5.5`; check license/build tooling before deciding disposition. |
| R-S03 | `2233f3c` preprocessing | Clamp PDF render DPI against a pixel budget; screen processed pages for printable text. These are independent behaviors, with separate tests. |
| R-S04 | `2233f3c` YOLO | Add text-region screening, class labels and CPU/CUDA recovery. Trace screening output into skipped page metadata and manual override. |
| R-S05 | `2233f3c` Kosmos | Fail fast on truncation, adaptive tile/retry/merge, optional regionless Markdown fallback, and full-result gating. Document feature flags/defaults and quality checks separately. |
| R-S06 | `2233f3c` Kosmos/TrOCR | Continue pages on CPU after a CUDA fault; retry failed page, maintain page order and reason. Reconcile with R-M03's stop-on-fault policy. |
| R-S07 | `2233f3c` worker | Generate metadata-only integrity summary beside job JSON; count pages, skips, fallback and tiling; write both payloads atomically. Needs schema v2 round-trip and stale-sidecar handling. |
| R-S08 | `2233f3c` review/job view | Show integrity/skip state, allow skipped page to be treated as text, expose fallback to users. Must be rebuilt on current virtualized job view and schema v2 editor. |
| R-S09 | `2233f3c` scripts/tests/docs | Adds reset/truncation and integrity-summary scripts, smoke probes, CPU/fallback tests, docs, pytest config, image fixtures and pickle dictionaries; deletes earlier audit script. Assess each tool and fixture separately. |
| R-S10 | `ddd1f41` | Merge restores Wilhelm's Churro/settings/dependency/fetch paths after `2233f3c` had removed the Churro module and setting. The merge result also retains Richard's integrity worker changes. Inspect seven changed paths against both parents for any unique resolution semantics. |

At Richard's final tip, the worker selects Churro by default (`use_churro3b=True`), records fallback events, writes raw OCR results plus an integrity sidecar, and retains the refactored schema module in the tree. This combination needs end-to-end contract tests before any source code is reused.

## Mapping against current main

These decisions follow source inspection of the changed files, **not** hardware or GUI execution. Port targets refer to current-main ownership; they do not authorize copying the old files wholesale.

| IDs / behavior | Current-main evidence and disposition | Target and minimum acceptance evidence |
| --- | --- | --- |
| R-M01, W04: GPU memory/capability preflight | No GPU manager or capability test in main. **Port**, but repair source's `cuda_is_capable()` call before its no-CUDA check: on CPU-only hosts it catches an exception and reports that as a fallback reason. Source manager also holds a mutable global fallback callback; concurrent jobs could receive each other's notices. | OCR loaders plus a stateless/per-call resource policy. Test CPU-only, unsupported architecture, query failure, low VRAM and concurrent callbacks. |
| R-M02: one CUDA job | Main uses configured `max_concurrent_jobs` without a CUDA cap. **Port** effective limit, not old `JobDB` or controller. | Current `JobController`; queued/start/cancel/reload tests, including CPU-only and device unavailable transitions. |
| R-M03, R-S06: CUDA fault policy | Neither global poison state nor page-level CPU continuation exists in main. **Port with user decision**: after poisoned CUDA, continue current and subsequent jobs on CPU until app restart and show a persistent restart notice. Recoverable OOM/unsupported hardware is classified separately. | Central error classification; prove page retry, failed CPU retry, persistent poisoned-context restart notice, and subsequent jobs avoiding every CUDA query/load/cleanup. |
| R-M04: fallback notice | Main has no CPU fallback signal/card state. **Port** event and display, not the old widget list. | Controller → `JobSummary`/list model/delegate or a separate keyed transient state → job view; test notice survives refresh while running and clears on finish. |
| R-M05: stale-output cleanup | Main single-job restart already trashes prior result/images before requeue, but source worker also cleans at actual run time. **Port missing worker cleanup**. User chose to discard previous results on restart, including if the new attempt fails; do not implement the previously proposed backup-until-success policy. Source silently ignores deletion failures, which can leave stale output. | Job worker/restart flow; test discarded prior results/edits, stale images/sidecar cleanup, failure visibility, active-worker coordination and no deletion outside validated job paths. |
| R-M06: bulk restart and card updates | Main has single restart and `_on_jobs_load_failed`/`_apply_jobs_snapshot` restore load-more state. Old view's load-more fix is **already provided**. Bulk requeue of cancelled/**error** jobs is **port**; old targeted card replacement is an **internal adaptation** to the virtualized model. | Current job view + DB/controller; test batch statuses, queue cap, stable scroll, no full-list rebuild, load-more error recovery. |
| R-M07, R-S05: Kosmos generation | Main lacks May token budget/EOS/fail-fast and September adaptive tile/Markdown features. **Port** as distinct semantics. Source defaults: truncation tiling on, Markdown fallback off, full-result requirement on. User chose to include the source's optional **summary** prompt and put a notice to revisit it in its owning commit. | Kosmos and v2 page metadata; test long pages, tile coordinate/order/overlap, terminal truncation, explicit summary/partial labels, flag combinations, cancellation and errors. |
| R-M08, R-S06: TrOCR lifetime/retry | Main has model locking and cancellation but not source's preflight, per-page cleanup or CPU retry. **Port**, retaining current line boxes, immutable annotations and stop callback. | TrOCR + model lock; test each input type, CUDA error then CPU success/failure, page order, cancellation while waiting/loading. |
| R-M09, R-S04: YOLO | Main lacks GPU preflight/retry and printed-page region screening. **Port** these separately. Source introduces result class labels, also useful to screening. | YOLO detector/segmenter; test region and line paths, unsupported GPU, CPU retry, tiny/empty regions and false-negative review override. |
| R-M10, R-S09: diagnostics | Main has no audit/quarantine, truncation reset or integrity summary tool. **Port distinct operational capabilities**, adapt paths/schema and make dangerous modes explicit. September removes May audit script, but deletion does not make corruption detection unnecessary. | Separate scripts/tests; default read-only, scoped job IDs, validation of DB/artifact paths, schema-v2 understanding and dry-run tests. |
| R-M11: old UI/storage/startup | The nine byte-identical SDU replacements are **regression-only**, except old behavior already otherwise inventoried. Main has schema-v2 export/review and live line maps, `JobSummary`/virtualized list, debug setting, lazy preview of every folder/PDF page, current docs link, and immediate refresh after starting. May old files remove these. | Preserve main; regression tests around review edits/export, large folders, debug logging, Windows data path, and refresh. Do not port the old UI files. |
| R-S03: PDF DPI guard | Main renders at requested DPI without pixel-budget clamp. **Port**. Source defaults to 80M pixels via `TEXTUM_PDF_RENDER_MAX_PIXELS`, minimum 72 DPI; that minimum may still exceed the cap for extreme pages. | Preprocessing; geometry/math tests and bounded render check on oversized pages. |
| R-S04/R-S08: printed skip and manual override | Main has no skipped-page status or rerun action. **Port** on v2 pages, with careful false-negative recovery. Source screening is on by default via `TEXTUM_PRINTED_TEXT_SCREENING` and Kosmos preflight via `TEXTUM_PRINTED_TEXT_PREFLIGHT`; source review reruns synchronously in the UI method. | YOLO → preprocessing/Kosmos → v2 → review/export; test skip reason, forced OCR, preservation of edited pages, UI responsiveness and export of skipped pages. |
| R-S07/R-S08: integrity | Main has no sidecar or UI badge. **Port** count/flags and read-only summary, but adapt source's raw-list `text`/`with_regions` counting and review rewrite to wrapped v2 `lines`/`original_annotated`. | Worker/schema/sidecar/job UI/review; atomic result and sidecar updates, stale-sidecar tests, counts after manual override. |
| W01–W07: Churro | No Churro engine, setting, fetch path or dependency pins in main. **Port** model, prompt/parser, line boxing, selection, delivery, per-page lifetime, CUDA recovery and final OOM fix. `8515144` debug-print removal and duplicate final OOM commits are **shared/superseded**, not new standalone features. | Existing OCR page contract and v2, settings migration, fetch/build, review/export; real samples plus CPU/CUDA and offline tests. |
| R-S01/R-S02: repository policy | **Port** the LFS attributes as their own repository-policy change; continue existing external model delivery. Keep `pip-licenses`: `NOTICES.md:35` documents using it to generate the license report, so the source's deletion conflicts with an existing capability. No separate application feature is gained by that deletion. | Model fetch/build checks and preserved license-report tooling; do not add weights to Git or discard notices-generation support. |

### Current-main invariants that source branches would undo

- `app/models/job_result.py` accepts **only wrapped v2**. `normalize_v2_job_payload()` reconstructs each page with only `page_id`, `image_path`, `done`, `lines`, `line_map`, `original_annotated`; all source `status`, `skipped`, `skip_details`, `manual_override`, `error`, `tiling_recovery`, `md_fallback`, etc. would be lost on load. A v2 schema extension and round-trip tests are prerequisite for skip, recovery and integrity features. Legacy v1 requires the existing migration script; raw-list output from either branch tip is invalid here.
- Current `app/views/review.py` maintains editable lines and live mapping back to immutable OCR annotations. The May SDU restoration removes these, uses v1 pages and old asynchronous image-loading behavior. September's manual rerun overwrites a raw-list page by index and must be redesigned to avoid destroying edits or blocking the Qt UI thread.
- Main `app/controller/export.py` reads v2 `pages[*].lines`, while May restores old `text` parsing. Main `app/modules/postprocessing.py` loads TXT dictionaries and marks only editable lines, not immutable annotations; September's three pickle dictionaries and `txt2pickle.py` are an alternative cache/format, not evidence that TXT delivery is broken.
- Main `app/models/job_db.py` exposes `JobSummary`, summary pagination and running count for `JobListModel`/`JobCardDelegate`; May restores an older DB that drops these. Current main has a Windows `LOCALAPPDATA` fallback, debug logging toggle/rotating log, lazy preview, and the post-start refresh. May's old `PrimaryPushButton` checked state was specifically removed in main's `18bff1a`; its docs link points back to the old site. `textum.py`'s only genuinely new May startup settings are `CUDA_LAUNCH_BLOCKING=1` and `CUDA_DEVICE_ORDER=PCI_BUS_ID`; the former synchronizes CUDA for debugging and may slow OCR. The user approved keeping it for now, with a `[REVISIT] ` commit subject and a performance/default follow-up notice (R-19). May's shutdown call imports a nonexistent `force_cleanup_kosmos_model` and swallows the error.
- May's old preprocessing path saves an RGB array with `cv2.imwrite` without main's RGB→BGR conversion, a likely color regression. Its rotation log lines were already present on old SDU and are not a new Richard feature.

### Merge and final-tip reconciliation

`ddd1f41` differs from Richard parent `2233f3c` in exactly seven paths: `app/controller/job.py`, `app/models/settings.py`, `app/modules/churro3b.py`, `app/utils/gpu_resource_manager.py`, `app/views/settings_view.py`, `requirements.txt`, `scripts/fetch_models.py`. The worker diff restores Churro routing/setting in all three input modes; the other six paths restore Wilhelm's Churro model, memory estimate/capability check, selector, dependencies and fetch entry. Comparing with Wilhelm parent `ed67362`, the worker diff adds Richard's metadata-only integrity builder/fallback-event count and atomic sidecar write. The full remerge diff now verifies that no extra conflict-resolution change was introduced. The merge inherits raw result-list persistence and the old review/schema contract; the later identical final Churro fix repairs the fallback helper/OOM match but leaves the additional defects below.

## Changed-path coverage and artifacts

| Source path group | Coverage / disposition |
| --- | --- |
| May nine SDU-identical application files | Reviewed as refactor rollback above; retain main semantics. |
| May seven mixed files | Job worker/controller → R-M02–05 and schema adaptation; Kosmos/TrOCR/YOLO → R-M01,07–09; job view → R-M04/06; `textum.py` → CUDA startup/debug caveat; README → old-host move notice/model setup already represented by current Codeberg README/fetch workflow. |
| May GPU manager and audit script | R-M01 and R-M10; do not reuse callback singleton or destructive defaults unchanged. |
| May model config/tokenizer files | Model-delivery validation under R-S01/W05; actual weights remain external. |
| September `.gitattributes`, `requirements.txt`, docs, `pytest.ini` | LFS/tooling and dependency policy; CPU-fallback docs/test runner must be adapted to final behavior and current schema. |
| September `resources/TEST_HTR/*.jpg`, `resources/words/*.pkl` | **Exclude** both: main deliberately deleted these images in `6f003cd` and replaced pickle corpora with TXT in `54e2dd6`. Preserve useful testing through generated inputs/external documents and existing TXT corpus delivery. |
| September `scripts/reset_jobs_with_final_truncation.py`, `summarize_integrity_manifest.py`, `smoke_kosmos_synth.py`, `smoke_kosmos_truncation_recovery.py`, `txt2pickle.py`, and removed `audit_broken_jobs.py` | Operational reset, read-only integrity reporting, Kosmos probes, dictionary conversion, and lost corruption audit are distinct items. Reset script directly updates `jobs.db` with no dry-run and assumes `%LOCALAPPDATA%`; it needs a safe, cross-platform redesign. Integrity summary reads only sidecars and prints IDs, not OCR text. |
| September `test_resource_management.py`, `tests/test_cpu_fallback.py`, `tests/test_cuda_cpu_retry.py`, `tests/test_kosmos_fail_fast.py`, `tests/__init__.py` | Behavior probes to port/adapt, not proof of passing parity on current main. Main `tests/test_line_tracking.py` remains an invariant. |
| Wilhelm requirements/settings/view/worker/Churro/GPU/fetch files | W01–W07; seven merge paths reconciled above. Both final tips share the Churro module blob, but Richard tip additionally has September behaviors and artifacts. |

## Follow-up findings and verification, 2026-10-02

The previous pass mapped broad areas but did not finish checking their actual contracts. The probes below close specific gaps; they do not establish OCR quality or hardware parity.

| Finding | Evidence | Owning semantic work |
| --- | --- | --- |
| Churro fails at import | Executing its first two statements reproduces `NameError: name 'os' is not defined`: it imports names from `os` but calls `os.environ` before importing `os`. The controller eagerly imports Churro, so this can prevent application startup even when TrOCR is selected. | Churro recognition/selection commit must pass real import smoke. |
| Churro hides returned errors | A probe of `_process_page_info` with an OCR result containing `error='decode failed'` produces `error=None` in the final page. | Preserve errors in the Churro page contract and job outcome. |
| Churro CPU recovery loses boxes | A successful `_run_churro3b_on_image_cpu_fallback` retains the original CUDA fault in `error` and returns no `with_regions`; later pages attempt CUDA again, and unguarded `empty_cache()` can fail in `finally`. | One final Churro CUDA/OOM recovery commit: normal boxing pipeline, recovered event instead of active error, process CPU policy, safe cleanup. |
| TrOCR can swallow a line CUDA error | `_run_trocr_on_image` rethrows CUDA, but `_run_trocr_on_line` catches it and returns error text without a structured error; `_run_trocr_on_lines` then reports `error=None`. This undermines later page retry/fail-fast. | TrOCR failure-propagation and CPU-retry commits, retaining current cancellation/annotation behavior. |
| GPU callback belongs to the first job | A probe of `get_gpu_manager(first_callback)` then `get_gpu_manager(second_callback)` shows the second manager still holds the first callback. | Preflight with per-call/job-owned notification, no shared worker closure. |
| Crop dedupe can remove real text | A probe gives two same-text regions at the same y but different x; `_merge_kosmos_tile_results` drops one. Mixed regionful/regionless tiles also risk losing text when the final regional list replaces accumulated raw text. | Adaptive tiling tests must preserve real repeated text and all crop contents. |
| PDF cap is not a hard bound | The actual nested source guard returns minimum 72 DPI for a 10,000×10,000-point page, producing 100M pixels despite the 80M budget. Invalid budgets can also bypass the guard. | Render guard must enforce the intended bound and preserve normal requested DPI/RGB. |
| Markdown recovery has a reachability problem | The `<md>` generation path returns `md_truncated=True` but no error; the helper checks error strings before trying Markdown crops. Thus ordinary capped Markdown can bypass those retries. | Summary fallback must expose truncation and handle its optional crop attempts deliberately; full-result enforcement must still reject it. |
| Current v2 normalization drops metadata | A constructed skipped v2 page loses `skipped`, `skip_details` and `manual_override` when normalized. | Schema/consumer adaptation before persisted skip/recovery/integrity features. |
| Integrity refresh can erase history | Source review sets expected count to `len(data)` and passes empty fallback events when rebuilding the sidecar; two atomic writes are individually atomic, not one transaction. | Preserve independent expected counts and events, identify stale/mismatched sidecars, update manual override without resetting history. |
| Build scripts exclude Churro's declared model family | `build.sh`, `build_and_run.ps1`, and `scripts/blocklist.conf` exclude `transformers.models.qwen2_5_vl` and `qwen2_vl`; the source comments identify Churro as Qwen2.5-VL. Actual fetched model config still needs confirmation before choosing the final include set. | Churro delivery/packaging commit and real packaged import/inference tests. |
| Old smoke-test “recovery off” is not off | `smoke_kosmos_truncation_recovery._run_once(enable_recovery=False)` removes the recovery env var, whose default is **on**; the next run also enables Markdown fallback without changing full-result enforcement. | Port the smoke capability with explicit controlled settings and meaningful assertions. |
| Contributor tests overstate coverage | `tests/test_cpu_fallback.py` often checks method existence, source substrings, or that a signal exists; some recorded emissions are never asserted. `test_resource_management.py` logs string searches and prints success rather than testing key behaviors. | Attach real behavior assertions to each semantic commit; retain useful mocked retry/truncation scenarios. |

Dictionary comparison used `pickletools.genops` to read data opcodes, **without unpickling/executing the branch files**. No global/reduce/object-construction opcodes were found. All three sets exactly match current TXT contents:

| Corpus | Distinct words in both formats | Source pickle bytes | Disposition |
| --- | ---: | ---: | --- |
| DE | 1,340,043 | 20,446,163 | Content already provided by main's TXT/cache path. |
| EN | 3,210,850 | 40,787,498 | Content already provided by main's TXT/cache path. |
| NL | 1,919,531 | 27,587,923 | Content already provided by main's TXT/cache path. |

**Corrected disposition after checking main history:** do not restore `txt2pickle.py` or pickle corpora/loading. Main `54e2dd6` explicitly deleted the converter as part of the TXT migration; the user confirms its security intent. Main `6f003cd` explicitly deleted all 13 `TEST_HTR` JPEGs now present on the source branch. Do not recommit them. Preserve useful scenarios through generated tiny inputs and opt-in external document paths, not old binary assets. This supersedes the earlier plan to retain the converter/images.

Baseline: `.venv-macos` provides Python 3.12.14, torch 2.8.0, transformers 4.56.1, Hub 0.34.4, tokenizers 0.22.0 and PySide6 6.9.2. `.venv-macos/bin/python -B -m unittest discover -s tests -p 'test_*.py' -v` passed all **24 existing tests**. `pytest` is absent, but that does not prevent this existing unittest suite from running. The old `.venv-linux` points at a Linux interpreter and is not the macOS execution environment.

Dependency resolution: a temporary candidate applies Wilhelm's five changed pins (transformers 5.10.2, Hub 1.26.1, hf-xet 1.6.0, regex 2026.7.19, tokenizers 0.22.2) to current requirements while retaining Darwin torch markers and `pip-licenses`. `uv pip compile` resolved it for macOS Python 3.12 and Linux Python 3.13. The Windows Python 3.12 check stopped on a PySide6 wheel-metadata transport timeout; this is an **unverified check**, not evidence of a dependency conflict. No packages in the project's `.venv-macos` were upgraded. Official release references: [Transformers 5.10.2](https://pypi.org/project/transformers/5.10.2/), [Hub 1.26.1](https://pypi.org/project/huggingface-hub/1.26.1/). Resolution alone does not establish existing-model API, OCR-quality, or build compatibility.

## Assessment outcome and remaining execution gates

User behavior decisions are recorded in [the decision context](richard-wilhelm-decision-context.md). Churro defaults to on through the saved dropdown; poisoned CUDA switches the process to CPU with a restart notice; restarting discards previous results; Richard's summary fallback stays optional/default-off and its owning commit must include the requested revisit notice. Preserve source screening thresholds/defaults and manual override, external model delivery, and main's license-report workflow. Diagnostics retain explicit apply/purge choices with correct job targeting; these routine adaptations do not require another product choice.

CUDA startup decision: keep Richard's `CUDA_LAUNCH_BLOCKING=1` default for now, respecting explicit environment overrides. Its R-19 commit must record the performance/debugging trade-off and revisit the default after benchmarking. Both R-19 and the Markdown fallback R-13 must start their commit subjects with `[REVISIT] `; apply this prefix to any other commit carrying a revisit notice. No application code was changed to implement this decision.

The dependency-ordered semantic sequence and source-ID mapping are in [the inventory](richard-wilhelm-semantic-inventory.md). Assessment/planning is ready for implementation review. No source feature is implemented by these documents or probes. Contributor test adaptation, actual model fetch/config/license inspection, API/inference comparison, Windows/CUDA execution, and packaged/offline verification are **implementation and parity gates**, with the Windows resolver transport retry still pending. They are no longer presented as five unanswered product decisions.
