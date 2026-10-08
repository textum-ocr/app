# Richard–Wilhelm port: assessed semantic inventory

Updated 2026-10-08. This is the implementation sequence produced by the source assessment. Each implementation row is one semantic commit, including its tests and necessary consumers. P-01 is committed as `56f49c2`, R-01 as `1dc72b1`, W-01 as `1198a79`, R-02 as `9b3550a`, R-08 as `58095d2`, R-03 as `36d7974`, R-04 as `64fb13a`, R-05 as `58fbe7e`, R-20 as `59c192c`, R-21 as `d8e6dfa`, I-01 as `cf8ae29`, and R-06 as `57e169d`. R-07 Kosmos CPU retry is implemented and tested in the commit carrying searchable `Semantic-ID: R-07` in its body. Churro automatic retry remains W-06. All other feature rows remain unimplemented. Original source commits that refine the same capability are represented by its final behavior, with all provenance retained.

R-07 verification on 2026-10-08: all 206 unittest cases pass (192 prior + 14 new Kosmos retry methods). Richard's `2233f3c` policy is adapted to a shared job-owned model in all three input modes. A GPU page CUDA/OOM failure unwinds outside its handler, drops model/processor references, collects unreachable allocations and loads fresh float32 CPU weights through the cancellable lock. The current page retries once, preserving ID/path/language/raw annotations/line maps, with a typed successful `cpu_retry` event and no active error. Remaining pages retain the CPU model and do not invent recovery events. Periodic/final cleanup targets the current model; application CPU paths bypass CUDA queries/cache/transfers, and poisoned-context cleanup remains fenced.

Tests cover page N, six-page order/periodic cleanup, failed generation/reload, weak-reference release before replacement loading, wrapped error context, forced-CPU preflight and scoped notices, cancellation before reload/while waiting/after loading/during retry, OOM job locality versus process poison, and actual worker save/load or failure without partial writes across all three printed routes. Initial model-load failures and already-CPU page failures stay fail-fast as in the source; they do not enter the page retry loop. Existing non-CUDA errors, annotation/language/image closure and cancellation-prefix contracts remain green. AST parsing and `git diff --check` pass. Only approved existing Kosmos/test paths and README/five status docs change; no assets, schema/dependency/old UI/security regressions or third-party patches are added. No real CUDA/Windows/weights, VRAM-pressure, OCR-quality or packaged parity claim; prior dependency/font/Qt shutdown warnings remain. Next: R-09 stale-output restart cleanup. Identify this commit using `git log --fixed-strings --grep='Semantic-ID: R-07'`.

Read this alongside [the assessment evidence](richard-wilhelm-assessment-notes.md), [source context and decisions](richard-wilhelm-decision-context.md), and [integration workflow](richard-wilhelm-integration-plan.md).

R-06 verification on 2026-10-08: all 192 unittest cases pass (178 prior + 14 new TrOCR retry methods). A complete attempt owns fresh YOLO segmentation/full-image fallback and page-owned TrOCR recognition. CUDA/OOM failure gets exactly one forced-CPU retry of the full page, after leaving the exception handler and collecting unreachable failed-attempt references. Remaining pages in that job force both detector/recognition loaders onto CPU. Failed-attempt text is discarded; successful retry retains page ID/order/raw boxes/line maps and a typed `cpu_retry` recovery event with reason/device/succeeded, without an active error. Later CPU pages do not invent recovery events.

Tests cover segmentation and mid-line faults, partial model/processor load, exception/reference release before retry, failed CPU attempts (both reasons retained), job-local OOM preference versus sticky process poison, forced-loader float32/query bypass/scoped notices, cancellation after fault/during CPU segmentation/load-lock wait, full-image/debug-output paths and all three actual worker input modes writing/reloading recovery metadata. Actual installed YOLO segmentation/loader code, with offline detector doubles, covers both region and line GPU failures and fresh CPU loading of both detectors. Prior non-CUDA fail-fast and cancellation/annotation tests remain green; the prior no-retry OOM assertion now expects one failed CPU retry, and the preflight lock test double accepts the new keyword.

Only approved TrOCR/two test paths and README/status documents change. No schema/dependencies/assets/pickles/old widgets or third-party patches are added. Library-internal availability checks retain the approved exception; application forced CPU paths do not query/operate on CUDA, and poison skips cleanup. No real weights, CUDA/Windows, OCR-quality, memory-pressure or packaged parity test was performed; existing dependency/font/Qt shutdown warnings remain. GPU cleanup during exception unwinding can still encounter traceback-held allocations; CPU retry starts after unwinding/collection, and hardware VRAM release is not claimed. Next: R-07 Kosmos CPU retry. Identify the commit through searchable `Semantic-ID: R-06` in its body.

R-21 verification on 2026-10-08: all 163 tests pass (151 previous + 12 Kosmos cases). Image/PIL inference exceptions retain original causes; all three input modes share a checked page helper that rejects structured errors, adds page index/ID/path context and restores log context in `finally`. Unrecovered errors abort instead of returning successful prefixes. Actual printed worker/controller consumers mark the DB job error with contextual failure, no completion signal and no result write. No consumer source edit is needed.

Tests retain successful page order/annotations/maps/language, cancellation and existing cleanup, including image closure, original-error preservation when cleanup fails, no GPU cleanup after poison, and OOM classification without poisoning. Encoder/transfer/generation/decode/postprocessing failures, second-page failures, structured errors and genuine error-like recognized text are covered. No assets/schema/dependencies or obsolete snapshots are added. Real models, Windows/CUDA and packaged parity remain unverified; existing dependency/font/Qt shutdown warnings persist. Automatic retries remain R-07 and token/EOS/tiling changes R-11/R-12. Next is I-01 persisted diagnostics. Resolve this commit with `git log --fixed-strings --grep='Semantic-ID: R-21'`.

For path-level review, use the [proposed file manifest](richard-wilhelm-file-manifest.md). It distinguishes required and conditional edits, proposed new test/helper filenames, and explicit exclusions. No whole source-branch file/resource restoration is authorized by this inventory.

## Baselines and attribution

- Preserve the refactored application at main `2a3ae6f656cb7c2a57b3362afd40aa6234356ec6` and the existing feature-branch macOS prerequisite `59c8178bd49ecbe83340ddfd4271aacaec9b4831`.
- Richard source: May `b4ab043`, September `d8f33a2`, `ca1e023`, `2233f3c`, merge `ddd1f41`, final `3b30b01`.
- Wilhelm source: `9f83f27`, `701dd9c`, `8515144`, `fc6782b`, `d01c958`, `ed67362`, `dce57c8`, `6ba7aad`; `3b30b01` is also authored by Wilhelm. Richard's final branch includes the earlier Wilhelm series; do not attribute all changes on that branch to Richard.
- Remote tips match these snapshots as verified over HTTPS on 2026-10-02. A complete remerge comparison in a disposable clone found no additional merge-resolution behavior.
- Existing test baseline: all 24 discovered unittest cases pass in `.venv-macos` (Python 3.12.14). Dependency pins resolve for macOS 3.12 and Linux 3.13; Windows resolution still needs a retry after a metadata-download timeout. No model or CUDA parity is claimed.

## Behavior decisions

| Contract | Decision |
| --- | --- |
| Handwritten selection | Retain Wilhelm's saved Churro/TrOCR dropdown. Missing `use_churro3b` selects Churro for new and existing settings; explicit `False` selects TrOCR. Read the global setting at job start, as the source does. Missing Churro weights must produce a clear error rather than silently changing the model. |
| CUDA context fault | Continue on CPU and display a persistent app-restart notice. Poisoned CUDA disables Textum-controlled CUDA queries and GPU operations/transfers/cleanup for the process; later jobs may still start on CPU. User clarification 2026-10-08 permits library-internal availability checks, not GPU operations. Distinguish this from recoverable OOM and unsupported hardware. Engine retries remain their own items. |
| Restart results | Discard the job's previous generated results/edits on restart. No backup-until-success policy. Scope cleanup to that job and coordinate with any still-exiting worker. |
| Printed-page screening | Preserve source defaults and thresholds: preprocessing screening and Kosmos skip preflight on; region confidence 0.5, minimum area ratio 0.0025 and minimum short side 24 px. Detection failure allows OCR instead of silently skipping. Forced page OCR remains available. |
| Kosmos truncation | Preserve source context-budget/EOS detection and enabled-by-default adaptive tiling. Do not mark unrecovered output complete. |
| Optional Markdown fallback | Include Richard's summary prompt; default off. `TEXTUM_REQUIRE_FULL_RESULTS` defaults on and rejects summary/truncated output. When explicitly allowed, display its summary/partial status and absent boxes. The owning commit must contain the user's revisit notice. |
| Resources and licenses | Continue external model delivery and TXT-only dictionaries. Do not restore pickle corpora, pickle loading, `txt2pickle.py`, or the deleted test JPEGs. Use generated test inputs and opt-in external documents. Port model LFS patterns without committing weights; keep `pip-licenses` for existing notices generation. |
| CUDA launch blocking | Keep Richard's `CUDA_LAUNCH_BLOCKING=1` default for now, preserving explicit environment overrides. R-19 must carry a `[REVISIT] ` subject and a body notice about the performance/debugging trade-off. |

## Ordered semantic commits

The sequence is ordered by working dependencies: resource selection and observable fallback first; error propagation before retry; persisted diagnostics before skip/summary/integrity; Churro delivery before its selectable engine. A row's tests are part of that row's commit. Do not postpone all tests to a final catch-all commit.

| Order | ID and proposed commit title | Provenance | Dependency and scope |
| ---: | --- | --- | --- |
| 1 | P-01 `docs: record Richard–Wilhelm semantic port assessment` | Integration assessment | Commit the assessment, decision context, inventory and workflow; preserve the user's existing macOS prerequisite. |
| 2 | R-01 `feat(ocr): choose CPU when GPU memory cannot fit a model` | Richard, `b4ab043`; R-M01 | Wire preflight into existing Kosmos, TrOCR and both YOLO loaders. Keep model/activation/safety estimates explicit and testable; callbacks belong to the current job. |
| 3 | W-01 `fix(cuda): fall back on unsupported GPU capability` | Wilhelm, `fc6782b`; W04 | R-01. Handle no CUDA before architecture queries; verify supported-device matching and query failures. Preserve a useful fallback reason. |
| 4 | R-02 `fix(jobs): limit concurrent CUDA jobs` | Richard, `b4ab043`; R-M02 | R-01. Separate configured concurrency from effective CUDA limit of one. CPU-only mode, including process fault mode, uses the configured limit. |
| 5 | R-08 `feat(jobs): show per-job CPU fallback reasons` | Richard, `b4ab043`, `2233f3c`; R-M04 | R-01/W-01 provide live producers. Add controller events, per-job notices and running-job summary in the virtualized model/delegate/view; clear transient notices when no longer running. |
| 6 | R-03 `fix(cuda): continue jobs on CPU after a context fault` | Richard, `b4ab043`, `2233f3c`; R-M03/R-S06; user policy | R-01/R-02/R-08. Add process-level fault state and restart notice, connect real error paths, and prevent later CUDA use. Engine-specific page retries are added below. |
| 7 | R-04 `fix(yolo): propagate CUDA failures and support CPU retry` | Richard, `b4ab043`, `2233f3c`; R-M09/R-S04 | R-03. Region and line detection keep correct RGB/precision/crops and class labels; preserve non-CUDA error behavior and safe resource cleanup. |
| 8 | R-05 `refactor(trocr): release recognition models after each page` | Richard, `b4ab043`; R-M08 | R-01/R-04. Use page-owned model lifetime while retaining cancellable locks, line processing, contrast options, boxes and debug line images. |
| 9 | R-20 `fix(trocr): fail jobs on unrecovered line or page errors` | Richard, `2233f3c`; R-S06 | R-05. Structured error propagation through line→page→worker; repair the swallowed-error path. A page failure cannot become successful OCR text. |
| 10 | R-21 `fix(kosmos): fail jobs on unrecovered page errors` | Richard, `b4ab043`, `2233f3c`; R-M07/R-S05 | Existing Kosmos page path plus R-03. Keep contextual error reporting and cleanup; raise unrecovered errors through the current worker's error outcome. |
| 11 | I-01 `feat(results): retain OCR diagnostics through schema v2 review` | Architecture adaptation for Richard/Wilhelm contracts | R-08/R-20/R-21 supply actual events/errors. Add typed optional diagnostics without altering immutable annotations or line-map rules; wire worker→normalization→review save/reload and preserve text export. |
| 12 | R-06 `fix(trocr): retry faulted pages on CPU` | Richard, `b4ab043`, `2233f3c`; R-M08/R-S06 | R-03/R-04/R-05/R-20/I-01. Retry the full page including YOLO; continue that job on CPU, retain page identity/boxes and record recovery separately from active error. |
| 13 | R-07 `fix(kosmos): retry faulted pages on CPU` | Richard, `2233f3c`; R-S06 | R-03/R-21/I-01. Reload CPU model, retry current page once, process remaining pages in order; failed CPU retry stays a job error. |
| 14 | R-09 `fix(jobs): clear stale generated outputs before restart` | Richard, `b4ab043`; R-M05; user discard policy | Worker and current single restart; I-01 metadata cleanup. Remove only the restarted job's prior JSON/images/sidecar before its new attempt; fail visibly if cleanup cannot establish a fresh output directory. |
| 15 | R-18 `feat(jobs): restart cancelled and failed jobs in bulk` | Richard, `b4ab043`; R-M06 | R-02/R-09. Requeue both cancelled and error jobs, honor available slots, preserve scroll/virtualized updates and avoid duplicate active workers. |
| 16 | R-10 `fix(pdf): bound page render size by pixel budget` | Richard, `2233f3c`; R-S03 | Current preprocessing. Preserve normal requested DPI and RGB; handle invalid budget and extreme geometry without bypassing the cap. |
| 17 | R-11 `fix(kosmos): detect exhausted context and incomplete generation` | Richard, `b4ab043`, `2233f3c`; R-M07/R-S05 | R-21/I-01. Generation budget from actual model context/input length, one-token headroom, EOS check, correct floating dtype and actionable truncation errors. |
| 18 | R-12 `feat(kosmos): recover truncated pages using adaptive tiling` | Richard, `2233f3c`; R-S05 | R-11/I-01. Preserve source crop strategies and offsets, stop on unrelated errors, retain all text and real repeated regions, support cancellation, record selected attempt. |
| 19 | R-13 `[REVISIT] feat(kosmos): add opt-in Markdown summary fallback` | Richard, `2233f3c`; R-S05; user's revisit requirement | R-12/I-01. Keep source prompt and feature flags; full-result guard, summary/partial label and truncation metadata; preserve the optional Markdown crop capability with reachable handling. Required commit notice below. |
| 20 | R-14 `feat(printed): skip pages without valid text regions` | Richard, `2233f3c`; R-S03/R-S04/R-S08 | R-04/I-01/R-21. CPU screening after page preprocessing, source thresholds/flags, persisted reasons and visible skipped-page state. Detection failure allows OCR. Avoid redundant work in handwritten paths whose source consumers ignore the printed-screening result. |
| 21 | R-16 `feat(jobs): report OCR completeness and recovery counts` | Richard, `2233f3c`; R-S07/R-S08 | I-01/R-12/R-13/R-14 and existing handwritten OCR. Produce metadata-only sidecars and job-list skip counts; retain expected counts, detect stale sidecars, preserve event history. |
| 22 | R-15 `feat(review): reprocess a skipped page as text` | Richard, `2233f3c`; R-S08 | R-14/R-16. Run processed-page OCR off the UI thread with skip bypass; update only that page by identity, its annotations/lines and integrity counts, preserving unrelated edits. |
| 23 | W-02 `build: support Churro with the required model dependencies` | Wilhelm, `9f83f27`; W01 | Validate the five source pin upgrades together, retaining current platform markers and license tooling. Resolve/test Windows 3.12, Linux 3.13 and macOS 3.12; verify existing OCR model APIs before accepting the upgrade. |
| 24 | W-03 `build(models): fetch and package Churro for offline use` | Wilhelm, `d01c958`; W05; architecture adaptation | W-02. Add fetch entry; inspect actual model config/license/revision, include its required Qwen modules rather than excluding them in build/block lists; test packaged/offline access. |
| 25 | W-04 `feat(handwritten): add Churro recognition and model selection` | Wilhelm, `701dd9c`, `8515144`; W02/W03 | W-02/W-03/I-01/R-08. Working image/folder/PDF recognition, original prompts/parser/generation options, YOLO boxes, language marking of editable text, saved dropdown/default and review/export. Repair import and hidden-error defects. |
| 26 | W-05 `refactor(churro): load and release models per page` | Wilhelm, `ed67362`; W06 | W-04. Per-page lifetime, cancellable lock/page loop, safe image/tensor/stream cleanup; do not redirect process-wide stdout/stderr while other jobs run. |
| 27 | W-06 `fix(churro): retry CUDA faults and OOM on CPU` | Wilhelm, `ed67362`, `dce57c8`, `6ba7aad`, `3b30b01`; W06/W07 | W-05/R-03/R-04/I-01. One final semantic retry capability, using the correct helper from the outset, complete boxing pipeline, proper notifications and sticky process CPU policy. Count duplicate final commits once. |
| 28 | R-17a `feat(diagnostics): audit and quarantine broken OCR results` | Richard, `b4ab043`; R-M10; retained by Wilhelm tip | Current DB/schema plus I-01/R-09. Port unreadable JSON/error-signature audit, report previews, explicit apply/quarantine/purge/requeue; understand v2 and validate paths. Do not claim source detected missing results. |
| 29 | R-17b `feat(diagnostics): reset jobs identified by truncation logs` | Richard, `2233f3c`; R-S09 | R-09/R-13. Preserve metadata-only log parsing and DB reset, use current settings/data-root/rotated logs and correct scoped IDs. Add explicit apply/dry-run while retaining the reset operation. |
| 30 | R-17c `feat(diagnostics): summarize integrity manifests` | Richard, `2233f3c`; R-S09 | R-16/R-17b. Read only sidecars, preserve flagged-only summary and source exit codes, consistently use the selected data root; print counts/IDs rather than OCR text. |
| 31 | R-23 `test(kosmos): add synthetic OCR and truncation smoke probes` | Richard, `2233f3c`; R-S09 | R-10–R-14. Port both smoke CLIs with controlled on/off flags and v2 output; real-model checks are explicit manual tests and failures must produce meaningful outcomes. |
| 32 | R-24 `test(ocr): add generated-input and resource diagnostics` | Richard, `2233f3c`; R-S09 | Relevant engines including W-04. Preserve useful test scenarios, not the 13 deleted image assets. Generate small inputs at runtime; accept explicit external fixture paths for manual inference. Resource probes require meaningful assertions. Keep manual scripts outside automatic unit-test collection. |
| — | R-25 **Excluded: TXT-to-pickle converter and pickle corpora** | Richard, `2233f3c`; R-S09; main `54e2dd6` | Deliberately removed by the user in the TXT/security migration. No implementation commit. Corpus content is already provided by main's TXT dictionaries; do not introduce an alternative pickle path. |
| 34 | R-22 `chore(models): retain LFS handling for model formats` | Richard, `d8f33a2`; R-S01 | Port eight source model-format patterns; no retroactive migration/weight commit. Current external download path remains sufficient for ordinary clones. |
| 35 | R-19 `[REVISIT] chore(cuda): configure startup error-reporting diagnostics` | Richard, `b4ab043`; R-M11 | Keep source default `CUDA_LAUNCH_BLOCKING=1`, environment override precedence and consistent `CUDA_DEVICE_ORDER=PCI_BUS_ID`, before CUDA initialization. Include the revisit notice below. Retain main's logging/debug/shutdown implementation. |
| 36 | P-02 `docs: record port verification and remaining platform gates` | Integration | Record real implementation SHAs/results and any outstanding parity gaps. This is not an application feature commit or permission to mark untested hardware passed. |

W-07 from the earlier candidate plan is absorbed into W-06: the later OOM strings/helper fix refine the same Churro CPU-retry behavior. Never deliberately introduce the misspelled helper and repair it later merely to reproduce source history. Likewise, the old merge is provenance rather than a merge commit to reproduce.

## Source inventory ID coverage

| Original assessment ID | Final owning semantic work / disposition |
| --- | --- |
| R-M01 | R-01; its shared callback defect is repaired there. |
| R-M02 | R-02. |
| R-M03 | R-03 with user-directed CPU continuation; engine retries R-06/R-07/W-06. |
| R-M04 | R-08 and I-01 for persisted diagnostics. |
| R-M05 | R-09; current single-restart behavior is partially equivalent. |
| R-M06 | R-18 bulk restart; virtualized UI preserves targeted updates. Main already restores load-more button state, so no empty load-more commit. |
| R-M07 | R-21 page-error handling, R-11 context/EOS detection, R-07 CUDA recovery; safe cleanup is included in the relevant owning change. |
| R-M08 | R-05 lifetime, R-20 failure propagation, R-06 CPU retry; main's annotation/cancellation features remain. |
| R-M09 | R-04 plus R-01 preflight. |
| R-M10 | R-17a. |
| R-M11 | R-19 startup env settings; old SDU UI/storage/logging/dictionary reversals are not new functionality. Main equivalence/regression evidence is in the notes. |
| R-S01 | R-22 LFS patterns. |
| R-S02 | Keep main's `pip-licenses` dependency and `NOTICES.md` workflow; source deletion has no new application capability and its commit title contradicts its patch. |
| R-S03 | R-10 PDF cap and R-14 printed-page screening. |
| R-S04 | R-04 detector precision/labels/recovery; R-14 screening. |
| R-S05 | R-21 errors, R-11 token cap, R-12 crops, R-13 summary/full-result gate. |
| R-S06 | R-03/R-06/R-07/R-20, retaining main cancellation and locks. |
| R-S07 | I-01 schema adaptation and R-16 integrity. |
| R-S08 | R-14 skip state, R-16 counts, R-15 forced review OCR, R-08 fallback UI. |
| R-S09 | R-17b/c diagnostic CLIs, R-23 smoke probes, R-24 generated/external-input resource tests; useful source unit-test scenarios belong with their feature commits. R-25 and the 13 JPEG assets are excluded as deliberate main removals (`54e2dd6`, `6f003cd`); pickle corpus content equals main TXT content. |
| R-S10 | Reconciled shared history; no unique merge-resolution behavior and no integration merge commit. |
| W01 | W-02 dependency support. |
| W02/W03 | W-04 engine/prompts/parser/boxes/dropdown/defaults. `8515144` debug-print removal is part of final clean behavior, not a separate feature. |
| W04 | W-01 capability check. |
| W05 | W-03 delivery/packaging. |
| W06 | W-05 per-page lifetime and W-06 retry. |
| W07 | Final OOM/helper correction belongs to W-06; identical branch-tip module changes are shared. |

## Storage and caller contracts

### I-01 implemented mapping, 2026-10-08

Optional page `ocr_diagnostics` requires `engine` (`trocr`, `kosmos-2.5`, `churro3b`) and `status` (`processed`, `skipped`, `error`). It is a typed, validated copy, not arbitrary legacy payload pass-through. Old v2 files need no diagnostics; old v1/raw-list formats stay rejected. Current worker writes ordinary processed identity/output kind by default and preserves explicitly supplied native diagnostics.

| Source behavior/flags | Native v2 diagnostic field |
| --- | --- |
| Engine and `status`/`skipped` | `engine`, `status`; skipped requires nonempty `skip_reason` |
| `error` | Nonempty `error` only for `status=error`; current unrecovered worker failures still abort without saving partial jobs |
| `skip_reason`, `skip_details` | `skip_reason`, typed `skip_details` with reason/message/should-skip, region counts, confidence/area metrics and typed region summaries (`bbox`, confidence, label, area ratio, valid) |
| `manual_override` | Optional boolean `manual_override` |
| CUDA retry/tiling/Markdown recovery | `recovery_events`: kind (`cpu_retry`, `tiling`, `markdown_fallback`), reason; optional device, succeeded and typed strategy; successful recovery has no active error |
| `tiling_recovery` | `tile_strategy`: axis, positive tile count, finite overlap in [0,1), prompt and optional adaptive-attempts flag |
| `md_fallback`, `md_truncated` / incomplete output | `output_kind` (`full_transcription`, `summary`, `partial`) and boolean `truncated`; future owning producers map their actual outcomes explicitly |
| R-08 worker notices | Separate job `ocr_diagnostics.cpu_fallbacks`: distinct typed model/reason observations, job-wide only, not per-page device claims or fabricated retry events |

Source flags are mapping guidance, not newly accepted legacy fields. Unknown keys/types in diagnostic objects and nested structures are rejected; numbers must be finite/nonnegative, counts must be integers (not booleans), region boxes have four coordinates, confidences/max area ratios and overlap are range-checked. Page status/active-error and skip-reason invariants are checked on load and save. Annotation/map validation remains unchanged; unboxed summary lines remain unmapped (`None`) rather than acquiring invented boxes. Review retains page metadata in its internal page model and whole-job metadata in `_job`; existing edit/done saves preserve both. Text export remains line-only.

I-01 verification: all 178 unittest cases pass (163 prior + 15 new), including all 24 original line-tracking cases. Real JSON round trips cover processed, skipped, error, CPU-recovered, tiled, summary and partial states; nested copying, malformed input/unknown keys/nonfinite numbers, failed-save preservation and legacy rejection are exercised. All six worker routes persist native engine identity and job-scoped fallback history without callback leakage; active error output is rejected before writing. Actual offscreen review widgets load/edit/save/mark-done/reload/export all seven synthetic states. Native macOS frameless decoration is stubbed only in tests because its offscreen NSView conversion segfaults; cleanup prompts are disabled only while closing test windows. These are not native UI/hardware parity proof. Prior dependency/font/Qt shutdown warnings remain.

Only approved schema/worker/review/new-test/README/status paths change. No weights/fixtures/pickles, v1/schema/UI restoration, dependency or export/DB changes are added. Real-model, Windows/CUDA, native visual UI and packaged checks remain open. Recovery/screening/summary event producers stay R-06/R-07/R-12/R-13/R-14/W-06; I-01 does not implement those capabilities. Next: R-06. This architecture-adaptation commit is identified by searchable `Semantic-ID: I-01` in its body; earlier history is not rewritten.

I-01 keeps `_version=2`, existing page IDs, `image_path`, `done`, editable `lines`, `line_map`, and immutable `original_annotated`. Introduce optional **typed OCR diagnostics** for the source's additional states: engine, processed/skipped/error status, skip reason/details, manual override, recovery events, chosen tile strategy, output kind and truncation. Choose concrete field names in that commit and document their mapping from source flags; validation/normalization and review saves must preserve them. Do not silently whitelist arbitrary unknown payloads or restore v1 acceptance.

Every new OCR consumer constructs native v2 pages through current helpers. Raw OCR text/bboxes are captured before language markers; editable text receives language processing. Errors and recovered faults are different states. A successful CPU retry retains its event but has no active OCR error. Summary output has no invented boxes; line mapping uses `None` where no annotation exists. Verify missing/mismatched Churro line boxes and extra recognized lines without truncating text to YOLO's line count.

Result and sidecar writes remain individually atomic. R-16 must additionally detect whether a sidecar belongs to the current result, rather than claim two files are atomically committed together. Manual page reprocessing must preserve original job/page counts and recovery history; calculating expected count from the result being checked cannot establish completeness. Define physical input, generated/split and result-page counts explicitly.

No new DB schema is required merely to carry transient running-job fallback notices. Use the current virtualized list/delegate and a keyed notice/cache or deliberately extended `JobSummary`. Do not load full OCR result text per card refresh. Preserve accessible labels, error tooltips, pagination, scroll and timer behavior.

## Acceptance checks by behavior

These checks must become focused tests or reproducible manual comparisons in the owning commits. They are requirements, not results already obtained.

| Owning IDs | Trigger and observable result to verify |
| --- | --- |
| R-01/W-01 | CPU-only host, architecture-query failure, unsupported device, exactly enough/insufficient VRAM and concurrent jobs: correct device/reason, no CPU-side CUDA exception and no wrong-job callback. Hardware/model runs verify estimates and actual supported-device behavior. |
| R-02/R-03/R-08 | CUDA limit reached, live-worker cancellation, queued jobs, then a fault: effective limits, one worker per job, events delivered to the right card, Textum avoids further CUDA queries and GPU operations/transfers/cleanup, later CPU jobs start and restart notice persists. Library-internal availability checks are allowed. Restart clears process-only state. |
| R-04/R-05/R-20/R-06 | Both YOLO detectors and TrOCR line/page failure; successful and failed CPU retry; lock wait and mid-page cancellation; grayscale/RGB and enhanced crop/debug-image paths. Boxes and page order survive; errors cannot be swallowed as successful text. |
| R-21/R-07 | Kosmos load/generation CUDA error on page N, retry succeeds/fails, later page order and cancellation. Contextual errors reach worker/DB, cleanup does not replace the original failure, CPU retry does not re-enter CUDA. |
| I-01 | Normal/error/skipped/recovered/summary page → save → load → edit → save → reload → export. Metadata survives; original annotations never change through language marking/edits; line tracking's existing 24 cases remain green. |
| R-09/R-18 | Single and bulk cancelled/error restart, queued jobs and stale JSON/images/sidecar; user chose discard-before-retry. Failed retry does not resurrect old output. No input/unrelated job path is removed; duplicate/running workers cannot race cleanup. |
| R-10 | Ordinary page retains requested DPI/RGB; oversized/extreme page stays within configured pixel budget; bad/zero/negative configuration gives an explicit bounded result/error. Rotation/double-page splitting still work. |
| R-11 | Context budget boundary, exhausted input, generation hits cap with/without EOS, config variants, integer tokens versus float pixels. Failed/truncated pages remain errors rather than completed results. |
| R-12 | Each horizontal/vertical strategy, early success, unrelated error, cancellation between crops, coordinate offsets, overlaps, distinct repeated text in columns, mixed regionful/regionless crops. Preserve all content and correct bounds. |
| R-13 | Defaults never accept summary; enabling fallback with full-results on rejects it; explicitly allowing partial output returns visibly labeled summary with empty boxes. A capped summary remains visibly truncated; crop retries are reachable where intended. Commit contains required revisit notice. |
| R-14/R-16/R-15 | Blank/tiny/no-region page, real faint text, detector error and forced OCR of a skipped page. Skip reason persists; job count/manifest are accurate; review remains responsive; only selected page is replaced; unrelated edits and original expected counts/events persist. |
| W-02/W-03 | Dependency resolution and actual imports/inference for Kosmos, TrOCR, YOLO and Churro on supported interpreters; actual Churro model config/revision and delivery; packaged offline run includes Qwen family/tokenizer/processor and clear missing-resource errors. |
| W-04/W-05/W-06 | Image/folder/PDF, split/rotation/language options, both dropdown choices, missing key versus saved False, tag parser edge cases, extra/missing YOLO boxes, actual transcription quality, per-page release and cancellation. CUDA OOM/context failure then CPU success/failure preserves ordinary annotations/events and sticky process policy. |
| R-17a/b/c | Valid/corrupt v2 and old audit inputs; error-signature false positives are reported as heuristics; dry-run versus explicit apply/quarantine/purge/requeue; rotated truncation logs; custom data root and flagged-only summary; correct exit codes. No diagnostics test mutates real user jobs. |
| R-23/R-24/R-22/R-19 | Smoke probes actually switch flags off/on and assert outcomes; generated inputs and explicit external fixtures cover useful source scenarios without committed JPEGs; resource probe failures produce failures; TXT dictionaries remain the only application corpus format; no converter or pickle data returns. LFS attributes introduce no required weight checkout; startup env changes precede CUDA initialization and respect overrides. |

## Source defects handled within their owning commits

Do not replay intermediate bugs to obtain more commits. The assessment records why the intended final capability needs a corrected implementation: missing Churro `os` import (W-04), overwritten errors/marked originals (W-04), callback singleton (R-01), swallowed TrOCR line error (R-20/R-06), CUDA cache calls after poisoning (R-03 and engine recovery), incorrect CPU helper/box loss (W-06), crop dedupe/content loss (R-12), ineffective hard pixel cap (R-10), lost v2 metadata (I-01), stale sidecar/history loss (R-16), unreachable Markdown crops (R-13), wrong smoke on/off defaults (R-23), and excluded Churro dependencies (W-03).

Retain main's fixed settings/data paths, debug logging/rotation, lazy preview, RGB conversion, line maps/immutable annotations, cancellable locks, job logging context, schema migration tool and virtualized job list. The nine byte-identical old SDU replacements and the mixed-file refactor reversals do not require new commits.

### Main-history veto and asset gate

Before each implementation commit, inspect main's history for its affected paths and behavior, including deleted/renamed files. A contributor reintroduction does not override an intentional main removal or fix. Record the main commit and disposition; if intent or a competing requirement is unclear, ask the user before restoring anything. In particular:

- `54e2dd6` replaced all three pickle dictionaries with plaintext, removed `pickle.load`, and deleted `scripts/txt2pickle.py`. Preserve this security decision and TXT cache behavior.
- `6f003cd` deleted exactly the 13 `resources/TEST_HTR/*.jpg` images reintroduced by the source branch. Do not re-add them, including through LFS or packaging.
- Main's schema/UI/cancellation/annotation fixes remain invariants, not changes to undo for source compatibility. Model/tokenizer resources stay externally delivered; no wholesale old resource directory restoration.
- Review each commit's added paths and the final diff against main for pickle files/loaders/converters, source JPEGs, model weights, generated outputs and obsolete implementations. Any exception needs explicit user approval. Runtime-generated tiny images and externally supplied manual test documents do not require tracked binary assets.

## Required revisit commit subjects and notices

Every commit with a revisit notice must start its subject with `[REVISIT] `. R-13 must include this alongside its source provenance and validation:

```text
[REVISIT] feat(kosmos): add opt-in Markdown summary fallback

Follow-up: Revisit the Markdown fallback's summarization prompt. It requests
a concise summary rather than a full transcription. Confirm whether this
is the behavior we want for OCR recovery before changing its defaults.
```

R-19 must include this alongside its source provenance and validation:

```text
[REVISIT] chore(cuda): configure startup error-reporting diagnostics

Follow-up: Revisit the always-on CUDA_LAUNCH_BLOCKING=1 default. It improves
GPU error attribution but reduces CPU/GPU overlap and may slow OCR.
Benchmark representative workloads and consider making it opt-in diagnostics.
```

Keep an accompanying source/doc TODO so the follow-up remains discoverable beyond the commit message. Describe the accepted behavior accurately in user-facing review/export notices.

## Execution status and handoff

All 28 source assessment IDs map to an owning semantic change, an evidenced main equivalent, or shared/nonfunctional source history. Richard's final tree differs from main in 65 paths; Wilhelm's in 35. Their union additionally retains the May audit script, which Richard later deleted. The assessment notes account for the application files, 14 model config/tokenizer files, 13 fixtures, 3 equivalent corpus pickles, 3 source docs, test runner/test files, operational scripts, requirements and LFS patterns.

All recorded product decisions are resolved, including keeping Richard's synchronous CUDA default for now with a revisit notice. P-01 is committed (`56f49c2`). R-01 is implemented: a stateless, per-call memory preflight is wired into Kosmos, TrOCR and both YOLO loaders. Source estimates plus 30% activation allowance and 1 GiB safety margin are retained; availability/memory failures choose CPU, callbacks cannot leak across jobs, and transformer selection runs after cancellable lock acquisition. The device/dtype contract and logging are documented in README.

Verification on 2026-10-08 after W-01: 51 unittest cases pass (24 original + 16 R-01 + 11 W-01), using real loader functions with mocked model construction/CUDA. W-01 checks availability before capability, compares the current device's `sm_<major><minor>` with PyTorch's exact compiled-architecture list, and falls back before memory queries on mismatch/query failure. It preserves Wilhelm's exact-match policy; it does not attempt PTX or binary-compatibility inference. Tests cover empty/nonmatching lists, capability/list query errors, current-device requery, sequencing, CPU-only no-query behavior and CPU loading in all four actual loader paths.

The macOS host reports CUDA unavailable and selects CPU for all three model families. No real OCR inference/model download or Windows/CUDA memory/capability test was performed. R-08 connects the callback interface to job-level GUI notices; R-03 now provides process fault state/restart notice, but engine-specific retries remain pending. Memory estimates are heuristics, not allocator reservations.

R-02 verification on 2026-10-08: all 70 tests pass (previous 51 + 19 scheduling tests). Both manual/automatic starts use Richard's effective CUDA cap of one without mutating configured CPU concurrency. Capacity counts the union of retained worker IDs and running DB rows, preventing early reuse after cancellation/outcomes and duplicate starts. Auto-start remains oldest-first. The worker's former custom `finished(str)` signal is now `completed(str)`; native `QThread.finished` releases slots asynchronously through a controller Qt slot, avoiding the old pop-before-timeout-wait race. One test runs a real held QThread and Qt event loop to verify outcome-before-exit behavior; other scheduling tests use real controller/Qt signals with in-memory DB and controlled-worker doubles.

No hardware CUDA scheduling/inference was run. On healthy CUDA hosts, jobs remain conservatively serialized even when per-model preflight selects CPU; this preserves the source policy. R-03 now connects process-wide forced CPU to configured concurrency without Textum querying CUDA after poisoning. R-02 is `9b3550a`. Windows/CUDA/model-quality and offline packaged checks stay pending; scheduling tests cannot close them.

R-08 verification on 2026-10-08: all 82 tests pass (previous 70 + 12 notice tests). Worker-scoped callbacks connect actual Kosmos, TrOCR and both YOLO loader paths to job-specific controller events without a shared mutable singleton. The controller rejects stale/wrong-job events, deduplicates model reasons and clears transient state on cancellation/outcome/thread exit. The virtualized model/delegate/view show per-model reasons, tooltip/accessibility text, an affected-running-job count and one informational popup per run. Notices survive pagination and late view attachment; updates do not reset the model or request a DB refresh. Different models can use different devices; no notice promises successful CPU recovery. No database/result schema change is included.

Tests include a real QThread delivering a scoped CPU notice through the Qt event loop, real loader functions with constructors mocked, concurrent/nested callback isolation, all six existing input modes with OCR mocked, lifecycle clearing, pagination/replay, accessible roles and offscreen card painting alongside existing error text. Test imports/settings are temporary and offline. Dependency deprecation/font warnings and a Qt/UI shutdown garbage-collection warning remain; these checks do not establish manual UI or real Windows/CUDA/inference parity. R-08 is `58095d2`; I-01 persisted diagnostics remain future work.

R-03 verification on 2026-10-08: all 103 tests pass (82 previous + 21 fault-policy/consumer cases). Known context-fault signatures latch the first process reason before cleanup; exception chains and a typed disabled-device fence prevent faults becoming successful OCR error text. Generic CUDA errors, OOM and unsupported hardware alone do not latch. Worker-scoped notification reaches a bound controller Qt slot, and the view replays a persistent restart notice independent of job status. Forced CPU uses configured concurrency without Textum's availability query and preserves retained-worker capacity/oldest-first scheduling. No public reset API exists.

Actual loader/inference wrappers and all six pipelines are exercised with mocked model/error producers. Tests cover every preflight query fault, constructor lock release, no post-poison application queries/cache/model transfer, concurrent first-fault ownership, callback failure, real QThread notification before exit, subsequent CPU starts, persistent/late-view notice, and a fresh subprocess with an empty latch. A real installed Ultralytics AutoBackend executes a tiny in-memory CPU model: it makes the user-approved internal availability check, while output stays CPU and probed GPU operations are not called. This is not real YOLO/OCR inference or hardware poisoned-context proof. No third-party/global CUDA monkeypatch is installed by application code.

At the R-03 stage a faulting OCR attempt still fails rather than silently completing; R-04 provides segmentation retry controls and R-06/R-07/W-06 supply automatic engine retries. Windows/CUDA/manual UI and real-model parity remain open, as do the recorded dependency/font/shutdown warnings. R-03 is `36d7974`.

R-04 verification on 2026-10-08: all 125 tests pass (103 previous + 22 YOLO cases). Both detector loaders and the public segmentation path expose caller-owned forced CPU mode, skip application CUDA queries in that mode, and route reasons through explicit or worker-scoped callbacks. Broader CUDA failures, including OOM/native accelerator errors and wrapped causes, propagate separately from the narrow process-poison classifier; ordinary non-CUDA errors retain main's existing fallback contract. Successful/failed explicit second attempts are tested; there is no automatic YOLO retry loop, matching Richard's source control surface.

Both detectors explicitly select float32, prediction device and `half=False`; class labels use result/model names with numeric fallback. Installed Ultralytics preprocessing reverses ndarray BGR to RGB, so only predictor-boundary copies are converted to BGR; image/crop/enhancement state remains RGB. Generated-image tests and the actual installed predictor preprocessing verify expected RGB tensors/float32. Region-relative boxes, polygons, masks, padding, enhanced crops, grayscale conversion, empty regions and full-image fallback stay intact. Source/converted images close on success and detector failures; model locals are released and GPU cache cleanup uses R-03 guards without masking original errors.

Tests cover both detector error paths, region/line CUDA→explicit CPU success, failed CPU CUDA propagation without internal retry, partial model allocation failure, no reuse/GPU-to-CPU transfer after poisoning, cleanup failures, callback ownership and missing resources. Only the existing YOLO/resource-helper paths, approved new `tests/test_yolo_cpu_retry.py`, README and status docs change. No assets, old widgets/schema/pickles or third-party patches are restored. Real weights/inference, Windows/CUDA, quality and packaged parity remain open; library-internal availability checks retain the approved exception. R-05 is next. Full-page TrOCR/Kosmos retry, general downstream error hardening and persisted diagnostics remain R-06/R-07, R-20/R-21 and I-01; R-04 does not mark those consumers complete. Resolve R-04 with `git log --fixed-strings --grep='Semantic-ID: R-04'`.

R-05 verification on 2026-10-08: all 140 unittest cases pass (125 previous + 15 page-lifetime cases). All three public input modes preprocess and segment before loading TrOCR, use one model/processor pair per page, and release references with garbage collection before the next page. Cleanup is GPU-only and poison-guarded, including partial construction failures. Weak-reference tests verify normal-path release before cache cleanup/next segmentation, using cyclic fake models without retaining inference arguments in Mock histories. Exception tracebacks can temporarily retain inference objects; hardware VRAM release is not claimed.

Cancellation before a page, after segmentation/load, during held-lock waits and mid-line preserves current cancellation/partial-result semantics. Tests retain split-page order/IDs, raw annotations, editable language processing, line maps/boxes, full-image fallback, contrast and actual temporary debug-image output. No tracked assets, settings/schema/dependencies or obsolete paths are added. Real model loading, reload-speed/VRAM measurements, Windows/CUDA and packaged parity remain unverified; existing dependency/font/Qt shutdown warnings persist. Automatic retry remains R-06; non-CUDA error swallowing is deliberately unchanged until R-20, the next item. Resolve this commit with `git log --fixed-strings --grep='Semantic-ID: R-05'`.

R-20 verification on 2026-10-08: all 151 unittest cases pass (140 previous + 11 error-path methods; two R-05 tests now assert the new failure contract). Unlike Richard's remaining swallowed line-error bug, the assessed port propagates image/line exceptions and rejects invalid crops rather than synthesizing recognized text. Page errors include page index/ID/path and preserve causes; structured page errors also fail fast. Public input modes rethrow preprocessing/page failures. A failed later page does not return a successful prefix. Existing worker/controller handling emits failure, marks the DB job as error, and avoids result writes; all three handwritten input modes are exercised through these actual consumers. No worker/controller source change is needed.

Cancellation, annotation/line-map/contrast/debug contracts and R-05 release/lock cleanup stay tested. Original exceptions remain available to CUDA/OOM classification; ordinary OOM does not poison the process. Actual OCR text containing error-like words is not rejected. Changes are limited to existing TrOCR/test paths and README/status documents; no new asset/schema/dependency or obsolete code is restored. Real weights/inference, Windows/CUDA and packaged parity remain open, with existing dependency/font/Qt shutdown warnings. Automatic retries remain R-06 and diagnostics I-01. Next is R-21, not R-06. Resolve this commit with `git log --fixed-strings --grep='Semantic-ID: R-20'`.
