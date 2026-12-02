# Richard and Wilhelm integration

This is the historical integration record. For current model selection and
delivery, see [Model Hub](../user-guide/model-hub.md).

This document records the semantic port from Richard's `richard_fix_and_addon`
and Wilhelm's `richard_fix_plus_churro3b` onto the refactored main branch.
Wilhelm based his work on Richard's branch, and their histories overlap. The
integration used assessed behavior and source changes, applied to the current
architecture in reviewable commits. Commit bodies contain searchable
`Semantic-ID` markers and source provenance.

## Source history and assessment

The assessment used refactored main `2a3ae6f`, the old SDU main
`551b2c3d`, Richard's snapshot `b4ab043`, and the contributor branch tips
`3b30b01` and `6ba7aad`. The Codeberg commit `ffa80af` matches the SDU
snapshot for every tracked file under `app/` and `scripts/`. Their complete
trees differ, including README and model assets.

Richard's snapshot has refactored main as its Git parent, but its contents
include older code. Its actual old working-tree base could not be established
from that parent. The SDU clone was therefore a comparison baseline, with
attribution left uncertain where another deleted origin or local edits could
explain a difference.

Richard merged Wilhelm's earlier Churro work in `ddd1f41`, whose parents are
`2233f3c` and `ed67362`. The merge and subsequent changes were assessed
against both histories. At the assessed tips, the Churro module contents
matched, while the branch trees as a whole differed. The tip `3b30b01` on
Richard's branch was authored by Wilhelm. Shared work was counted once.

The assessment compared source patches with the SDU snapshot and refactored
main, traced changes through callers and persistence, and distinguished new
capabilities from old code that would reverse the refactor. Where source commits
iterated on one capability, the final behavior was integrated as one semantic
change. The source commits and authors for each change are recorded in the
corresponding implementation commit bodies.

## Architecture and behavior mapping

The port keeps version 2 job results. Optional typed page diagnostics record
engine, status, skip details, recovery events and output completeness. Job-level
diagnostics carry input and expected-page counts and CPU fallback observations.
Review preserves these fields through edits and saves. Editable lines, line maps
and original annotations retain their existing roles. Summary lines without
boxes remain unmapped.

The worker uses page-scoped retries for CUDA failures. A successful CPU retry
records a recovery event, while a failed retry propagates an error instead of
turning it into successful OCR text. GPU admission coordinates normal jobs and
review reruns through model cleanup. CPU fallback notices are associated with
the relevant job.

Printed-page screening records its reason when OCR is skipped. Kosmos detects
incomplete generation and attempts adaptive tiling before the optional summary
fallback. Integrity sidecars report counts and completeness indicators without
storing OCR text. Result and sidecar writes are individually atomic, and a
sidecar can be stale or unavailable even when the result was saved.

The diagnostics scripts were adapted to current job paths and schema. They
provide broken-result auditing and quarantine, truncation-log-based reset,
integrity summaries, generated-input smoke probes and resource checks. Their
automated contract tests do not establish pretrained-model OCR quality.

The earlier source inventory mapped Richard's May snapshot (`R-M01` through
`R-M11`), his later changes (`R-S01` through `R-S10`) and Wilhelm's
`W01` through `W07` to the semantic commits below. The detailed mapping,
source comparisons and per-item test records are in the previous inventory in
Git history, originally recorded by `08f6164` and updated through `6756c07`.
For example, `git show 6756c07:docs/richard-wilhelm-semantic-inventory.md`
retrieves the audited version.

## Implementation order

The commit IDs refer to the integration branch history. For full commit
messages and provenance, run `git log --format=full --grep='Semantic-ID: R-01'`,
substituting the desired ID. IDs identify semantic changes. The list follows
the branch's chronological order.

| Order | ID | Commit | Applied behavior |
| --- | --- | --- | --- |
| 1 | R-01 | `e518927` | Choose CPU when GPU memory is insufficient. |
| 2 | W-01 | `6177a5e` | Fall back from unsupported CUDA capability. |
| 3 | R-02 | `b41f58d` | Limit concurrent CUDA jobs. |
| 4 | R-08 | `93a3d12` | Report CPU fallback reasons per job. |
| 5 | R-03 | `dadc3eb` | Continue on CPU after a CUDA context fault. |
| 6 | R-04 | `2053e93` | Propagate YOLO CUDA failures and support CPU retry. |
| 7 | R-05 | `e0c7dea` | Release TrOCR models after each page. |
| 8 | R-20 | `bb5cefa` | Propagate unrecovered TrOCR failures. |
| 9 | R-21 | `7d5fba9` | Propagate unrecovered Kosmos page failures. |
| 10 | I-01 | `6a2fa32` | Retain OCR diagnostics through schema v2 and review. |
| 11 | R-06 | `a93c019` | Retry failed TrOCR pages on CPU. |
| 12 | R-07 | `5d2869e` | Retry failed Kosmos pages on CPU. |
| 13 | R-09 | `532ef22` | Clear generated output before job restart. |
| 14 | R-18 | `6fd36af` | Restart cancelled and failed jobs in bulk. |
| 15 | R-10 | `1f4dca0` | Bound PDF rendering by a pixel budget. |
| 16 | R-11 | `744c53f` | Detect exhausted context and incomplete generation. |
| 17 | R-12 | `1a442ff` | Recover truncated pages using adaptive tiling. |
| 18 | R-13 | `dfe59a1` | Add opt-in Markdown summary fallback. |
| 19 | R-14 | `fccb6f5` | Screen printed pages and record skipped pages. |
| 20 | R-16 | `df63e07` | Record and report completeness and recovery counts. |
| 21 | R-15 | `4f061bf`, `bc476d4` | Reprocess a page in Review and clarify the action. |
| 22 | W-02 | `370054d` | Add Churro-compatible dependencies. |
| 23 | W-03 | `03952e7` | Fetch and package Churro for offline use. |
| 24 | W-04 | `725dcad` | Add Churro recognition and model selection. |
| 25 | — | `c70d6f8` | Apply Wilhelm's subsequent Churro inference and memory tuning. |
| 26 | W-05 | `de102cc` | Load and release Churro models per page. |
| 27 | W-06 | `e8254e3` | Retry Churro CUDA faults and OOM on CPU. |
| 28 | R-17a | `858d2fc` | Audit and quarantine broken results. |
| 29 | R-17b | `a6f44dc` | Reset jobs identified by truncation logs. |
| 30 | R-17c | `fe2d37f` | Summarize integrity manifests. |
| 31 | R-23 | `bbe75b2` | Add generated-input Kosmos smoke probes. |
| 32 | R-24 | `a1ee791` | Add generated-input and resource diagnostics. |
| 33 | R-22 | `cd8eb78` | Retain model-format Git LFS attributes. |
| 34 | R-19 | `05f843b` | Set CUDA startup diagnostics defaults. |

P-01 (`08f6164`) recorded the assessment before implementation. P-02
(`6756c07`) recorded the subsequent scoped audit. Commit IDs above were
checked against the current branch after the contributor's update was rebased.

After that audit, review fixes addressed Windows JSON line endings, safe job
deletion and shutdown, Churro output completeness, integrity-sidecar failures
and CPU status wording. The review OCR action was extended to processed and
handwritten pages in `5d83341`. It uses the recorded engine when available,
asks before replacing edits, and shares GPU admission with normal jobs.
The macOS development scale default was added separately in `acca81a`.

## Decisions and adaptations

- The refactored schema v2, plaintext dictionaries and current application
  architecture remain the basis of the port. R-25's obsolete pickle corpus
  and historical JPEG test files were excluded. Existing functionality was
  assessed against source behavior instead of copying old files wholesale.
- A poisoned CUDA context causes subsequent work to continue on CPU until
  restart, with a restart notice. Library availability checks are allowed
  while further GPU inference, transfers and cleanup are avoided.
- Restarting a cancelled or failed job discards its previous generated output
  before the new run, as explicitly selected during the port.
- Churro is the handwritten-model default when the setting is absent, including
  existing installations. A saved TrOCR choice is retained.
- Review reruns use a shared GPU execution slot, can be cancelled and replace
  only the selected page after confirmation. Printed-page reruns bypass text
  screening. Older handwritten results without engine metadata use the current
  handwritten-model setting.
- R-13's optional Markdown fallback requests a concise summary and labels it
  accordingly. It is disabled by default. Accepting it requires both
  `TEXTUM_KOSMOS_TRUNCATION_MD_FALLBACK=1` and
  `TEXTUM_REQUIRE_FULL_RESULTS=0`. The result has no bounding boxes and may
  contain less than a full transcription.
- R-19 retains `CUDA_LAUNCH_BLOCKING=1` as an overridable startup default.
  W-06 leaves expandable-segments allocator tuning off by default. Both
  decisions, the summary prompt and Churro model provenance require follow-up.

## Preservation audit and verification

The P-02 audit examined the then-current implementation against local main
`2a3ae6f`. At that point, the complete `resources/` tree matched main.
The three corpus pickles and converter removed by main commit `54e2dd6` and
the 13 JPEG test images removed by `6f003cd` remained absent. The pickle
corpus contents were compared to the plaintext dictionaries using
`pickletools` without executing or unpickling the files. The corresponding
word sets matched.

The same scoped audit found the existing plaintext postprocessing, database
schema, atomic writer and export implementation unchanged. It recorded 55
changed paths against main, including the prior macOS development prerequisite.
That count describes the P-02 snapshot and predates later review fixes.
Detailed per-file evidence and the then-current manifest are available with
`git show 6756c07:docs/richard-wilhelm-file-manifest.md`.

At P-02, a rebuilt constrained dependency overlay passed 573 automated tests.
An earlier attempt using a damaged temporary overlay failed with 16 import or
setup errors, and was excluded from the passing result. The passing run used
mocks, generated fixtures and small local models. It did not verify pretrained
OCR quality, real CUDA faults, native Windows behavior or packaged offline
delivery. Later fixes and review rerun changes have their own targeted tests,
and the P-02 count does not describe a fresh run on the current branch.

## Remaining work

[TODO.md](TODO.md) records the outstanding revisit decisions, Churro license
and model-card work, and platform, packaging and real-model validation. The
local assessment and automated tests do not establish OCR quality or CUDA and
Windows behavior on actual hardware. The previous assessment, planning and file
manifest documents remain available in Git history.
