# GUI testing for the Richard and Wilhelm integration

This checklist targets the changes in this PR. Run the core checks once in a
development build, then run the relevant platform checks on available hardware.
Record the tested commit, OS, OCR engine and Pass, Fail, Blocked or Not
reproduced for each case. OCR time depends on the models and machine.
Outstanding hardware, packaging and model-license work is tracked in
[TODO.md](TODO.md).

## Setup

- Use a disposable Textum working directory with no irreplaceable jobs. Restart
  the app after changing the working directory. Restarting a job deletes its
  previous generated results and edits.
- Follow the README to install dependencies and prepare the local OCR models.
  Launch the PR with `python textum.py`. Note the commit from
  `git rev-parse --short HEAD`.
- Prepare three small inputs with recognizable text: one printed image, a
  two-page printed PDF with one blank or illustration page, and a handwritten
  image. A folder containing two printed images can be used for the restart
  check. Keep a reference to the expected text and page order.

## Core checks

1. **Printed PDF and screening.** Process the PDF with printed OCR. Verify both
   pages remain in order and Review opens. If the blank page is skipped, check
   that its explanation is readable and the page is retained. Check that a
   clearly legible page was not incorrectly skipped. If screening skips
   neither page, record that the skip path was not reproduced.
2. **Review rerun and persistence.** On the printed job, check that **Re-run
   OCR** is visible on both pages and fits at the smallest window size. Edit a
   page and mark it Done. Decline the rerun confirmation and verify the edit
   and Done state remain. Confirm a rerun and verify successful OCR replaces
   that page's text and boxes and clears Done, while the other page is
   unchanged. During another rerun, check the progress message and **Cancel
   OCR**, then cancel and verify the previous result remains. Close and reopen
   the app and verify the saved result and page order.
3. **Handwriting model selection.** In Settings, select Churro and process the
   handwritten image. Check recognizable text and the final line in Review.
   Re-run its OCR and verify the confirmation and result. Select TrOCR, repeat
   with the same image, and reopen Settings to check the selection persisted.
   On a disposable profile with the setting absent, verify Churro is selected.
   Compare the two outputs with the reference rather than expecting them to be
   identical.
4. **Stop, restart and shutdown.** Start a printed image or folder job, stop it
   while processing, and check that the UI remains responsive and the job
   reaches a stopped state. Restart it and verify it runs from the beginning.
   With at least one cancelled or failed job, use **Restart cancelled / failed
   jobs** and check the resulting queue and completion notice. Close the app during
   processing, reopen it, and check that jobs and prior saved results are
   consistent. Repeat closing while a Review rerun is active and confirm the
   previous page remains usable after reopening.
5. **Job notices and saved output.** On a CPU-only machine, check the running
   job's CPU notice is understandable and disappears when no relevant job is
   running. Open a completed result, edit and save it, close Review and reopen
   it. Verify the edit persists and no integrity error is shown. On Windows,
   perform this check on the first successful save as well.

## Targeted platform and recovery checks

- **NVIDIA CUDA.** Start two jobs with the configured job limit above one and
  observe that GPU work is admitted one at a time. While a job owns the GPU,
  start a Review rerun and check its waiting message and cancellation. If an
  actual CUDA OOM or context fault occurs, record the error and whether the page
  continues on CPU. A context-fault notice should ask for an app restart, and
  subsequent jobs should continue on CPU. Mark faults not encountered as Not
  reproduced.
- **Truncation.** With a genuinely dense printed page, check whether the app
  reports recovery or an explicit failure. If no output limit is reached, mark
  this Not reproduced. If tiling succeeds, inspect the final lines and tile
  boundaries for omissions and duplicates. The opt-in summary fallback is a
  separate follow-up in [TODO.md](TODO.md).
- **Windows and Linux packaged builds.** When available, run one printed and
  one handwritten job, open and save Review, and test stop and restart. Confirm
  local model loading offline after models are installed. Record packaging or
  missing-model failures separately from OCR quality.
- **macOS scale.** Check that the whole app is usable at the default 0.9 scale,
  including Review and the settings and job controls. Restart with an explicit
  `QT_SCALE_FACTOR` if checking the override.
