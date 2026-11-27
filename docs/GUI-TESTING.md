# Textum GUI testing

Use this guide for general application regression testing. For the focused
Richard–Wilhelm PR checklist, see [GUI-TESTING-rw-integration.md](GUI-TESTING-rw-integration.md).
Run the short smoke test first and select the extended cases relevant to the
change or release. Record the commit, OS, app build, model and device, fixture,
and each result as Pass, Fail, Blocked or Not reproduced.

## Setup and fixtures

Use a disposable working directory with test jobs and copies of input files.
Changes to working-directory settings may require an app restart. Follow the
README for dependency installation and local model preparation. Launch the
appropriate build and record its commit. Keep expected transcription text and
page order alongside the fixtures.

Prepare a clear printed image, a handwritten image, a small multipage PDF and
a folder containing numbered images. For extended testing, add blank and faint
pages, a rotated page, a two-page spread, images with different colors and
dimensions, a dense page, and filenames with spaces or non-ASCII characters.
Use representative supported image formats, including PNG and JPEG, and add
other formats when relevant to the change. Use a disposable corrupt or missing
input to check failure handling.

## Smoke test

1. Launch Textum and navigate through the main views. Check that controls,
   labels and dialogs fit and remain usable at a typical window size.
2. Add a printed image and a multipage PDF. Start the jobs and check that
   progress, completion or errors are visible and the app remains responsive.
3. Open a completed job in Review. Check page order, image display, text and
   bounding boxes against the fixture. Edit text, save, mark a page Done, close
   Review and reopen it. Check that the edit and Done state persist.
4. Export a completed result and open the exported file. Check text, page
   order and any visible warnings against Review.
5. Close and reopen Textum. Check that completed jobs and saved results remain
   accessible.

## Extended checks

### Inputs and OCR

- Process an image, a folder and a multipage PDF with printed OCR. Check page
  count, order and representative text. Check a handwritten image with each
  available handwritten model and compare output with the reference.
- When relevant, exercise rotation, double-page splitting, color and grayscale
  images, faint text, blank pages and large pages. Check image orientation,
  visible page boundaries, text and bounding-box alignment.
- Try unsupported, corrupt or missing input and check that the app reports an
  error without presenting incomplete work as a successful result.

### Jobs and settings

- With automatic starting disabled, add several jobs and start them manually.
  Repeat with it enabled. Check queue behavior, progress and completion, then
  change the concurrency setting and check the behavior on the available
  device.
- Stop a running job, wait for it to stop, and restart it. Check its final
  state and result. Restarting discards that job's previous generated output
  and edits, so use a disposable job. Check bulk restart with disposable
  cancelled or failed jobs.
- Rename and refresh a job. Delete a disposable job and verify the displayed
  outcome. Close the app while processing, reopen it and inspect the job state
  and any previously saved results.
- Change a relevant setting, restart the app and verify it persists. Exercise
  the working-directory selection with a disposable directory.

### Review and export

- Navigate between pages, edit and save text, mark and unmark Done, and reopen
  Review. Check unsaved-change prompts and ensure one page's edits do not
  change another page.
- Check zoom, rotation, bounding-box visibility, and split/join editing against
  the displayed page. Confirm text and annotations remain aligned.
- Re-run OCR on a disposable page, decline the confirmation once, then confirm
  it. Check the resulting text and Done state. Cancel another run and check
  that its previous result remains usable.
- Export a page and a complete job in the formats relevant to the release.
  Open the files and inspect text, page order and formatting.

### Platforms and devices

Run the relevant smoke and extended checks on each supported OS and packaged
build. Include CPU and supported CUDA hardware when available, and check model
loading with network access disabled after resources have been installed.
Record unavailable hardware and unreproduced errors explicitly. Compare OCR
quality with human-readable references, especially on handwritten and dense
pages.
