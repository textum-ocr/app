# Job Control

## Overview

The Job Control view displays all jobs with their current status, allowing you to:

- Monitor job progress
- Start and stop jobs
- Start reviewing completed jobs
- Export results
- Manage the job queue

The jobs are sorted by creation time (newest first). By default, up to 100 newest jobs are shown per page, and you can load more by scrolling to the bottom and clicking `Load More Jobs`.

<figure style="margin-bottom: 0;">
  <img src="/resources/screens/jobs.png" alt="Job Control View" style="border: 1px solid #ccc;">
  <figcaption style="text-align: center; font-style: italic; color: #666; margin-top: 0.5em; margin-bottom: 0;">Job Control view showing all jobs with their status</figcaption>
</figure>

## Job Status

Jobs can be in these states:

- **Pending** - Was not auto-started, has to be started manually
- **Running** - Currently processing your input files
- **Cancelled** - Stopped manually by user
- **Error** - Error occurred during processing (check logs)
- **Complete** - Finished successfully, ready for review

## Starting Jobs

### Auto-Start (Default)

If `Auto-start Jobs` is enabled in Settings (enabled by default):

- Newly created jobs start automatically
- Respects the concurrent job limit

### Manual Start

If `Auto-start Jobs` is disabled:

- Jobs remain in Pending state
- Click the `Start` button on a job to begin processing
- Useful for controlling when processing begins

## Concurrent Jobs

The `Max Concurrent Jobs` setting limits how many jobs run simultaneously on CPU-only machines:

- Default: 3 jobs (on CUDA GPU hosts, Textum runs 1 GPU job at a time to avoid VRAM contention)
- If limit is reached, new jobs wait in Pending state
- Start them manually when a slot becomes available
- Higher values use more system resources

## Job Actions

### Start
Manually start a pending job. Only available when:

- Job is in Pending state

### Stop
Stop a running job:

- Click `Stop` on a running job
- Processing halts _soon_. Because jobs are executed in the background, it is currently not possible to immediately force a job to cancel
- Job state changes to Cancelled

### Restart
Re-run a cancelled or failed job from scratch:

- Click `Restart` on a cancelled or failed job, or click `Restart cancelled / failed jobs` in the header to requeue all cancelled and failed jobs in bulk
- Restarting permanently discards any previous generated results, edits, and processed images for that job

### Review
Open the [Review Interface](review-interface.md) for completed jobs:

- Click `Review` on a complete job
- Opens side-by-side review interface
- Make corrections and verify recognized text

### Rename & Delete
- Click `Rename` on a completed job to give it a new name
- Click `Delete` on a non-running job to move its result file, integrity metadata, and processed images to the system trash

### Export
[Export](export-options.md) results directly from Job Control:

- Click `Export` on a complete job
- Choose format and destination
- Exports all pages with corrections

## Monitoring Progress

While jobs are running:

- Progress indicators show processing state
- Job list refreshes every 15 seconds
- If a job falls back from GPU to CPU (for example due to insufficient VRAM), a notice is shown on the job card
- Completed job cards also display notices if any pages were skipped or recovered

<figure style="margin-bottom: 0;">
  <img src="/resources/screens/job-running.png" alt="Running Job" style="border: 1px solid #ccc;">
  <figcaption style="text-align: center; font-style: italic; color: #666; margin-top: 0.5em; margin-bottom: 0;">A job running with progress indicators</figcaption>
</figure>

## Tips

- **Monitor resources** - Running multiple jobs simultaneously uses more system resources and may slow down your PC
- **Check failed jobs** - Review application log for error details
- **Inspect internal job ID** - Hover over a job's name on its card to view its internal UUID

## ▶️ Related

- [Creating Jobs](creating-jobs.md) - How to create new jobs
- [Review Interface](review-interface.md) - Reviewing and correcting results
- [Export Options](export-options.md) - Exporting your work
- [Settings](settings.md) - Configure auto-start and concurrent jobs

