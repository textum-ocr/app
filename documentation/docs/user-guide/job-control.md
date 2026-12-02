# Job Control

The Job Control view displays jobs with their status, progress and available
actions. Jobs are sorted newest first. Scroll to the end and click
**Load More Jobs** to load older entries.

## Job Status

- **Pending** - Waiting to start
- **Running** - Processing input
- **Cancelled** - Stopped by the user
- **Error** - Processing failed, with details in the log
- **Complete** - Ready for review and export

Cards show job details and processing progress. CPU notices explain when a
model runs on CPU. Page statistics show skipped pages and may flag a
completeness mismatch or summary/partial output. Check these notices when
reviewing a result.

## Starting and Stopping

With **Auto-start Jobs** enabled, new jobs start when capacity is available.
You can also click **Start** on a pending job. The scheduler starts waiting
jobs as slots become available.

**Max Concurrent Jobs** defaults to 3. On CUDA hosts, normal jobs are limited
to one at a time to control GPU use. Review OCR reruns share GPU access with
normal processing. On CPU-only hosts, the configured concurrency limit applies.

Click **Stop** to cancel a running job. Processing stops at the next safe point,
so cancellation may take some time.

## Restarting Jobs

Click **Restart** on a cancelled or failed job to process its input again.
The header action **Restart cancelled / failed jobs** requeues all eligible jobs,
including jobs beyond the currently visible list.

Restarting discards the job's previous generated results and manual edits.
To repeat recognition for one page while preserving the other pages, use
**Re-run OCR** in [Review](review-interface.md).

## Review and Export

Click **Review** on a completed job to check and edit its pages.
**Export** opens the export dialog for the whole job. You can also rename jobs
or delete jobs you no longer need. Hover over a job name to see its internal ID
when reporting an issue.
