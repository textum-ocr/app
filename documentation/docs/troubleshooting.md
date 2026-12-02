# Troubleshooting

## Models Missing or Jobs Will Not Start

Open **Model Hub** and check that the selected recognition model is installed.
Handwritten jobs also require **YOLO Segmentation**. Use **Resume / Repair**
for an incomplete download, then select the model under **Model to use** on Home.

Check that input files are accessible and that there is enough disk space for
the downloaded models and generated page images. Model downloads need internet
access. Recognition works offline after installation.

## Slow Processing or High Memory Use

Check the job card and application log for the device being used. CPU recognition
can be slow, especially with Churro3B. A supported CUDA GPU and enough free GPU
memory help with recognition. Segmentation runs on CPU.

Close other memory-heavy applications and reduce concurrent CPU jobs in Settings.
Consider TrOCR for suitable handwriting when Churro3B is too demanding.
Compare the output on representative pages before processing a large collection.

## Skipped Pages or Unexpected Text

Printed-page screening can skip pages without valid text regions. Open the page
in Review and inspect the reason and original image. If it contains text, click
**Re-run OCR** to recognize it without screening.

Check job type, model choice, image orientation and scan quality. The language
setting controls dictionary highlighting. It does not choose a different recognition
model. Save a copy of important edits before rerunning OCR, since successful
page reruns replace those edits.

## Older Jobs and Application Data

Linux/macOS installations previously using `~/.cache/textum-data/` receive a
migration dialog at startup. See [Settings](user-guide/settings.md) for current
storage locations.

Older v1 job results require `scripts/migrate_job_schema_v1_to_v2.py` before
Review can open them. Back up the results and read the script's `--help` before
performing a migration.

## Export or Startup Problems

Extract the complete distribution before launching Textum. Keep its runtime files
together. For export errors, check the destination's permissions and free space,
save edits and try another export format.

## Reporting an Issue

Open the application log from Settings. It is stored as
`<working directory>/log.txt`. Include the Textum version shown on Home, operating
system, selected model, device and driver information, relevant log messages,
and the steps needed to reproduce the problem.
