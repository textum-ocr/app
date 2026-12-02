# Settings

## General

- **Auto-start Jobs** starts new jobs automatically when capacity is available
- **Notification Sound** plays a sound when jobs finish
- **Max Concurrent Jobs** sets the CPU job concurrency limit, with a default of 3

CUDA jobs are limited to one at a time. See [Job Control](job-control.md).
Model Hub has its own switch for the model download completion sound.

## Model Selection

Choose the recognition model for printed and handwritten jobs. The selectors
on Home and in Settings share the same saved choices. Download the models in
[Model Hub](model-hub.md) before starting recognition.

The selected model is resolved when a job starts. Changing the setting while
a job is already running takes effect for later starts. Review reruns use the
page's recorded engine when it is available.

## Working Directory

The working-directory card shows where job data, results and logs are stored.
Click **Open Folder** to open it. The path is displayed read-only in Settings.

Default application data locations are listed below.

| Platform | Location |
| --- | --- |
| Windows | `%LOCALAPPDATA%/textum-data/` |
| Linux | `$XDG_DATA_HOME/textum-data/`, or `~/.local/share/textum-data/` |
| macOS development environment | `~/Library/Application Support/textum-data/` |

Downloaded models live in `models/` under the application data directory.
Existing Linux/macOS installations using `~/.cache/textum-data/` are offered
a migration at startup. Follow the migration dialog before continuing.

## Application Log and Review Help

Open the application log from Settings. It is saved as `log.txt` in the working
directory. Enable debug logging when more detail is needed for an investigation.

**Reset Review Help Dialog** restores the explanatory dialog if you previously
selected **Don't show this again** in Review.
