# Settings

<figure style="margin-bottom: 0;">
  <img src="/resources/screens/settings.png" alt="Settings View" style="border: 1px solid #ccc;">
  <figcaption style="text-align: center; font-style: italic; color: #666; margin-top: 0.5em; margin-bottom: 0;">Settings view for configuring application preferences</figcaption>
</figure>

## General

### Auto-Start Jobs
Automatically start newly created jobs.

### Notification Sound
Play a sound when jobs complete.

### Check for Updates
Automatically checks GitHub Releases on startup and displays a quiet inline notice on the [Home](overview.md#home) screen when a newer version is available.

- **Default**: Enabled
- **Offline behavior**: Fails silently when your PC has no internet access
- **Check now**: Runs a live check immediately and opens the update instructions dialog if a newer release is found

### Max Concurrent Jobs
Maximum jobs to process simultaneously on CPU-only systems (CUDA GPU hosts run 1 GPU job at a time).

- **Default**: 3
- **Note**: Higher values use more resources and may slow down your PC

### NVIDIA CUDA & GPU Diagnostics
Opens a diagnostics dialog (**Check CUDA**) that checks whether NVIDIA CUDA is available and working, runs a live GPU kernel test, and reports your detected GPU(s), VRAM, compute capability, PyTorch/CUDA/cuDNN versions, NVIDIA driver version, and ONNX Runtime providers. Includes a **Copy Report** button for bug reports.

### Application Log
Opens the application log (`<working_directory>/log.txt`) in your default text editor.

### Debug Logging
Enables verbose debug-level logging, including per-image memory stats and internal pipeline details.

## Advanced

### Working Directory
Read-only display of the folder where Textum stores your jobs, results, logs, and downloaded models, with an **Open Folder** button to open it in your file manager.

Default locations are:

- **Linux**: `~/.local/share/textum-data/` (`$XDG_DATA_HOME/textum-data`)
- **Windows**: `%LOCALAPPDATA%\textum-data\`
- **macOS**: `~/Library/Application Support/textum-data/`

If you upgrade on Linux or macOS from an older version that stored data in `~/.cache/textum-data/`, Textum prompts you to migrate your existing jobs and settings on launch.

### Reset Review Help Dialog
If you selected `Don't show this again` in the explanatory pop-up when opening the review view, this option resets that preference.

Model downloads are managed in [Model Hub](model-hub.md), and active models are selected on the [Home](overview.md#home) screen.
