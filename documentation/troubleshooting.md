---
hide:
  - navigation
---

# Troubleshooting

Common issues and possible solutions.

## Installation Issues

### Models Not Detected
Models are downloaded inside the app via [Model Hub](user-guide/model-hub.md) and stored in `<working directory>/models/`.

- Open [Model Hub](user-guide/model-hub.md) and check whether the required model is marked **Installed** (handwritten jobs also require **YOLO Segmentation**)
- If a download was interrupted or marked **Incomplete**, click **Resume** in [Model Hub](user-guide/model-hub.md)
- On the [Home](user-guide/overview.md#home) screen, make sure a downloaded model is selected under **Model to use**
- Check free disk space and review the application log if downloads fail

### CUDA Issues

- Open **Settings > NVIDIA CUDA & GPU Diagnostics** and click **Check CUDA** to verify whether CUDA is detected, compatible with the bundled PyTorch build, and passing the live GPU test
- Windows and Linux: ensure NVIDIA drivers are installed and up-to-date
- Check CUDA version compatibility (12.8 is bundled in pre-built releases)
- Check free GPU memory (VRAM) in the diagnostics dialog
- If a GPU fault latched Textum into CPU mode for the current session, restart Textum to re-enable CUDA

## Runtime Issues

### Application Won't Start

- Check application log
- Run from command line for errors
- Check system requirements (RAM, disk)

### Slow Application start
- If your hardware is older you may experience a long application start

### Jobs Fail to Start

- Check input files exist and are accessible
- Verify file permissions
- Check disk space
- Ensure models loaded
- Check GPU memory
- Review application log

### Recognition Errors

- Check image quality (resolution, contrast)
- Verify correct job type (printed vs handwritten)
- Ensure correct language selected
- Try preprocessing images
- Check that model files are complete
- However, it may just be that the recognition methods currently implemented in Textum are not fit for your specific document style

### Out of Memory

- Reduce max concurrent jobs (Settings)
- Process smaller batches
- Close other applications
- Check available RAM/VRAM
- Process images individually

## User Interface Issues

### Interface Not Responding

- Running a job may be resource hungry and slow the entire system down
- Reduce concurrent jobs
- Check system resources
- Restart application
- Review log

## Performance Issues

### Slow Processing

- Check **Settings > NVIDIA CUDA & GPU Diagnostics > Check CUDA** to verify that CUDA is working (and check the application log to confirm the GPU is being used instead of CPU)
- Reduce image resolution if very large
- Process fewer pages at once
- Ensure models loaded properly
- Check system resources

### High Memory Usage

- Reduce concurrent jobs
- Process smaller batches
- Close other applications
- Restart app
- Monitor memory usage in task manager

## Export Issues

### Export Fails

- Check disk space
- Verify write permissions
- Ensure job completed
- Check file path length and restrictions (Windows)
- Try different format
- Review log

## Application Logs

Can be opened from the Settings.

**Location**: `<working directory>/log.txt`

Check logs for:

- Error messages
- Specific error codes
- Stack traces

## System Information for Reporting

When reporting issues, include:

- Output from **Settings > NVIDIA CUDA & GPU Diagnostics > Check CUDA > Copy Report** (includes OS, Textum version, GPU model, VRAM, PyTorch/CUDA, and driver versions)
- Python version, if running from a dev environment
- Relevant log file output
- Steps to reproduce

## Quick Fixes

- **Restart Application** - Fixes many temporary issues
- **Check Logs** - Provides specific error details
- **Verify Models** - Ensure all are present and complete
- **Check Resources** - RAM, disk space, GPU memory
