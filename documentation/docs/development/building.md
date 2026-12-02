# Builds and Releases

## 🛠️ GitHub Actions

Standalone Windows and Linux distributions are built with the **Build and Release**
workflow in the app repository. An uncached build takes about **4 hours**.
Build time varies with the runner, platform and cache state.

1. Open the repository's **Actions** tab and select **Build and Release**
2. Click **Run workflow** and choose the branch or tag to build
3. Select `windows`, `linux` or `both`
4. Keep the memory, LTO and compilation-job defaults unless you are investigating a build change
5. Enable **Publish archive(s) and SHA-256 to Hugging Face** if this is a release
6. Approve the **build-approval** environment after preflight checks pass

The version comes from `app/__version__.py`. The workflow builds with Python
3.12 and Nuitka, caches compiler output, and uploads distribution archives and
build logs as Actions artifacts. Windows distributions use ZIP, Linux distributions
use TAR.GZ. Download and extract the complete archive to test it.

## Publishing

When publishing is enabled, the **release** environment requires approval before
the archive and its SHA-256 checksum are uploaded to the `windows` or `linux`
folder in the Hugging Face release dataset. The workflow also prepares a draft
GitHub Release with download links. Review that draft before publishing it.

- [Build and Release workflow](https://github.com/textum-ocr/app/actions/workflows/build.yml)
- [Distribution archives](https://huggingface.co/datasets/textum-org/releases/tree/main)

Models are downloaded separately through Model Hub. The standalone build includes
application dependencies, fonts and other runtime resources.

## Build Configuration

Shared packaging configuration lives in `packaging/`. Platform scripts and
release helpers live under `.github/workflows/scripts/`. Change build flags and
dependency pins there, then test through the workflow.

For application development, dependency setup is described in the repository
README. See [Internal Developer Notes](../internal/GUI-TESTING.md) for GUI testing.
