# Contributing to Textum

## Model Info

Model weights are not stored in this repository. They are downloaded on demand in the app via Model Hub.

## Branch Workflow

- **`main`** is the default branch.
- Create feature branches from `main` for all changes.
- Open pull requests from feature branches back into `main`.

## Getting changes into `main`

- Direct pushes to `main` are not allowed.
- Code can only enter `main` via pull requests.
- Every pull request should be reviewed before merging.

## Releases

Releases are built and published from `main` using [semantic versioning](https://semver.org/) (`MAJOR.MINOR.PATCH`).

1. **Bump the version** in `app/__version__.py` (`__version__ = "<VERSION>"`) on your feature branch, then commit and push.
2. **Merge to `main`** via a pull request (ensure the branch is up to date and reviewed).
3. **Run the Build and Release workflow** (`.github/workflows/build.yml`) from `main` in GitHub Actions:
   - Preflight tests run first and pause at the **Approve Build** gate (`build-approval` environment).
   - Approve the build to compile the Windows and Linux standalone archives.
   - Once both builds succeed, approve the **Publish** gate (`release` environment) to upload the archives to Hugging Face (`textum-org/releases`) and create or update the draft GitHub Release `v<VERSION>`.
4. **Tag the commit on `main`** after the build succeeds:
   ```bash
   git checkout main
   git pull origin main
   git tag -a v<VERSION> -m "Release v<VERSION>"
   git push origin v<VERSION>
   ```
5. **Publish the GitHub Release** by reviewing and editing the release notes on the draft `v<VERSION>` release on GitHub, then clicking **Publish release**.
