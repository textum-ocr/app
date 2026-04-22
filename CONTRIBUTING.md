# Contributing to Textum

## Cloning

Clone this repository via ssh or https and make sure you have set-up git lfs locally. The model weights for Kosmos2.5 (OCR) and TrOCR (HTR) are kept in git lfs storage.

## Branch Workflow

- **`develop`** is the default branch. All ongoing development happens here.
- **`main`** is the release branch. It only contains stable, versioned releases.

## Getting changes into `main`

Direct pushes to `main` are not allowed. Code can only enter `main` via merge requests from `develop`. Every merge request should be reviewed before merging.

## Releases

Releases are made from `main`. When a release is ready:

1. Merge the release branch into `main` via a merge request.
2. Tag the resulting commit with the version number:
   ```
   git tag -a v<VERSION> -m "Release v<VERSION>"
   git push origin v<VERSION>
   ```

Use [semantic versioning](https://semver.org/): `MAJOR.MINOR.PATCH`.
