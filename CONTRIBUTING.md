# Contributing to Textum

## Cloning

Clone this repository via ssh or https. Model weights are not stored in this repository; after setting up your environment, download them with `python scripts/fetch_models.py -p ./resources`.

## Branch Workflow

- **`main`** is the default branch.
- Create feature branches from `main` for all changes.
- Open pull requests from feature branches back into `main`.

## Getting changes into `main`

- Direct pushes to `main` are not allowed.
- Code can only enter `main` via pull requests.
- Every pull request should be reviewed before merging.

## Releases

Releases are made from `main`. When a release is ready:

1. Merge the release branch into `main` via a pull request.
2. Tag the resulting commit with the version number:
   ```
   git tag -a v<VERSION> -m "Release v<VERSION>"
   git push origin v<VERSION>
   ```

Use [semantic versioning](https://semver.org/): `MAJOR.MINOR.PATCH`.
