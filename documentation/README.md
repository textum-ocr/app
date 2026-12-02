# Textum Documentation

This directory contains the MkDocs source for the [documentation](https://textum-ocr.github.io/) of the [Textum app](https://github.com/textum-ocr/app).

## Emoji Coding

To make it easier to see what's relevant for who these emoji codings are used:

- 😀 Users
- 🛠️ Developers
- ▶️ Next Steps

## Serving Locally

```bash
# install dependencies
uv sync --locked
# serve documentation locally
uv run mkdocs serve
```

The documentation will be available at `http://127.0.0.1:8000`

## Building

To build the static site:

```bash
uv run --locked mkdocs build --clean --strict
```

Output will be in the `site/` directory.

## Publishing

The app workflow checks documentation on pull requests. After a successful build
on `main`, it sends the app commit SHA to the Pages workflow in
`textum-ocr/textum-ocr.github.io`. That workflow builds `documentation/` at the
specified commit and publishes the resulting Pages artifact.

Automatic publishing uses the `DOCS_PAGES_DISPATCH_TOKEN` secret in `textum-ocr/app`.
The token needs **Actions: Read and write** on the Pages repository. You can also
run **Deploy Documentation** manually from the Pages repository’s Actions tab
with the SHA of a commit on `textum-ocr/app`’s `main` branch.
