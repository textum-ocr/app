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

The documentation workflow builds on pull requests and publishes from `main` to
the `gh-pages` branch of `textum-ocr/textum-ocr.github.io`. Publishing requires
the `DOCS_DEPLOY_KEY` Actions secret in `textum-ocr/app` and a matching deploy key
with write access in the Pages repository. GitHub Pages serves the root of
`gh-pages` after that branch is selected as the publishing source.
