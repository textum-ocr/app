# Textum Documentation

This directory contains the MkDocs source for the [documentation](https://textum-ocr.github.io/) of the [Textum app](https://github.com/textum-ocr/app).

## Emoji Coding

To make it easier to see what's relevant for who these emoji codings are used:

- 😀 Users
- 🛠️ Developers
- ▶️ Next Steps

## Serving Locally

Run from the app repository root. `uv run --project documentation` installs the
locked documentation dependencies, including Material and the Markdown extensions.

```bash
uv run --project documentation --locked mkdocs serve -f documentation/mkdocs.yml
```

The documentation will be available at `http://127.0.0.1:8000`

## Building

To build the static site:

```bash
uv run --project documentation --locked mkdocs build -f documentation/mkdocs.yml --clean --strict
```

Output will be in `documentation/site/`.

## Publishing

The app workflow checks documentation on pull requests. After a successful build
on `main`, it sends the app commit SHA to the Pages workflow in
`textum-ocr/textum-ocr.github.io`. That workflow builds `documentation/` at the
specified commit and publishes the resulting Pages artifact.

Automatic publishing authenticates through a GitHub App owned by `textum-ocr`,
installed on `textum-ocr.github.io` with **Actions: Read and write** permission.
In `textum-ocr/app`, set the Actions secret `DOCS_APP_CLIENT_ID` to the App's
Client ID and the Actions secret `DOCS_APP_PRIVATE_KEY` to its PEM private key.
The workflow generates a short-lived installation token for each deployment.
You can also
run **Deploy Documentation** manually from the Pages repository’s Actions tab
with the SHA of a commit on `textum-ocr/app`’s `main` branch.
