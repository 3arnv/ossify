# Ossify

Answers the repeat AI calls that sort text into categories on the user's own computer: code rules first, a small model second, the big AI last.

This code is private. People get the locked program, not this. User docs are at https://tryossify.com/docs.html and https://tryossify.com/api.html.

## Run it from the code

```
uv venv --python 3.13 .v && uv pip install --python .v -r make/requirements.txt
.v/bin/python cli.py
.v/bin/python -m pytest -q tests
```

## What is where

| File | Job |
| --- | --- |
| `cli.py`, `app.py`, `app.html` | commands and the browser app |
| `core.py`, `neural.py`, `meaning.py`, `meaning.bin` | learning and answering |
| `proxy.py`, `formats.py`, `dashboard.html` | the local server and each provider's format |
| `export.py`, `inline.ts`, `inline.txt`, `common.txt` | the one code file |
| `data.py`, `label.py`, `demo_data.py` | reading and making examples |
| `install.py`, `LICENSE.txt` | license, base model, certificates |
| `make/` | turns all of it into the locked program |

If you change a function that Python exports use, run `python make/common.py`. A test fails if you forget.

## Make a release

1. Change `VERSION` in `core.py` and push. The repo must be private first.
2. Run the "build programs" action. It compiles every file to machine code, checks that no source is left in the result, and runs every test on the finished program for Windows, Mac and Linux.
3. Download the four results, make `SHA256SUMS`, and publish them as a release on `3arnv/ossify-site`, which has to stay public. The installers and the Dockerfile always take the latest release there.

On a private repo the free plan has 2,000 minutes a month, and Mac minutes count 10 times.
