import re
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START = ("torch", "transformers", "safetensors", "numpy", "certifi", "tokenizers")
NAMES = re.compile(r"(licen[cs]e|copying|notice|copyright)", re.I)
RULE = "\n\n" + "=" * 78 + "\n"
MIT = """Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE."""


def needed():
    seen, todo = {}, list(START)
    while todo:
        name = re.sub(r"[-_.]+", "-", todo.pop()).lower()
        if name in seen:
            continue
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        seen[name] = dist
        for line in dist.requires or ():
            if "extra ==" not in line:
                todo.append(re.match(r"[\w.-]+", line)[0])
    return dict(sorted(seen.items()))


def text():
    parts, missing = [], []
    for name, dist in needed().items():
        info = dist.metadata
        kind = info.get("License-Expression") or next((c.split(" :: ")[-1] for c in info.get_all("Classifier") or () if c.startswith("License")), None) or (info.get("License") or "see below").split("\n")[0]
        found = [Path(dist.locate_file(f)) for f in dist.files or () if ".dist-info" in str(f) and NAMES.search(f.name)]
        body = "\n\n".join(f"--- {f.name} ---\n{f.read_text(encoding='utf-8', errors='replace').strip()}" for f in sorted(set(found)) if f.is_file())
        if not body and "Apache" in kind:
            body = Path(metadata.distribution("safetensors").locate_file(next(f for f in metadata.distribution("safetensors").files if NAMES.search(f.name)))).read_text(encoding="utf-8").strip()
        if not body:
            missing.append(name)
        parts.append(f"{name} {dist.version}\nLicense: {kind}\nFrom: https://pypi.org/project/{name}/{dist.version}/\n\n{body or 'License text: see the page above.'}")
    python = next((p for p in (Path(sysconfig.get_path("stdlib")) / "LICENSE.txt", Path(sys.base_prefix) / "LICENSE.txt", Path(sys.base_prefix) / "licenses" / "LICENSE.cpython.txt") if p.is_file()), None)
    if not python:
        raise SystemExit("no Python license found")
    parts.append(f"Python {sys.version.split()[0]}\nLicense: PSF-2.0\nFrom: https://www.python.org\n\n{python.read_text(encoding='utf-8').strip()}")
    parts.append("PyInstaller bootloader\nLicense: GPL-2.0-or-later WITH Bootloader-exception, and Apache-2.0\nFrom: https://pyinstaller.org\n\nThe start-up program is part of PyInstaller. Its license has an exception that lets programs packed with it use any license.")
    parts.append(f"potion-base-8M\nLicense: MIT\nFrom: https://huggingface.co/minishlab/potion-base-8M\nUsed for: the table of word meanings (meaning.bin), made smaller and with words added\n\nCopyright (c) The Minish Lab\n\n{MIT}")
    parts.append("Base models, not included, downloaded from Hugging Face when you first train\n\nBAAI/bge-small-en-v1.5, MIT License, https://huggingface.co/BAAI/bge-small-en-v1.5\nintfloat/multilingual-e5-small, MIT License, https://huggingface.co/intfloat/multilingual-e5-small")
    if missing:
        print("no license file in:", ", ".join(missing), file=sys.stderr)
    return "THIRD-PARTY PARTS IN OSSIFY\n\nOssify includes these parts made by others. Each keeps its own license." + RULE + RULE.join(parts) + "\n"


if __name__ == "__main__":
    out = text()
    (ROOT / "THIRD_PARTY.txt").write_text(out, encoding="utf-8", newline="\n")
    print(f"{len(out):,} characters, {len(needed())} packages")
