import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data import find, instructions, said, table, text_of, INPUTS


def messages(path, column):
    if not path.is_file():
        raise SystemExit(f"cannot find the file {path}")
    if path.suffix.lower() in (".csv", ".tsv", ".xlsx", ".xlsm"):
        rows = table(path, None if path.suffix.lower() in (".xlsx", ".xlsm") else text_of(path))
        keys = [k.strip() for k in next(rows, [])]
        name = find(keys, INPUTS, column)
        if not name:
            raise SystemExit(f"could not tell which column holds the message. Found: {', '.join(keys)}\ntell it with --input-col NAME")
        found = [row[keys.index(name)] for row in rows if keys.index(name) < len(row)]
    else:
        found = text_of(path).splitlines()
    return list(dict.fromkeys(" ".join(x.split()) for x in found if x.strip()))


def ask(url, key, model, system, text):
    body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]}
    request = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    for wait in (2, 8, 30, None):
        try:
            with urllib.request.urlopen(request, timeout=120) as r:
                return (said(json.load(r)) or "").strip()
        except urllib.error.HTTPError as e:
            if e.code not in (408, 409, 429) and e.code < 500 or wait is None:
                raise SystemExit(f"your AI provider refused the call ({e.code}): {e.read()[:300].decode(errors='replace')}")
        except OSError as e:
            if wait is None:
                raise SystemExit(f"could not reach your AI provider: {e}")
        time.sleep(wait)


def label(args):
    key, upstream = os.environ.get("OPENAI_API_KEY"), args.upstream
    if os.environ.get("ANTHROPIC_API_KEY") and ("anthropic.com" in (upstream or "") or not (upstream or key)):
        key, upstream = os.environ["ANTHROPIC_API_KEY"], "https://api.anthropic.com/v1"
    if not key:
        raise SystemExit("set your AI provider's key in OPENAI_API_KEY or ANTHROPIC_API_KEY first")
    upstream = (upstream or "https://api.openai.com/v1").rstrip("/")
    system, out = instructions(args.prompt), Path(args.out)
    if out.resolve() == Path(args.source).resolve():
        raise SystemExit("--out must be a different file from the one you are reading")
    todo, done = messages(Path(args.source), args.input_col), set()
    if out.is_file():
        with open(out, newline="", encoding="utf-8") as f:
            done = {row["input"] for row in csv.DictReader(f) if row.get("system") == system and row.get("input")}
    new = not out.is_file() or not out.stat().st_size
    todo = [x for x in todo if x not in done]
    print(f"{len(todo):,} messages to label with {args.model}" + (f", {len(done):,} already done" if done else ""), file=sys.stderr)
    with open(out, "a", newline="", encoding="utf-8") as f, ThreadPoolExecutor(4) as pool:
        w = csv.writer(f)
        if new:
            w.writerow(["system", "input", "output"])
        for start in range(0, len(todo), 40):
            part = todo[start:start + 40]
            for text, answer in zip(part, pool.map(lambda x: ask(upstream, key, args.model, system, x), part)):
                if answer:
                    w.writerow([system, text, answer])
            f.flush()
            print(f"  {min(start + 40, len(todo)):,} of {len(todo):,}", file=sys.stderr)
    print(f"saved to {out}\nnext: python3 ossify.pyz export {out}")
