import csv
import io
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

INPUTS = ("input", "text", "message", "ticket", "query", "question", "body", "content", "prompt", "user", "utterance", "request")
OUTPUTS = ("output", "label", "category", "intent", "tag", "class", "answer", "response", "completion", "result", "assistant")
SYSTEMS = ("system", "system_prompt", "system prompt", "instructions")
NOT_TEXT = {"id", "ids", "date", "time", "at", "count", "number", "url", "status", "length", "score"}
SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def text_of(path):
    data = path.read_bytes()
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def find(keys, wanted, chosen=None, taken=None):
    keys = [k for k in keys if k and k != taken]
    lower = {k.strip().lower(): k for k in keys}
    if chosen:
        if chosen.strip().lower() not in lower:
            raise SystemExit(f"no column or field named {chosen}. Found: {', '.join(keys)}")
        return lower[chosen.strip().lower()]
    for name in wanted:
        if name in lower:
            return lower[name]
    for name in wanted:
        for key in lower:
            words = re.split(r"[\W_]+", key)
            if name in words and not NOT_TEXT & set(words):
                return lower[key]
    return None


def flat(value):
    if isinstance(value, str):
        return value
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        parts = [part if isinstance(part, str) else part.get("text") if isinstance(part, dict) else None for part in value]
        return "".join(parts) if parts and all(isinstance(p, str) for p in parts) else None
    return None


def said(value):
    if not isinstance(value, dict):
        return flat(value)
    if isinstance(value.get("body"), dict):
        return said(value["body"])
    if isinstance(value.get("choices"), list) and value["choices"]:
        first = value["choices"][0]
        return flat((first.get("message") or {}).get("content")) if isinstance(first, dict) else None
    if isinstance(value.get("output"), list):
        parts = [flat(item.get("content")) for item in value["output"] if isinstance(item, dict) and item.get("type") == "message"]
        return "".join(p for p in parts if p) or None
    for key in ("content", "text", "output"):
        if flat(value.get(key)) is not None:
            return flat(value[key])
    return None


def from_chat(record):
    holder = record
    for key in ("request", "body"):
        if isinstance(holder.get(key), dict) and "messages" in holder[key]:
            holder = holder[key]
    messages = holder.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return None
    system = [flat(holder.get("system"))] + [flat(m.get("content")) for m in messages if m.get("role") in ("system", "developer")]
    users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if len(users) != 1:
        return "skip", "more than one user message" if users else "no user message", None
    output = None
    after = messages[users[0] + 1:]
    if after and after[-1].get("role") == "assistant":
        output = flat(after[-1].get("content"))
    for key in ("response", "output", "completion", "result"):
        if output is None and key in record:
            output = said(record[key])
    if output is None and "choices" in record:
        output = said(record)
    return "\n".join(s for s in system if s), flat(messages[users[0]].get("content")), output


def excel(path):
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            shared = []
            if "xl/sharedStrings.xml" in names:
                shared = ["".join(t.text or "" for t in item.iter(SHEET + "t")) for item in ElementTree.fromstring(z.read("xl/sharedStrings.xml"))]
            sheets = sorted((n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)), key=lambda n: int(re.findall(r"\d+", n)[0]))
            root = ElementTree.fromstring(z.read(sheets[0]))
    except (zipfile.BadZipFile, IndexError, KeyError, ElementTree.ParseError):
        raise SystemExit("could not open that Excel file; save it as CSV and try again")
    for row in root.iter(SHEET + "row"):
        cells = {}
        for place, cell in enumerate(row.iter(SHEET + "c")):
            letters = re.match(r"[A-Z]+", cell.get("r") or "")
            if letters:
                place = 0
                for letter in letters[0]:
                    place = place * 26 + ord(letter) - 64
                place -= 1
            value = cell.find(SHEET + "v")
            if cell.get("t") == "inlineStr":
                cells[place] = "".join(t.text or "" for t in cell.iter(SHEET + "t"))
            elif value is not None and value.text is not None:
                cells[place] = shared[int(value.text)] if cell.get("t") == "s" else value.text
        yield [cells.get(i, "") for i in range(max(cells) + 1)] if cells else []


def table(path, text):
    if text is None:
        return (row for row in excel(path) if any(c.strip() for c in row))
    csv.field_size_limit(2 ** 31 - 1)
    first = re.sub(r'"[^"]*"', "", text.lstrip().split("\n", 1)[0])
    mark = max(",;\t|", key=first.count)
    return (row for row in csv.reader(io.StringIO(text.replace("\0", ""), newline=""), delimiter=mark) if any(c.strip() for c in row))


def objects(text):
    try:
        whole = json.loads(text)
        if isinstance(whole, dict) and "messages" not in whole and "input" not in whole:
            whole = next((v for v in whole.values() if isinstance(v, list) and v and isinstance(v[0], dict) and "message" not in v[0]), whole)
        return (whole if isinstance(whole, list) else [whole]), 0
    except ValueError:
        pass
    items, bad = [], 0
    for line in text.split("\n"):
        if line.strip():
            try:
                value = json.loads(line)
                items += value if isinstance(value, list) else [value]
            except ValueError:
                bad += 1
    if not items:
        raise SystemExit("could not read this file. Export it as CSV, Excel or JSON lines")
    return items, bad


def records(path, input_col=None, output_col=None, say=None):
    kind = path.suffix.lower()
    if kind == ".xls":
        raise SystemExit("this is the old Excel format; save it as .xlsx or CSV and try again")
    text = None if kind in (".xlsx", ".xlsm") else text_of(path)
    looks_json = text is not None and text.lstrip()[:1] in ("{", "[")
    if kind in (".csv", ".tsv", ".txt", ".xlsx", ".xlsm") and not (kind == ".txt" and looks_json):
        rows = table(path, text)
        keys = [k.strip() for k in next(rows, [])]
        given = find(keys, INPUTS, input_col)
        wanted = find(keys, OUTPUTS, output_col, given)
        if not given or not wanted:
            raise SystemExit(f"could not tell which columns hold the message and the answer. Found: {', '.join(k for k in keys if k) or 'nothing'}\n"
                             "tell it with --input-col NAME --output-col NAME")
        system = next((k for k in keys if k.lower() in SYSTEMS and k not in (given, wanted)), None)
        if say:
            say(f"message column: {given}, answer column: {wanted}" + (f", instructions column: {system}" if system else ""))
        at = [keys.index(k) if k else None for k in (system, given, wanted)]
        for row in rows:
            yield tuple(row[i] if i is not None and i < len(row) else None for i in at)
        return
    items, bad = objects(text)
    for _ in range(bad):
        yield "skip", "not valid JSON", None
    for record in items:
        if not isinstance(record, dict):
            yield "skip", "not an object", None
            continue
        chat = None if input_col else from_chat(record)
        if chat:
            yield chat
            continue
        given = find(record, INPUTS, input_col)
        wanted = find(record, OUTPUTS, output_col, given)
        system = next((k for k in record if k.strip().lower() in SYSTEMS), None)
        yield record.get(system) if system else None, flat(record.get(given)), said(record.get(wanted)) if wanted else None


def read(path, input_col=None, output_col=None, default=None, say=None):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"cannot find the file {path}")
    rows, skipped = [], Counter()
    for system, text, output in records(path, input_col, output_col, say):
        if system == "skip" and output is None:
            skipped[text] += 1
        elif not text or not text.strip():
            skipped["no message"] += 1
        elif not output or not output.strip():
            skipped["no answer"] += 1
        else:
            system = flat(system)
            if default and not (system or "").strip():
                system = default
            rows.append({"system": system, "input": text.strip(), "output": output.strip()})
    return rows, skipped


def instructions(value):
    if not value:
        return None
    try:
        if Path(value).is_file():
            return text_of(Path(value)).strip()
    except (OSError, ValueError):
        pass
    return value


def prepare(args):
    from core import tasks_of, unfit
    source = Path(args.source)
    out = Path(args.out)
    if out.exists() and source.exists() and out.resolve() == source.resolve():
        out = out.with_name(out.stem + "-ready.csv")
    rows, skipped = read(source, args.input_col, args.output_col, instructions(args.system), lambda t: print(t, file=sys.stderr))
    if not rows:
        raise SystemExit("found no usable examples" + (f" ({', '.join(f'{n} {r}' for r, n in skipped.items())})" if skipped else ""))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system", "input", "output"])
        w.writerows((r["system"] or "", r["input"], r["output"]) for r in rows)
    print(f"wrote {len(rows):,} examples to {out}")
    for reason, n in skipped.most_common():
        print(f"  skipped {n:,}: {reason}")
    for number, (system, pairs) in enumerate(tasks_of([rows]), 1):
        labels = Counter(y for _, y in pairs)
        name = " ".join((system or "(no instructions)").split())
        print(f"task {number}: {len(pairs):,} different examples, {len(labels)} different answers  [{name[:60] + '...' if len(name) > 60 else name}]")
        reason = unfit(pairs)
        print(f"  {reason}: stays on the big AI" if reason else f"  looks good. most common: {', '.join(f'{l} ({n})' for l, n in labels.most_common(3))}")
    print(f"next: python3 ossify.pyz {out}")
