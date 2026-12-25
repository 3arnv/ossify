import csv
import hashlib
import io
import json
import re
import sys
import zipfile
import zlib
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

INPUTS = ("input", "text", "message", "ticket", "query", "question", "body", "content", "prompt", "user", "utterance", "request")
OUTPUTS = ("output", "label", "category", "intent", "tag", "class", "answer", "response", "completion", "result", "assistant")
SYSTEMS = ("system", "system_prompt", "system prompt", "instructions")
NOT_TEXT = {"id", "ids", "date", "time", "at", "count", "number", "url", "status", "length", "score"}
SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


PRIVATE = re.compile(
    r"(?P<email>[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,4})"
    r"|(?P<iban>\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b)"
    r"|(?P<card>(?<![\w-])\d(?:[ -]?\d){12,18}(?![\w-]))"
    r"|(?P<id>(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-]))"
    r"|(?P<phone>(?<![\w-])(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,5}\)[ .-]?|\d{2,5}[ .-])\d{3,4}[ .-]?\d{3,4}(?![\w-])|\+\d{8,15}(?!\w)|(?<![\w-])\d{10,12}(?![\w-]))")


def real_card(text):
    digits = [int(d) for d in text if d.isdigit()][::-1]
    return (sum(digits[::2]) + sum(sum(divmod(2 * d, 10)) for d in digits[1::2])) % 10 == 0


def hide(text):
    return PRIVATE.sub(lambda m: m[0] if m.lastgroup == "card" and not real_card(m[0]) else f"[hidden_{m.lastgroup}]", text)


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
        if isinstance(value, list) and value and isinstance(value[-1], dict) and value[-1].get("role") == "assistant":
            return said(value[-1])
        return flat(value)
    calls = value.get("tool_calls")
    if isinstance(calls, list) and calls:
        return (calls[0].get("function") or {}).get("arguments") if len(calls) == 1 and isinstance(calls[0], dict) else None
    if isinstance(value.get("body"), dict):
        return said(value["body"])
    if isinstance(value.get("choices"), list) and value["choices"]:
        first = value["choices"][0]
        return said(first.get("message")) if isinstance(first, dict) else None
    if isinstance(value.get("output"), list):
        parts = [flat(item.get("content")) for item in value["output"] if isinstance(item, dict) and item.get("type") == "message"]
        return "".join(p for p in parts if p) or None
    if isinstance(value.get("content"), list):
        used = [part for part in value["content"] if isinstance(part, dict) and part.get("type") == "tool_use"]
        if used:
            return json.dumps(used[0].get("input")) if len(used) == 1 else None
        value = {**value, "content": [part for part in value["content"] if not (isinstance(part, dict) and part.get("type") in ("thinking", "redacted_thinking"))]}
    for key in ("content", "text", "output"):
        if flat(value.get(key)) is not None:
            return flat(value[key])
    return None


def print_of(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:8]


def single(messages, system):
    systems, others = [system] if system else [], []
    for m in messages:
        if m["role"] in ("system", "developer"):
            systems.append(flat(m["content"]))
        else:
            others.append((m["role"], flat(m["content"]), len(m.keys() & {"tool_calls", "tool_call_id", "function_call"})))
    roles = [role for role, _, _ in others]
    if None in systems or not 0 < len(others) < 60 or roles != (["user", "assistant"] * len(roles))[:len(roles)] or roles[-1] != "user" or any(text is None or extra for _, text, extra in others):
        return None
    turns = [text for _, text, _ in others[:-1]]
    if turns:
        systems.append(f"[after {len(turns)} example messages, {print_of(turns)}]")
    return ("\n".join(systems), others[-1][1], bool(turns)) if others[-1][1].strip() else None


def camel(value):
    return {re.sub(r"_([a-z])", lambda m: m[1].upper(), k): v for k, v in value.items()}


def gemini(body):
    return camel(body.get("generationConfig") or body.get("generation_config") or {})


def shape(body):
    settings, prompt = gemini(body), body.get("prompt")
    wanted = [prompt if isinstance(prompt, dict) else None, body.get("tools"), (body.get("response_format") or {}).get("json_schema"), ((body.get("text") or {}).get("format") or {}).get("schema"),
              (body.get("output_config") or {}).get("format"), body.get("output_format"), settings.get("responseSchema"), settings.get("responseJsonSchema")]
    return f"[answer format {print_of([w for w in wanted if w])}]" if any(wanted) else None


def unpacked(value):
    if isinstance(value, str) and value.lstrip()[:1] in ("{", "["):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def turns_in(value):
    return isinstance(value, dict) and "messages" in value or isinstance(value, list) and bool(value) and all(isinstance(m, dict) and "role" in m for m in value)


def reply_in(value):
    inner = unpacked(value)
    if turns_in(inner) or isinstance(inner, dict) and ({"role", "choices"} & set(inner) or inner.get("type") == "message" or inner.get("object") == "response"):
        return said(inner)
    if isinstance(value, dict) and said(value) is None:
        return json.dumps(value) if value and not {"content", "text", "output", "body", "tool_calls"} & set(value) else None
    return said(value)


def from_chat(record):
    holder = record
    for key in ("request", "body", "input", "inputs", "prompt", "messages"):
        inner = unpacked(holder.get(key))
        if isinstance(inner, list) and inner and all(isinstance(m, dict) and "role" in m for m in inner):
            inner = {**holder, "messages": inner} if key != "messages" else {**holder, key: inner}
        if isinstance(inner, dict) and "messages" in inner:
            holder = inner
    messages = holder.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return None
    output, asked = None, messages
    if messages and messages[-1].get("role") == "assistant":
        output, asked = said(messages[-1]), messages[:-1]
    try:
        found = single(asked, flat(holder.get("system")))
    except KeyError:
        found = None
    if not found:
        return "skip", "a longer chat, or no user message", None
    for key in ("response", "output", "outputs", "completion", "result"):
        if output is None and record.get(key):
            output = reply_in(record[key])
    if output is None and "choices" in record:
        output = said(record)
    system = "\n".join(filter(None, (found[0], shape(holder) if isinstance(holder.get("tools") or holder.get("response_format"), (list, dict)) else None)))
    return system, found[1], output, found[2]


def cells_of(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            shared = ["".join(t.text or "" for part in item if part.tag != SHEET + "rPh" for t in part.iter(SHEET + "t")) for item in ElementTree.fromstring(z.read("xl/sharedStrings.xml"))]
        sheets = sorted((n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)), key=lambda n: int(re.findall(r"\d+", n)[0]))
        root = ElementTree.fromstring(z.read(sheets[0]))
    for row in root.iter(SHEET + "row"):
        cells = {}
        for place, cell in enumerate(row.iter(SHEET + "c")):
            letters = re.match(r"[A-Z]+", cell.get("r") or "")
            if letters:
                place = 0
                for letter in letters[0]:
                    place = place * 26 + ord(letter) - 64
                place -= 1
            if place >= 16384:
                raise ValueError("too many columns")
            value = cell.find(SHEET + "v")
            if cell.get("t") == "inlineStr":
                cells[place] = "".join(t.text or "" for t in cell.iter(SHEET + "t"))
            elif value is not None and value.text is not None:
                cells[place] = shared[int(value.text)] if cell.get("t") == "s" else value.text
        yield [cells.get(i, "") for i in range(max(cells) + 1)] if cells else []


def excel(path):
    try:
        yield from cells_of(path)
    except PermissionError:
        raise
    except (zipfile.BadZipFile, zlib.error, ElementTree.ParseError, OSError, EOFError, LookupError, ValueError, RuntimeError, MemoryError):
        raise SystemExit("could not open that Excel file; save it as CSV and try again")


def table(path, text):
    if text is None:
        return (row for row in excel(path) if any(c.strip() for c in row))
    csv.field_size_limit(2 ** 31 - 1)
    told = re.match(r"\s*\"?sep=(.)\"?\r?\n", text)
    text = text[told.end():] if told else text
    mark = told[1] if told else max(",;\t|", key=re.sub(r'"[^"]*"', "", text.lstrip().split("\n", 1)[0]).count)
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
            before, text, output = (row[i] if i is not None and i < len(row) else None for i in at)
            chat = from_chat({"system": before, "input": text, "output": output}) if turns_in(unpacked(text)) else None
            yield chat or (before, text, reply_in(output))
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
        yield record.get(system) if system else None, flat(record.get(given)), reply_in(record.get(wanted)) if wanted else None


def read(path, input_col=None, output_col=None, default=None, say=None):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"cannot find the file {path}")
    try:
        path.open("rb").close()
    except OSError as e:
        raise SystemExit(f"could not open {path}: {e.strerror}. If it is open in Excel or another program, close it there and try again")
    rows, skipped, chats = [], Counter(), Counter()
    for system, text, output, *turns in records(path, input_col, output_col, say):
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
            chats[system] += any(turns)
            rows.append(({"system": system, "input": text.strip(), "output": output.strip()}, any(turns)))
    kept = [row for row, turns in rows if not turns or chats[row["system"]] >= 5]
    if len(kept) < len(rows):
        skipped["a longer chat, or no user message"] += len(rows) - len(kept)
    return kept, skipped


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
    print(f"next: ossify {out}")
