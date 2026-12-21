import csv
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from core import text_of

INPUTS = ("input", "text", "message", "ticket", "query", "question", "body", "content", "prompt", "user", "utterance", "request")
OUTPUTS = ("output", "label", "category", "intent", "tag", "class", "answer", "response", "completion", "result", "assistant")
SYSTEMS = ("system", "system_prompt", "system prompt", "instructions")


def find(keys, wanted, chosen=None):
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
            if name in key.replace("_", " ").replace("-", " ").split():
                return lower[key]


def flat(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(part.get("text", "") for part in value if isinstance(part, dict))
    return None


def reply(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        if "body" in value:
            return reply(value["body"])
        try:
            return flat(value["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError):
            pass
        for key in ("content", "text", "output"):
            if isinstance(value.get(key), str):
                return value[key]
    return None


def from_chat(record):
    holder = record
    for key in ("request", "body"):
        if isinstance(holder.get(key), dict) and "messages" in holder[key]:
            holder = holder[key]
    messages = holder.get("messages")
    if not isinstance(messages, list):
        return None
    system = "\n".join(flat(m.get("content")) or "" for m in messages if m.get("role") == "system")
    users = [m for m in messages if m.get("role") == "user"]
    if len(users) != 1:
        return "skip", "more than one user message"
    text = flat(users[0].get("content"))
    output = None
    after = messages[messages.index(users[0]) + 1:]
    if after and after[-1].get("role") == "assistant":
        output = flat(after[-1].get("content"))
    for key in ("response", "output", "completion", "choices", "result"):
        if output is None and key in record:
            output = reply(record[key] if key != "choices" else {"choices": record[key]})
    return system, text, output


def records(path, args):
    text = text_of(path)
    if path.suffix.lower() in (".csv", ".tsv", ".txt"):
        dialect = "excel-tab" if path.suffix.lower() == ".tsv" or text.split("\n", 1)[0].count("\t") > text.split("\n", 1)[0].count(",") else "excel"
        reader = csv.DictReader(io.StringIO(text, newline=""), dialect=dialect)
        keys = reader.fieldnames or []
        given, wanted = find(keys, INPUTS, args.input_col), find(keys, OUTPUTS, args.output_col)
        system = find(keys, SYSTEMS)
        if not given or not wanted:
            raise SystemExit(f"could not tell which columns hold the message and the answer. Found: {', '.join(keys)}\n"
                             "tell it with --input-col NAME --output-col NAME")
        print(f"message column: {given}, answer column: {wanted}" + (f", instructions column: {system}" if system else ""), file=sys.stderr)
        for row in reader:
            yield (row.get(system) or "") if system else "", row.get(given), row.get(wanted)
        return
    lines = [text] if text.lstrip().startswith("[") else text.split("\n")
    items = []
    for line in lines:
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except ValueError:
            raise SystemExit("this file is not CSV or JSON lines; export your logs as one of those")
        items += value if isinstance(value, list) else [value]
    for record in items:
        if not isinstance(record, dict):
            yield "skip", "not an object", None
            continue
        chat = None if args.input_col else from_chat(record)
        if chat and chat[0] == "skip":
            yield "skip", chat[1], None
            continue
        if chat:
            yield chat
            continue
        keys = list(record)
        given, wanted = find(keys, INPUTS, args.input_col), find(keys, OUTPUTS, args.output_col)
        system = find(keys, SYSTEMS)
        yield (flat(record.get(system)) or "") if system else "", flat(record.get(given)) if given else None, reply(record.get(wanted)) if wanted else None


def prepare(args):
    path = Path(args.source)
    if not path.is_file():
        raise SystemExit(f"cannot find the file {path}")
    default = ""
    if args.system:
        default = Path(args.system).read_text(encoding="utf-8-sig").strip() if Path(args.system).is_file() else args.system
    kept, skipped = [], Counter()
    for system, text, output in records(path, args):
        if system == "skip":
            skipped[text] += 1
            continue
        if not text or not text.strip():
            skipped["no message"] += 1
            continue
        if not output or not output.strip():
            skipped["no answer"] += 1
            continue
        kept.append((system.strip() or default, text.strip(), output.strip()))
    if not kept:
        raise SystemExit("found no usable examples" + (f" ({', '.join(f'{n} {r}' for r, n in skipped.items())})" if skipped else ""))
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["system", "input", "output"])
        w.writerows(kept)
    print(f"wrote {len(kept):,} examples to {args.out}")
    for reason, n in skipped.most_common():
        print(f"  skipped {n:,}: {reason}")
    tasks = defaultdict(list)
    for system, _, output in kept:
        tasks[system].append(output)
    for number, (system, outputs) in enumerate(sorted(tasks.items(), key=lambda t: -len(t[1])), 1):
        labels = Counter(outputs)
        words = sum(len(o.split()) for o in outputs) / len(outputs)
        name = (system[:60] + "...") if len(system) > 60 else system or "(no instructions)"
        print(f"task {number}: {len(outputs):,} examples, {len(labels)} different answers  [{name}]")
        if len(outputs) < 100:
            print("  needs at least 100 examples to learn")
        elif len(labels) > max(30, len(outputs) // 20) or words > 6:
            print("  answers look like free text, not categories: ossify will leave this task on the big AI")
        else:
            print(f"  looks good. most common: {', '.join(f'{l} ({n})' for l, n in labels.most_common(3))}")
    if len(tasks) > 1 and "" in tasks:
        print("some examples have no instructions; add --system with the prompt your app sends", file=sys.stderr)
    print(f"next: python3 ossify.pyz {args.out}")
