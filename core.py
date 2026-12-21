import csv
import io
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import neural


def norm(text):
    return " ".join(re.findall(r"[\w']+", text.lower()))


FILLER = [
    (r"\b(?:please|kindly)\s+", ""),
    (r"\bi (?:would like|want|need) you to\s+", ""),
    (r"\b(?:can|could|would) you\s+", ""),
    (r"\bin order to\b", "to"),
    (r"\bdue to the fact that\b", "because"),
    (r"\bmake sure (?:that )?you\b", "you must"),
    (r"\bat this point in time\b", "now"),
    (r"\bthank you(?: (?:so|very) much)?[.!]?", ""),
]


def trim(part):
    for pattern, new in FILLER:
        part = re.sub(pattern, new, part, flags=re.I)
    return re.sub(r"(?<=\S)[ \t]{2,}", " ", part)


def shrink(text):
    parts = re.split(r'(```.*?```|`[^`\n]*`|"[^"\n]*")', text, flags=re.S)
    text = "".join(part if i % 2 else trim(part) for i, part in enumerate(parts))
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", text)).strip()


def grams(text):
    words = norm(text).split()
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


def pick(row, names):
    return next((n for n in names if n in row), None)


def text_of(path):
    data = path.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def read(path):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"cannot find the file {path}")
    text = text_of(path)
    if path.suffix.lower() != ".csv":
        rows = []
        for number, line in enumerate(text.split("\n"), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                row["input"], row["output"]
            except (ValueError, KeyError, TypeError):
                raise SystemExit(f"line {number} needs to be JSON with input and output")
            rows.append(row)
        return rows
    rows = [{(k or "").strip().lower(): v or "" for k, v in r.items()} for r in csv.DictReader(io.StringIO(text, newline=""))]
    if not rows:
        return rows
    given = pick(rows[0], ("input", "text", "message"))
    wanted = pick(rows[0], ("output", "label", "tag", "category"))
    if not given or not wanted:
        raise SystemExit("the CSV needs two columns named input and output")
    system = pick(rows[0], ("system", "system_prompt", "system prompt", "instructions"))
    return [{"system": r[system] if system else "", "input": r[given], "output": r[wanted]} for r in rows if r[given].strip() and r[wanted].strip()]


def load(paths):
    paths = paths if isinstance(paths, (list, tuple)) else [paths]
    rows = [row for path in paths for row in read(path)]
    if not rows:
        raise SystemExit("no examples found")
    tasks = defaultdict(dict)
    for r in rows:
        tasks[r.get("system") or ""][norm(r["input"])] = str(r["output"]).strip()
    return sorted(((system, list(seen.items())) for system, seen in tasks.items()), key=lambda t: -len(t[1]))


def split(rows, seed=0):
    rows = rows[:]
    random.Random(seed).shuffle(rows)
    a, b = int(len(rows) * 0.6), int(len(rows) * 0.8)
    return rows[:a], rows[a:b], rows[b:]


def apply_rules(rules, text):
    found = set(grams(text))
    labels = {label for phrase, label in rules if phrase in found}
    return labels.pop() if len(labels) == 1 else None


def learn_rules(train, check, target, min_hits=5):
    hits = defaultdict(Counter)
    for text, label in train:
        for g in set(grams(text)):
            hits[g][label] += 1
    rules = []
    for phrase, counts in sorted(hits.items()):
        label, n = counts.most_common(1)[0]
        if n < min_hits or n / sum(counts.values()) < target:
            continue
        seen = [y for x, y in check if phrase in set(grams(x))]
        if seen and seen.count(label) / len(seen) >= target:
            rules.append((phrase, label))
    return rules


def features(text):
    marked = (f"<{word}>" for word in norm(text).split())
    return list(dict.fromkeys(grams(text) + [f"#{m[i:i + 4]}" for m in marked for i in range(len(m) - 3)]))


def softmax(rows, scale):
    scores = [sum(column) * scale for column in zip(*rows)]
    top = max(scores)
    odds = [math.exp(s - top) for s in scores]
    total = sum(odds)
    return [o / total for o in odds]


def train_model(train, epochs=8, speed=15):
    labels = sorted({y for _, y in train})
    number = {y: i for i, y in enumerate(labels)}
    data = [(features(x), number[y]) for x, y in train]
    data = [(found, y) for found, y in data if found]
    weights = {g: [0.0] * len(labels) for found, _ in data for g in found}
    order = random.Random(0)
    for epoch in range(epochs):
        order.shuffle(data)
        for found, y in data:
            scale = 1 / math.sqrt(len(found))
            rows = [weights[g] for g in found]
            step = speed / (1 + epoch) * scale
            moves = [(i, step * ((i == y) - p)) for i, p in enumerate(softmax(rows, scale)) if i == y or p > 0.005]
            for row in rows:
                for i, move in moves:
                    row[i] += move
    return {"labels": labels, "weights": {g: [round(w, 3) for w in row] for g, row in weights.items()}}


def predict(model, text):
    weights = model["vocab"] if "vocab" in model else model["weights"]
    words = norm(text).split()
    if not words or sum(w in weights for w in words) / len(words) < 0.8:
        return None, 0.0
    if "vocab" in model:
        return neural.guess(model["_net"], model["labels"], text, model.get("cut"))
    found = features(text)
    odds = softmax([weights[g] for g in found if g in weights], 1 / math.sqrt(len(found)))
    best = max(odds)
    return model["labels"][odds.index(best)], best


def pick_threshold(model, check, target, min_hits=10):
    scored = sorted(((predict(model, x), y) for x, y in check), key=lambda p: -p[0][1])
    best, right = None, 0
    for i, ((label, conf), truth) in enumerate(scored, 1):
        right += label == truth
        tied = i < len(scored) and scored[i][0][1] == conf
        if not tied and i >= min_hits and right / i >= target:
            best = conf
    return best


def answer(task, text):
    label = apply_rules(task["rules"], text)
    if label is not None:
        model = task["model"]
        if model.get("cut") is None or "_net" not in model or neural.familiar(model["_net"], model["cut"], text):
            return label, "code"
        return None, "llm"
    if task["threshold"] is not None:
        label, conf = predict(task["model"], text)
        if label is not None and conf >= task["threshold"]:
            return label, "model"
    return None, "llm"


def unfit(rows):
    if len(rows) < 100:
        return "needs at least 100 different examples"
    if len({y for _, y in rows}) > max(30, len(rows) // 20):
        return "too many different answers, this only works for sorting into categories"


def train_neural(train):
    labels = sorted({y for _, y in train})
    vocab = dict.fromkeys(word for x, _ in train for word in norm(x).split())
    return {"labels": labels, "vocab": vocab, "_net": neural.train(train, labels)}


def learn(system, rows, target, kind="simple", seed=0):
    train, check, test = split(rows, seed)
    rules = learn_rules(train, check, target)
    model = train_neural(train) if kind == "neural" else train_model(train)
    if kind == "neural":
        model["cut"] = neural.floor(model["_net"], [x for x, _ in check])
    rest = [(x, y) for x, y in check if apply_rules(rules, x) is None]
    task = {"system": system, "rules": rules, "model": model, "threshold": pick_threshold(model, rest, target)}
    stats = {tier: [0, 0] for tier in ("code", "model", "llm")}
    wrong = Counter()
    for x, y in test:
        label, tier = answer(task, x)
        stats[tier][0] += 1
        stats[tier][1] += tier == "llm" or label == y
        if tier != "llm" and label != y:
            wrong[tuple(sorted((label, y)))] += 1
    return task, {"examples": len(rows), "tested": len(test), "stats": stats, "confused": wrong.most_common(5)}


def build(path, target=0.95, kind="simple"):
    tasks, results, skipped = [], [], []
    for system, rows in load(path):
        reason = unfit(rows)
        if reason:
            skipped.append((len(rows), reason))
            continue
        task, result = learn(system, rows, target, kind)
        tasks.append(task)
        results.append(result)
    if not tasks:
        raise SystemExit(f"nothing to build: {skipped[0][1]} (found {skipped[0][0]} examples)")
    return {"target": target, "tasks": tasks}, results, skipped


def save(bundle, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for number, task in enumerate(bundle["tasks"], 1):
        model = {k: v for k, v in task["model"].items() if k != "_net"}
        if "_net" in task["model"]:
            model["folder"] = f"task{number}"
            neural.store(task["model"]["_net"], out / model["folder"])
        tasks.append({**task, "model": model, "rules": None})
    (out / "model.json").write_text(json.dumps({**bundle, "tasks": tasks}))
    lines = []
    for task in bundle["tasks"]:
        lines.append(f"    {task['system']!r}: [\n")
        lines += [f"        ({p!r}, {y!r}),\n" for p, y in task["rules"]]
        lines.append("    ],\n")
    (out / "rules.py").write_text("RULES = {\n" + "".join(lines) + "}\n", encoding="utf-8")


def restore(out):
    out = Path(out)
    bundle = json.loads((out / "model.json").read_text())
    scope = {}
    exec((out / "rules.py").read_text(encoding="utf-8"), scope)
    for task in bundle["tasks"]:
        task["rules"] = scope["RULES"][task["system"]]
        if "folder" in task["model"]:
            task["model"]["_net"] = neural.fetch(out / task["model"]["folder"])
    return bundle
