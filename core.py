import ast
import json
import math
import os
import random
import re
import shutil
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import neural
from data import read

VERSION = "0.3.1"
NO_SYSTEM = "(no system prompt)"


def norm(text):
    text = unicodedata.normalize("NFKC", text).replace("\u2019", "'").lower()
    return " ".join(re.findall(r"[\w']+", text))


MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
CHANGING = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
    r"|\b\d{4}-\d{2}-\d{2}(?:[t ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:z|[+-]\d{2}:?\d{2})?)?"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[ap]m)?\b"
    rf"|\b{MONTH}\.? \d{{1,2}}(?:st|nd|rd|th)?(?:,? \d{{4}})?\b"
    rf"|\b\d{{1,2}} {MONTH}\.?(?:,? \d{{4}})?\b"
    r"|\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b"
    r"|\b\d{7,}\b", re.I)


def stamp(system):
    if system is None:
        return None
    return " ".join(CHANGING.sub("#", system).split())


def canon(label):
    label = label.strip()
    if label[:1] in "{[":
        try:
            return json.dumps(json.loads(label), sort_keys=True)
        except ValueError:
            pass
    plain = re.sub(r"[.!]+$", "", label.strip("*`\"' \n")).strip("*`\"' \n")
    return " ".join((plain or label).casefold().split())


START = r"(^|[.!?:]\s+|\n[ \t]*)"
FILLER = [
    (START + r"(?:please|kindly)\s+", r"\1"),
    (START + r"i (?:would like|want|need) you to\s+(?:please\s+)?", r"\1"),
    (START + r"(?:can|could|would) you\s+(?:please\s+)?(?=[^.!?\n]*[.\n])", r"\1"),
    (r"\bin order to\b", "to"),
    (r"\bdue to the fact that\b", "because"),
    (r"\bmake sure (?:that )?you\b", "you must"),
    (r"\bat this point in time\b", "now"),
    (START + r"(?:thank you|thanks)(?: (?:so|very) much)?(?: in advance)?[.!](?=\s|$)", r"\1"),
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


def tasks_of(files):
    tasks, forms = defaultdict(dict), defaultdict(Counter)
    for rows in files:
        votes = defaultdict(Counter)
        for r in rows:
            system, text = stamp(r.get("system")) or None, norm(r["input"])
            label = str(r["output"]).strip()
            if text and label:
                votes[system, text][canon(label)] += 1
                forms[system, canon(label)][label] += 1
        for (system, text), seen in votes.items():
            tasks[system][text] = seen.most_common(1)[0][0]
    return sorted(((system, [(text, forms[system, label].most_common(1)[0][0]) for text, label in seen.items()])
                   for system, seen in tasks.items()), key=lambda t: -len(t[1]))


def load(paths, **columns):
    paths = paths if isinstance(paths, (list, tuple)) else [paths]
    files = [read(path, **columns)[0] for path in paths]
    tasks = tasks_of(files)
    if not tasks:
        raise SystemExit("no examples found")
    return tasks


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
    checked = [(set(grams(x)), y) for x, y in check]
    where = defaultdict(list)
    for found, y in checked:
        for g in found:
            where[g].append(y)
    hits = defaultdict(Counter)
    for text, label in train:
        for g in set(grams(text)):
            hits[g][label] += 1
    rules = []
    for phrase, counts in sorted(hits.items()):
        label, n = counts.most_common(1)[0]
        if n < min_hits or n / sum(counts.values()) < target:
            continue
        seen = where.get(phrase, [])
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


def known(model, text):
    weights = model["vocab"] if "vocab" in model else model["weights"]
    words = norm(text).split()
    return bool(words) and sum(w in weights for w in words) / len(words) >= 0.8


def predict(model, text):
    if not known(model, text):
        return None, 0.0
    weights = model.get("weights")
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


def strip(affix, text):
    if not affix:
        return text
    start, end = affix
    words = text.split()
    if len(words) <= len(start) + len(end) or words[:len(start)] != start or (end and words[-len(end):] != end):
        return None
    return " ".join(words[len(start):len(words) - len(end)])


def affix_of(rows):
    words = [x.split() for x, _ in rows]
    start = os.path.commonprefix(words)
    end = os.path.commonprefix([w[len(start):][::-1] for w in words])[::-1]
    return [start, end] if len(start) + len(end) >= 4 and all(len(w) > len(start) + len(end) for w in words) else None


def answer(task, text):
    text = norm(text)
    if text in task.get("fixed", {}):
        return task["fixed"][text], "code"
    text = strip(task.get("affix"), text)
    if not text:
        return None, "llm"
    model = task["model"]
    label = apply_rules(task["rules"], text)
    if label is not None:
        if model.get("cut") is None or "_net" not in model:
            safe = known(model, text)
        else:
            safe = neural.familiar(model["_net"], model["cut"], text)
        return (label, "code") if safe else (None, "llm")
    if task["threshold"] is not None:
        label, conf = predict(model, text)
        if label is not None and conf >= task["threshold"]:
            return label, "model"
    return None, "llm"


def unfit(rows):
    if len(rows) < 100:
        return "needs at least 100 different examples"
    labels = {y for _, y in rows}
    if len(labels) < 2:
        return "every answer is the same, so there is nothing to sort"
    if len(labels) > max(30, len(rows) // 20):
        return "too many different answers, this only works for sorting into categories"


def train_neural(train):
    labels = sorted({y for _, y in train})
    vocab = dict.fromkeys(word for x, _ in train for word in norm(x).split())
    return {"labels": labels, "vocab": vocab, "_net": neural.train(train, labels)}


def learn(system, rows, target, kind="simple", seed=0, fixed=None):
    affix = affix_of(rows)
    whole = rows
    if affix:
        rows = [(strip(affix, x), y) for x, y in rows]
    train, check, _ = split(rows, seed)
    test = split(whole, seed)[2]
    rules = learn_rules(train, check, target)
    model = train_neural(train) if kind == "neural" else train_model(train)
    if kind == "neural":
        model["cut"] = neural.floor(model["_net"], [x for x, _ in check])
    rest = [(x, y) for x, y in check if apply_rules(rules, x) is None]
    task = {"system": system, "rules": rules, "model": model, "threshold": pick_threshold(model, rest, target), "affix": affix}
    stats = {tier: [0, 0] for tier in ("code", "model", "llm")}
    wrong = Counter()
    for x, y in test:
        label, tier = answer(task, x)
        stats[tier][0] += 1
        stats[tier][1] += tier == "llm" or label == y
        if tier != "llm" and label != y:
            wrong[tuple(sorted((label, y)))] += 1
    task["fixed"] = fixed or {}
    task["share"] = (stats["code"][0] + stats["model"][0]) / len(test)
    return task, {"system": system, "examples": len(rows), "tested": len(test), "stats": stats, "confused": wrong.most_common(5),
                  "sizes": [len(system or "") + sum(len(x) for x, _ in whole) / len(whole), sum(len(y) for _, y in whole) / len(whole)]}


def apply_fixes(tasks, fixes):
    fixed = defaultdict(dict)
    for system, pairs in fixes:
        for text, label in pairs:
            homes = [system] if system in tasks else [s for s, seen in tasks.items() if system is None and canon(label) in {canon(y) for y in seen.values()}]
            if system is None and len(homes) > 1:
                homes = [s for s in homes if text in tasks[s]] or homes
            for home in homes or [system]:
                same = next((y for y in tasks.get(home, {}).values() if canon(y) == canon(label)), label)
                tasks.setdefault(home, {})[text] = same
                fixed[home][text] = same
    return fixed


def build_groups(paths, fixes=None, columns=None, before=None):
    files = [read(p, **(columns or {}) if i == 0 else {})[0] for i, p in enumerate(paths)]
    groups = {system: dict(pairs) for system, pairs in tasks_of(files)}
    if not groups:
        raise SystemExit("no examples found")
    fixed = apply_fixes(groups, load(fixes)) if fixes else defaultdict(dict)
    for task in (before or {}).get("tasks", []):
        if task["system"] in groups:
            fixed[task["system"]] = {**task.get("fixed", {}), **fixed[task["system"]]}
    return sorted(((system, list(pairs.items())) for system, pairs in groups.items()), key=lambda t: -len(t[1])), fixed, groups


def build(path, target=0.95, kind="simple", fixes=None, columns=None, before=None):
    ordered, fixed, groups = build_groups(path if isinstance(path, (list, tuple)) else [path], fixes, columns, before)
    tasks, results, skipped = [], [], []
    for system, rows in ordered:
        reason = unfit(rows)
        if reason:
            skipped.append((len(rows), reason))
            continue
        task, result = learn(system, rows, target, kind, fixed=fixed[system])
        tasks.append(task)
        results.append(result)
    if not tasks:
        raise SystemExit(f"nothing to build: {skipped[0][1]} (found {skipped[0][0]:,} examples)")
    rows = [{"system": s, "input": x, "output": y} for s, pairs in groups.items() for x, y in pairs.items()]
    return {"version": VERSION, "target": target, "tasks": tasks, "_rows": rows}, results, skipped


def swap(path, text):
    part = path.with_name(path.name + ".part")
    part.write_text(text, encoding="utf-8")
    os.replace(part, path)


def save(bundle, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tasks, mark = [], f"{time.time_ns():x}"
    for number, task in enumerate(bundle["tasks"], 1):
        model = {k: v for k, v in task["model"].items() if k != "_net"}
        if "_net" in task["model"]:
            model["folder"] = f"task{number}-{mark}"
            neural.store(task["model"]["_net"], out / model["folder"], out / "base")
        tasks.append({**task, "model": model, "rules": None})
    lines = []
    for task in bundle["tasks"]:
        lines.append(f"    {task['system']!r}: [\n")
        lines += [f"        ({p!r}, {y!r}),\n" for p, y in task["rules"]]
        lines.append("    ],\n")
    swap(out / "rules.py", "RULES = {\n" + "".join(lines) + "}\n")
    if "_rows" in bundle:
        swap(out / "examples.jsonl", "".join(json.dumps(r) + "\n" for r in bundle["_rows"]))
    swap(out / "model.json", json.dumps({**{k: v for k, v in bundle.items() if k != "_rows"}, "tasks": tasks}))
    keep = {task["model"].get("folder") for task in tasks}
    for old in out.glob("task*"):
        if old.is_dir() and re.fullmatch(r"task\d+(-[0-9a-f]+)?", old.name) and old.name not in keep:
            shutil.rmtree(old, ignore_errors=True)


def restore(out):
    out = Path(out)
    try:
        bundle = json.loads((out / "model.json").read_text(encoding="utf-8"))
        tree = ast.parse((out / "rules.py").read_text(encoding="utf-8"))
        rules = next(ast.literal_eval(line.value) for line in tree.body if isinstance(line, ast.Assign) and line.targets[0].id == "RULES")
    except (OSError, ValueError, SyntaxError, StopIteration, AttributeError) as e:
        raise SystemExit(f"could not read the model in {out}: {e}. Run the scan again to rebuild it")
    for task in bundle["tasks"]:
        task["rules"] = rules.get(task["system"], [])
        if "version" not in bundle:
            task["system"] = stamp(task["system"]) or None
        if "folder" in task["model"]:
            task["model"]["_net"] = neural.fetch(out / task["model"]["folder"], out / "base")
    return bundle
