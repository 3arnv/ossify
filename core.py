import ast
import functools
import hashlib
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
import meaning
from data import read

VERSION = "0.7.0"
NO_SYSTEM = "(no system prompt)"
CLICKED = "clicked-fixes.jsonl"
LEVELS, KNOWN, INSTANT, FORMAT, SMALL, PLENTY = 127, 0.8, 0.9, 2, 5000, 15000


ALONE = ((0x0E00, 0x0EFF), (0x1000, 0x109F), (0x1780, 0x17FF), (0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x3FFFF))


@functools.lru_cache(maxsize=20000)
def sort_of(char):
    if char in "_'":
        return "letter"
    kind = unicodedata.category(char)[0]
    if kind == "M":
        return "mark"
    if kind not in "LN":
        return "gap"
    return "alone" if any(a <= ord(char) <= b for a, b in ALONE) else "letter"


def norm(text):
    text = unicodedata.normalize("NFKC", text).replace("\u2019", "'").lower()
    if text.isascii():
        return " ".join(re.findall(r"[\w']+", text))
    parts, before = [], "gap"
    for char in text:
        kind = sort_of(char)
        if kind == "mark":
            parts.append(char)
            continue
        parts.append(" " if kind == "gap" else " " + char if "alone" in (kind, before) else char)
        before = kind
    return " ".join("".join(parts).split())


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
    a, b = (0.8, 0.9) if len(rows) >= 3000 else (0.7, 0.85)
    a, b = int(len(rows) * a), int(len(rows) * b)
    return rows[:a], rows[a:b], rows[b:]


def folds(rows, parts=5, most=20000):
    rows = rows[:]
    random.Random(0).shuffle(rows)
    for k in range(parts if len(rows) <= most else 1):
        yield [r for i, r in enumerate(rows) if i % parts != k], rows[k::parts]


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


def steady_rules(rows, target):
    rows = rows[:]
    random.Random(1).shuffle(rows)
    half = len(rows) // 2
    one, two = dict(learn_rules(rows[:half], rows[half:], target, 3)), dict(learn_rules(rows[half:], rows[:half], target, 3))
    return [(phrase, label) for phrase, label in learn_rules(rows, rows, target) if one.get(phrase) == two.get(phrase) == label]


def features(text):
    marked = (f"<{word}>" for word in norm(text).split())
    return list(dict.fromkeys(grams(text) + [f"#{m[i:i + 4]}" for m in marked for i in range(len(m) - 3)]))


def softmax(rows, scale):
    scores = [sum(column) * scale for column in zip(*rows)]
    top = max(scores)
    odds = [math.exp(s - top) for s in scores]
    total = sum(odds)
    return [o / total for o in odds]


def finish(labels, rows):
    size = max((abs(w) for row in rows.values() for w in row), default=1) / LEVELS or 1
    rows = {name: [round(w / size) for w in row] for name, row in rows.items()}
    return {"labels": labels, "size": size, "weights": {name: row for name, row in rows.items() if name[0] != "#" and " " not in name or max(map(abs, row)) > 1}}


def train_words(data, labels, epochs, speed, drop, own):
    seen = Counter(g for found, _ in data for g in found)
    number = {g: i for i, g in enumerate(seen)}
    place, names, _, _ = meaning.table()
    weights, senses = meaning.fit([([number[g] for g in found], [place[g] for g in found if g in place], truth) for found, truth in data], len(seen), len(labels), epochs, speed, drop)
    rows = {g: weights[i] for g, i in number.items() if seen[g] > 1}
    near = {names[i]: senses[i] for i in meaning.close(own)}
    for name, sense in near.items():
        rows[name] = rows[name] + sense if name in rows else sense
    for name in [name for name in rows if name in place and name not in near]:
        del rows[name]
    return finish(labels, {name: row.tolist() for name, row in rows.items()})


def train_model(train, extra=(), labels=None, speed=5, drop=0.2):
    labels = labels or sorted({y for _, y in train})
    number = {y: i for i, y in enumerate(labels)}
    data = [(features(x), number[y]) for x, y in train] + [(features(x), odds) for x, odds in extra]
    data = [(found, truth) for found, truth in data if found]
    epochs = min(8, max(3, math.ceil(60000 / max(1, len(data))))) if extra else 8
    if meaning.table():
        return train_words(data, labels, epochs, speed, drop, {word for x, _ in train for word in norm(x).split()})
    weights = {g: [0.0] * len(labels) for found, _ in data for g in found}
    order, done, total = random.Random(0), 0, epochs * len(data)
    for _ in range(epochs):
        order.shuffle(data)
        for found, truth in data:
            scale = 1 / math.sqrt(len(found) * (1 - drop))
            rows = [weights[g] for g in found if order.random() >= drop]
            step = speed * (1 + math.cos(math.pi * done / total)) / 2 * scale
            done += 1
            if rows:
                goal = truth if isinstance(truth, int) else None
                moves = [(i, step * ((i == goal if goal is not None else truth[i]) - p)) for i, p in enumerate(softmax(rows, scale)) if i == goal or p > 0.005]
                for row in rows:
                    for i, move in moves:
                        row[i] += move
    seen = Counter(g for found, _ in data for g in found)
    return finish(labels, {g: row for g, row in weights.items() if seen[g] > 1})


def known(model, text):
    seen = model["vocab"] if "vocab" in model else model["weights"]
    words = [w for w in norm(text).split() if not re.search("[0-9]", w)]
    return bool(words) and sum(w in seen for w in words) / len(words) >= KNOWN


def scored(model, text):
    found, weights = features(text), model["weights"]
    rows = [weights[g] for g in found if g in weights]
    if not rows:
        return None
    scale = model["size"] / math.sqrt(len(found))
    return [sum(column) * scale for column in zip(*rows)]


def weigh(model, text):
    scores = scored(model, text)
    if not scores:
        return None, 0.0, 0.0
    top = max(scores)
    return model["labels"][scores.index(top)], 1 / sum(math.exp(s - top) for s in scores), top


def predict(model, text):
    if not known(model, text):
        return None, 0.0
    if "tiny" in model:
        hint = scored(model["tiny"], text)
        if hint and max(hint) < model.get("faint", 0):
            return None, 0.0
        return neural.guess(model["_net"], model["labels"], text, model["cut"], model["least"], hint)
    label, sure, top = weigh(model, text)
    return (None, 0.0) if top < model["low"] else (label, sure)


def lowest(scored, target, min_hits=10):
    scored = sorted(scored, key=lambda p: -p[0])
    best, right = None, 0
    for i, (sure, good) in enumerate(scored, 1):
        right += good
        tied = i < len(scored) and scored[i][0] == sure
        if not tied and i >= min_hits and right / i >= target:
            best = sure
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


def plain_match(tiny, ruled, text):
    if ruled is None or not known(tiny, text):
        return False
    label, sure, top = weigh(tiny, text)
    return label == ruled and sure >= INSTANT and top >= tiny["low"]


def answer(task, text):
    text = norm(text)
    if text in task.get("fixed", {}):
        return task["fixed"][text], "code"
    text = strip(task.get("affix"), text)
    if not text:
        return None, "llm"
    model, limit = task["model"], task["threshold"]
    ruled = apply_rules(task["rules"], text)
    if "tiny" in model and plain_match(model["tiny"], ruled, text):
        return ruled, "code"
    if ruled is None and limit is None:
        return None, "llm"
    label, sure = predict(model, text)
    if label is not None and label == ruled:
        return label, "model" if "tiny" in model else "code"
    if label is not None and limit is not None and sure >= limit:
        return label, "model"
    return None, "llm"


def unfit(rows):
    if len(rows) < 100:
        return "needs at least 100 different examples"
    labels = {y for _, y in rows}
    if len(labels) < 2:
        return "every answer is the same, so there is nothing to sort"
    if len(labels) > max(30, len(rows) // 8):
        return "too many different answers for this many examples. It sorts messages into categories, and needs about 8 examples of each"


def floor_of(tops, part=20):
    return sorted(tops)[len(tops) // part] if tops else 0.0


def tally(tried):
    stats, wrong = {tier: [0, 0] for tier in ("code", "model", "llm")}, Counter()
    for label, tier, truth in tried:
        stats[tier][0] += 1
        stats[tier][1] += tier == "llm" or label == truth
        if tier != "llm" and label != truth:
            wrong[tuple(sorted((label, truth)))] += 1
    return stats, wrong.most_common(5)


def attempt(model, rules, test):
    return [(apply_rules(rules, text), *(weigh(model, text) if known(model, text) else (None, 0.0, 0.0)), truth) for text, truth in test]


def settle(tried, target):
    low = floor_of([top for _, label, _, top, truth in tried if label == truth])
    tried = [(ruled, label if top >= low else None, sure, truth) for ruled, label, sure, top, truth in tried]
    limit = lowest([(sure, label == truth) for ruled, label, sure, truth in tried if label is not None and label != ruled], target)
    return low, limit, [(label, "code" if label == ruled else "model" if limit is not None and sure >= limit else "llm", truth) if label is not None else (None, "llm", truth) for ruled, label, sure, truth in tried]


def learn_simple(rows, target):
    tried = [one for train, test in folds(rows) for one in attempt(train_model(train), steady_rules(train, target), test)]
    low, limit, given = settle(tried, target)
    return {"rules": steady_rules(rows, target), "model": {**train_model(rows), "low": low}, "threshold": limit}, given


def turns(rows):
    if len(rows) < SMALL:
        return list(folds(rows, 3))
    train, check, test = split(rows)
    return [(train, check + test)]


def learn_taught(rows, target, net=None):
    labels, each, tried, extra = sorted({y for _, y in rows}), min(12, max(3, 20000 // len(rows))), [], []

    def lessons(net, taught, some):
        texts, place = meaning.vary([x for x, _ in some], each, len(some)), [labels.index(y) for y in sorted({y for _, y in taught})]
        for text, odds in zip(texts, neural.odds(net, texts)):
            full = [0.0] * len(labels)
            for i, chance in zip(place, odds):
                full[i] = chance
            yield text, full

    parts = turns(rows)
    rounds = len(parts) + (len(parts) > 1)
    if not net and rounds > 1:
        neural.say(f"learning in {rounds} rounds, so every example gets tested while it is new")
    for number, (train, held) in enumerate(parts):
        net = net or neural.train(train, sorted({y for _, y in train}), number, rounds)
        extra = list(lessons(net, train, train))
        tried += attempt(train_model(train, extra, labels), steady_rules(train, target), held)
        if len(parts) == 1:
            extra += lessons(net, train, held)
        net = None
    if len(parts) > 1:
        extra = list(lessons(neural.train(rows, labels, len(parts), rounds), rows, rows))
    low, limit, given = settle(tried, target)
    return {"rules": steady_rules(rows, target), "model": {**train_model(rows, extra, labels), "low": low}, "threshold": limit}, given


def mark_of(rows):
    return hashlib.sha256(json.dumps(split(rows)[0]).encode()).hexdigest()


def foresee(task, held):
    model = task["model"]
    jobs = [{"text": x, "hint": scored(model["tiny"], x)} for x, _ in held]
    neural.judge(model["_net"], jobs, model["labels"], model["cut"], model["least"])
    for (text, truth), job in zip(held, jobs):
        ruled = apply_rules(task["rules"], text)
        label, sure = job["said"] if known(model, text) and not (job["hint"] and max(job["hint"]) < model["faint"]) else (None, 0.0)
        tier = "code" if plain_match(model["tiny"], ruled, text) else "model" if label is not None and label == ruled else "llm"
        yield ruled if tier != "llm" else label, tier, sure, truth


def learn_neural(rows, target):
    def make(some, rules, turn, rounds):
        tiny = train_model(some)
        words = [word for x, _ in some for word in norm(x).split()] + [g for g in tiny["weights"] if g[0] != "#" and " " not in g]
        return {"rules": rules, "model": {"labels": tiny["labels"], "vocab": dict.fromkeys(words), "tiny": tiny, "_net": neural.train(some, tiny["labels"], turn, rounds)}, "threshold": None}

    parts, tried, floors = turns(rows), [], []
    rounds = len(parts) + (len(parts) > 1)
    if rounds > 1:
        neural.say(f"learning in {rounds} rounds, so every example gets tested while it is new")
    for number, (train, held) in enumerate(parts):
        task = make(train, steady_rules(train, target), number, rounds)
        model = task["model"]
        tops = [top for (label, _, top), y in ((weigh(model["tiny"], x), y) for x, y in held) if label == y]
        model["tiny"]["low"], model["faint"] = floor_of(tops), floor_of(tops, 100)
        model["cut"], model["least"] = neural.floors(model["_net"], [x for x, _ in held])
        floors.append((model["tiny"]["low"], model["faint"], model["cut"], model["least"]))
        tried += foresee(task, held)
    if len(parts) > 1:
        task = make(rows, steady_rules(rows, target), len(parts), rounds)
        model = task["model"]
        model["tiny"]["low"], model["faint"], model["cut"], model["least"] = (sum(column) / len(column) for column in zip(*floors))
    else:
        task["mark"] = mark_of(rows)
    limit = task["threshold"] = lowest([(sure, label == truth) for label, tier, sure, truth in tried if tier == "llm" and label is not None], target)
    return task, [(label, tier if tier != "llm" else "model", truth) if tier != "llm" or label is not None and limit is not None and sure >= limit else (None, "llm", truth) for label, tier, sure, truth in tried]


def learn(system, rows, target, kind="simple", fixed=None, teachers=()):
    affix = affix_of(rows)
    inner = [(strip(affix, x), y) for x, y in rows] if affix else rows
    if kind == "taught" and len(inner) <= PLENTY:
        mark = mark_of(inner)
        made, tried = learn_taught(inner, target, next((t["model"]["_net"] for t in teachers if t.get("mark") == mark), None))
    else:
        made, tried = (learn_neural if kind == "neural" else learn_simple)(inner, target)
    stats, confused = tally(tried)
    share = (stats["code"][0] + stats["model"][0]) / len(tried)
    return {"system": system, **made, "affix": affix, "fixed": fixed or {}, "share": share}, {
        "system": system, "examples": len(rows), "tested": len(tried), "stats": stats, "confused": confused,
        "sizes": [len(system or "") + sum(len(x) for x, _ in rows) / len(rows), sum(len(y) for _, y in rows) / len(rows)]}


def apply_fixes(tasks, fixes, known_only=False):
    fixed = defaultdict(dict)
    for system, pairs in fixes:
        for text, label in pairs:
            if known_only and canon(label) not in {canon(y) for y in tasks.get(system, {}).values()}:
                continue
            homes = [system] if system in tasks else [s for s, seen in tasks.items() if system is None and canon(label) in {canon(y) for y in seen.values()}]
            if system is None and len(homes) > 1:
                homes = [s for s in homes if text in tasks[s]] or homes
            for home in homes or [system]:
                same = next((y for y in tasks.get(home, {}).values() if canon(y) == canon(label)), label)
                tasks.setdefault(home, {})[text] = same
                fixed[home][text] = same
    return fixed


def clicked(path):
    found = {}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines() if path else []
    except (OSError, ValueError):
        lines = []
    for line in lines:
        try:
            row = json.loads(line)
            found[row["system"], norm(row["input"])] = {"input": row["input"], "output": row["output"]}
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return found


def fix_files(given, out):
    own = Path(out) / CLICKED
    return [*([given] if given else []), *([own] if any(fix["output"] for fix in clicked(own).values()) else [])] or None


def build_groups(paths, fixes=None, columns=None, before=None):
    files = [read(p, **(columns or {}) if i == 0 else {})[0] for i, p in enumerate(paths)]
    groups = {system: dict(pairs) for system, pairs in tasks_of(files)}
    if not groups:
        raise SystemExit("no examples found")
    fixed = defaultdict(dict)
    for path in fixes if isinstance(fixes, list) else [fixes] if fixes else []:
        for system, pairs in apply_fixes(groups, load(path), Path(path).name == CLICKED).items():
            fixed[system].update(pairs)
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
    return {"version": VERSION, "format": FORMAT, "target": target, "tasks": tasks, "_rows": rows}, results, skipped


def failing(checks, target):
    n, wrong = len(checks), len(checks) - sum(checks)
    if n < 5 or wrong < 3:
        return False
    miss = 1 - target
    luck = 1 - sum(math.comb(n, k) * miss ** k * target ** (n - k) for k in range(wrong))
    return luck < 0.001


def swap(path, text, private=False):
    part = path.with_name(path.name + ".part")
    part.unlink(missing_ok=True)
    with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600 if private else 0o666), "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(part, path)


def save(bundle, out):
    out = Path(out)
    if not out.is_dir():
        out.mkdir(parents=True, mode=0o700)
    tasks, mark = [], f"{time.time_ns():x}"
    for number, task in enumerate(bundle["tasks"], 1):
        model = {k: v for k, v in task["model"].items() if k != "_net"}
        if "_net" in task["model"]:
            model["folder"] = f"task{number}-{mark}"
            neural.store(task["model"]["_net"], out / model["folder"], out)
        tasks.append({**task, "model": model, "rules": None})
    lines = []
    for task in bundle["tasks"]:
        lines.append(f"    {task['system']!r}: [\n")
        lines += [f"        ({p!r}, {y!r}),\n" for p, y in task["rules"]]
        lines.append("    ],\n")
    swap(out / "rules.py", "RULES = {\n" + "".join(lines) + "}\n")
    if "_rows" in bundle:
        swap(out / "examples.jsonl", "".join(json.dumps(r) + "\n" for r in bundle["_rows"]), True)
    swap(out / "model.json", json.dumps({**{k: v for k, v in bundle.items() if k != "_rows"}, "tasks": tasks}))
    keep = {name for task, made in zip(tasks, bundle["tasks"]) if "_net" in made["model"] for name in (task["model"]["folder"], made["model"]["_net"]["shared"])}
    for old in out.iterdir():
        if old.is_dir() and re.fullmatch(r"task\d+(-[0-9a-f]+)?|base(-[0-9a-f]{8})?", old.name) and old.name not in keep:
            shutil.rmtree(old, ignore_errors=True)


def restore(out):
    out = Path(out)
    try:
        bundle = json.loads((out / "model.json").read_text(encoding="utf-8"))
        tree = ast.parse((out / "rules.py").read_text(encoding="utf-8"))
        rules = next(ast.literal_eval(line.value) for line in tree.body if isinstance(line, ast.Assign) and line.targets[0].id == "RULES")
    except (OSError, ValueError, SyntaxError, StopIteration, AttributeError) as e:
        raise SystemExit(f"could not read the model in {out}: {e}. Run the scan again to rebuild it")
    if bundle.get("format") != FORMAT:
        raise SystemExit(f"the model in {out} was made by a different version of Ossify. Run the scan again to rebuild it")
    for task in bundle["tasks"]:
        task["rules"] = rules.get(task["system"], [])
        if "folder" in task["model"]:
            task["model"]["_net"] = neural.fetch(out / task["model"]["folder"], out)
    return bundle
