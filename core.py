import csv
import io
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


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
    return [{"input": r[given], "output": r[wanted]} for r in rows if r[given].strip() and r[wanted].strip()]


def load(path):
    rows = read(path)
    if not rows:
        raise SystemExit("no examples found")
    system = Counter(r.get("system", "") for r in rows).most_common(1)[0][0]
    seen = {}
    for r in rows:
        if r.get("system", "") == system:
            seen[norm(r["input"])] = r["output"].strip()
    return system, list(seen.items())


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


def train_model(train):
    labels = Counter(y for _, y in train)
    words = {y: Counter() for y in labels}
    for x, y in train:
        words[y].update(grams(x))
    vocab = set().union(*words.values())
    return {"labels": labels, "words": words, "size": len(vocab), "vocab": sorted(vocab)}


def predict(model, text):
    vocab = model.get("_set")
    if vocab is None:
        vocab = model["_set"] = set(model["vocab"])
    words = norm(text).split()
    known = [g for g in grams(text) if g in vocab]
    if not words or sum(w in vocab for w in words) / len(words) < 0.8:
        return None, 0.0
    total = sum(model["labels"].values())
    scores = {}
    for label, n in model["labels"].items():
        counts = model["words"][label]
        denom = sum(counts.values()) + model["size"]
        scores[label] = math.log(n / total) + sum(math.log((counts.get(g, 0) + 1) / denom) for g in known)
    top = max(scores, key=scores.get)
    mass = sum(math.exp(s - scores[top]) for s in scores.values())
    return top, 1 / mass


def pick_threshold(model, check, target, min_hits=10):
    scored = sorted(((predict(model, x), y) for x, y in check), key=lambda p: -p[0][1])
    best, right = None, 0
    for i, ((label, conf), truth) in enumerate(scored, 1):
        right += label == truth
        tied = i < len(scored) and scored[i][0][1] == conf
        if not tied and i >= min_hits and right / i >= target:
            best = conf
    return best


def answer(bundle, text):
    label = apply_rules(bundle["rules"], text)
    if label is not None:
        return label, "code"
    if bundle["threshold"] is not None:
        label, conf = predict(bundle["model"], text)
        if label is not None and conf >= bundle["threshold"]:
            return label, "model"
    return None, "llm"


def build(path, target=0.95):
    system, rows = load(path)
    if len(rows) < 100:
        raise SystemExit(f"need at least 100 different examples, found {len(rows)}")
    if len({y for _, y in rows}) > max(30, len(rows) // 20):
        raise SystemExit("too many different answers: this only works for sorting into categories")
    train, check, test = split(rows)
    rules = learn_rules(train, check, target)
    model = train_model(train)
    rest = [(x, y) for x, y in check if apply_rules(rules, x) is None]
    bundle = {"system": system, "target": target, "rules": rules, "model": model,
              "threshold": pick_threshold(model, rest, target)}
    stats = {tier: [0, 0] for tier in ("code", "model", "llm")}
    for x, y in test:
        label, tier = answer(bundle, x)
        stats[tier][0] += 1
        stats[tier][1] += tier == "llm" or label == y
    return bundle, stats, len(test)


def save(bundle, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = {k: v for k, v in bundle["model"].items() if k != "_set"}
    (out / "model.json").write_text(json.dumps({**bundle, "model": model, "rules": None}))
    lines = "".join(f"    ({p!r}, {y!r}),\n" for p, y in bundle["rules"])
    (out / "rules.py").write_text(f"RULES = [\n{lines}]\n")


def restore(out):
    out = Path(out)
    bundle = json.loads((out / "model.json").read_text())
    scope = {}
    exec((out / "rules.py").read_text(), scope)
    bundle["rules"] = scope["RULES"]
    return bundle
