import collections
import functools
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import sys
import threading
import time
from logging import getLogger
from pathlib import Path

ENGLISH, OTHER = "BAAI/bge-small-en-v1.5", "intfloat/multilingual-e5-small"
COMMON = set("the is to my i a an for how can you what and of in it on me do that was not with this have are please want need when why did be at from your".split())
LOCK = threading.Lock()
BLEND = 0.35
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def available():
    if os.environ.get("OSSIFY_SIMPLE") or not all(importlib.util.find_spec(name) for name in ("torch", "transformers")):
        return False
    try:
        import torch
        import transformers
        return bool(torch.__version__ and transformers.__version__)
    except Exception as e:
        print(f"torch is installed but does not start: {e}", file=sys.stderr)
        return False


def say(text):
    print(text, file=sys.stderr, flush=True)


def load(source):
    from transformers import AutoModel, AutoTokenizer, logging
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    getLogger("huggingface_hub").setLevel("ERROR")
    source = str(source)
    try:
        return AutoTokenizer.from_pretrained(source), AutoModel.from_pretrained(source, use_safetensors=True).eval()
    except OSError as e:
        raise SystemExit(f"could not get the base model {source}. The first run needs to reach huggingface.co ({str(e).splitlines()[0]})")


def style_of(source):
    from transformers.utils import cached_file
    try:
        found = cached_file(str(source), "1_Pooling/config.json", _raise_exceptions_for_missing_entries=False)
        mean = bool(found) and not json.loads(Path(found).read_text(encoding="utf-8")).get("pooling_mode_cls_token", True)
    except (OSError, ValueError):
        mean = "e5" in str(source).lower()
    return {"mean": mean, "start": "query: " if "e5" in str(source).lower() else ""}


def pick(texts):
    if os.environ.get("OSSIFY_MODEL"):
        return os.environ["OSSIFY_MODEL"]
    english = sum(bool(COMMON & set(re.findall(r"[a-z]+", x.lower()))) for x in texts)
    return ENGLISH if english >= len(texts) / 2 else OTHER


def vectors(tokenizer, base, texts, style, length=128):
    import torch
    batch = tokenizer([style["start"] + x for x in texts], padding=True, truncation=True, max_length=length, return_tensors="pt")
    hidden = base(**batch).last_hidden_state
    if style["mean"]:
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        return torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=1)
    return torch.nn.functional.normalize(hidden[:, 0], dim=1)


@functools.lru_cache(maxsize=2)
def plain(source):
    return load(source)


def embed(tokenizer, base, texts, style, length=128):
    import torch
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    with torch.no_grad():
        found = torch.cat([vectors(tokenizer, base, [texts[k] for k in order[i:i + 64]], style, length) for i in range(0, len(texts), 64)])
    back = torch.empty(len(texts), dtype=torch.long)
    back[torch.tensor(order)] = torch.arange(len(texts))
    return found[back]


def closeness(net, texts):
    tokenizer, base = plain(net["plain"])
    return (embed(tokenizer, base, texts, net["style"], net["length"]) @ net["seen"].T).max(dim=1).values


def floors(net, texts):
    import torch
    with torch.inference_mode():
        found = embed(net["tokenizer"], net["base"], texts, net["style"], net["length"])
        return float(closeness(net, texts).quantile(0.02)), float(net["head"](found).max(1).values.quantile(0.02))


def batches(data, order, size=32):
    data = data[:]
    order.shuffle(data)
    data = [r for k in range(0, len(data), size * 50) for r in sorted(data[k:k + size * 50], key=lambda r: len(r[0]))]
    groups = [data[i:i + size] for i in range(0, len(data), size)]
    order.shuffle(groups)
    return groups


def left(seconds):
    return f"about {math.ceil(seconds / 60)} min left" if seconds > 60 else "under a minute left"


def train(rows, labels, turn=0, turns=1):
    import torch
    torch.manual_seed(0)
    order = random.Random(0)
    source = pick([x for x, _ in rows])
    if not turn:
        say(f"training the small model on {len(rows):,} examples (the very first run also downloads a {'490' if source == OTHER else '130'} MB base model)")
    tokenizer, base = load(source)
    style = style_of(source)
    number = {y: i for i, y in enumerate(labels)}
    sizes = sorted(len(ids) for ids in tokenizer([x for x, _ in rows], truncation=True, max_length=256)["input_ids"])
    length = min(256, max(128, sizes[int(len(sizes) * 0.95)]))
    inputs = embed(tokenizer, base, [x for x, _ in rows], style, length)
    truth = torch.tensor([number[y] for _, y in rows])
    head = torch.nn.Linear(inputs.shape[1], len(labels))
    start = torch.optim.Adam(head.parameters(), lr=0.1, weight_decay=1e-5)
    for _ in range(300):
        start.zero_grad()
        torch.nn.functional.cross_entropy(head(inputs), truth).backward()
        start.step()
    opt = torch.optim.AdamW([{"params": base.parameters(), "lr": 5e-5}, {"params": head.parameters(), "lr": 2e-3}])
    each = math.ceil(len(rows) / 32)
    rounds = min(10, max(3, math.ceil(300 / each)))
    total = rounds * each
    pace = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1, 10 * (step + 1) / total, max(0, 1 - step / total)))
    done, began, told = 0, time.time(), 0
    for _ in range(rounds):
        base.train()
        for chunk in batches(rows, order):
            loss = torch.nn.functional.cross_entropy(head(vectors(tokenizer, base, [x for x, _ in chunk], style, length)), torch.tensor([number[y] for _, y in chunk]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0)
            opt.step()
            pace.step()
            done += 1
            if done >= 10 and time.time() - told > 10:
                told = time.time()
                say(f"  {(turn + done / total) / turns:.0%} trained, {left((told - began) / done * (total * (turns - turn) - done))}")
    if turn + 1 == turns:
        say("  100% trained, now testing it")
    base.eval()
    return {"tokenizer": tokenizer, "base": base, "head": head.eval(), "seen": inputs, "length": length, "style": style, "plain": source, "shared": "base-" + hashlib.sha256(source.encode()).hexdigest()[:8]}


def odds(net, texts):
    import torch
    with torch.inference_mode():
        return net["head"](embed(net["tokenizer"], net["base"], texts, net["style"], net["length"])).softmax(1).tolist()


def judge(net, jobs, labels, cut, least):
    import torch
    texts = [job["text"] for job in jobs]
    with torch.inference_mode():
        near = closeness(net, texts)
        scores = net["head"](embed(net["tokenizer"], net["base"], texts, net["style"], net["length"]))
        hints = torch.tensor([job["hint"] or [0.0] * len(labels) for job in jobs])
        odds = ((1 - BLEND) * scores.log_softmax(1) + BLEND * hints.log_softmax(1)).softmax(1)
        sure, best = odds.max(1)
        for job, close, top, chance, k in zip(jobs, near.tolist(), scores.max(1).values.tolist(), sure.tolist(), best.tolist()):
            job["said"] = (labels[k], chance) if close >= cut and top >= least else (None, 0.0)


def guess(net, labels, text, cut, least, hint=None):
    job, waiting = {"text": text, "hint": hint}, net.setdefault("waiting", collections.deque())
    waiting.append(job)
    with LOCK:
        while "said" not in job:
            jobs = [waiting.popleft() for _ in range(min(16, len(waiting)))]
            try:
                judge(net, jobs, labels, cut, least)
            except Exception as e:
                for one in jobs:
                    one["said"] = e
    if isinstance(job["said"], Exception):
        raise job["said"]
    return job["said"]


def store(net, folder, out):
    import torch
    net["tokenizer"].save_pretrained(folder)
    net["base"].save_pretrained(folder)
    torch.save(net["head"].state_dict(), folder / "head.pt")
    torch.save(net["seen"], folder / "seen.pt")
    (folder / "settings.json").write_text(json.dumps({"length": net["length"], "style": net["style"], "shared": net["shared"]}))
    if not (out / net["shared"] / "done").is_file():
        tokenizer, base = plain(net["plain"])
        tokenizer.save_pretrained(out / net["shared"])
        base.save_pretrained(out / net["shared"])
        (out / net["shared"] / "done").touch()


def fetch(folder, out):
    import torch
    tokenizer, base = load(folder)
    state, settings = torch.load(folder / "head.pt", weights_only=True), json.loads((folder / "settings.json").read_text())
    head = torch.nn.Linear(state["weight"].shape[1], state["weight"].shape[0])
    head.load_state_dict(state)
    return {"tokenizer": tokenizer, "base": base, "head": head.eval(), "seen": torch.load(folder / "seen.pt", weights_only=True), **settings, "plain": str(out / settings["shared"])}
