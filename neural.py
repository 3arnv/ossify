import functools
import importlib.util
import math
import os
import random
import shutil
import sys
import threading
import time
from logging import getLogger
from pathlib import Path

MODEL = os.environ.get("OSSIFY_MODEL", "BAAI/bge-small-en-v1.5")
LOCK = threading.Lock()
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


def vectors(tokenizer, base, texts, length=128):
    import torch
    batch = tokenizer(texts, padding=True, truncation=True, max_length=length, return_tensors="pt")
    return torch.nn.functional.normalize(base(**batch).last_hidden_state[:, 0], dim=1)


@functools.lru_cache(maxsize=2)
def plain(source):
    return load(source)


def embed(tokenizer, base, texts, length=128):
    import torch
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    with torch.no_grad():
        found = torch.cat([vectors(tokenizer, base, [texts[k] for k in order[i:i + 64]], length) for i in range(0, len(texts), 64)])
    back = torch.empty(len(texts), dtype=torch.long)
    back[torch.tensor(order)] = torch.arange(len(texts))
    return found[back]


def closeness(net, texts):
    tokenizer, base = plain(net["plain"])
    return (embed(tokenizer, base, texts, net["length"]) @ net["seen"].T).max(dim=1).values


def floor(net, texts):
    return float(closeness(net, texts).quantile(0.01))


def batches(data, order, size=32):
    data = data[:]
    order.shuffle(data)
    data = [r for k in range(0, len(data), size * 50) for r in sorted(data[k:k + size * 50], key=lambda r: len(r[0]))]
    groups = [data[i:i + size] for i in range(0, len(data), size)]
    order.shuffle(groups)
    return groups


def left(seconds):
    return f"about {math.ceil(seconds / 60)} min left" if seconds > 60 else "under a minute left"


def train(rows, labels):
    import torch
    torch.manual_seed(0)
    order = random.Random(0)
    say(f"training the small model on {len(rows):,} examples (the very first run also downloads a 130 MB base model)")
    tokenizer, base = load(MODEL)
    number = {y: i for i, y in enumerate(labels)}
    sizes = sorted(len(ids) for ids in tokenizer([x for x, _ in rows], truncation=True, max_length=256)["input_ids"])
    length = min(256, max(128, sizes[int(len(sizes) * 0.95)]))
    inputs = embed(tokenizer, base, [x for x, _ in rows], length)
    truth = torch.tensor([number[y] for _, y in rows])
    head = torch.nn.Linear(inputs.shape[1], len(labels))
    start = torch.optim.Adam(head.parameters(), lr=0.1, weight_decay=1e-5)
    for _ in range(300):
        start.zero_grad()
        torch.nn.functional.cross_entropy(head(inputs), truth).backward()
        start.step()
    opt = torch.optim.AdamW([{"params": base.parameters(), "lr": 2e-5}, {"params": head.parameters(), "lr": 2e-3}])
    each = math.ceil(len(rows) / 32)
    rounds = min(10, max(2, math.ceil(300 / each)))
    done, began, told = 0, time.time(), 0
    for _ in range(rounds):
        base.train()
        for chunk in batches(rows, order):
            loss = torch.nn.functional.cross_entropy(head(vectors(tokenizer, base, [x for x, _ in chunk], length)), torch.tensor([number[y] for _, y in chunk]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0)
            opt.step()
            done += 1
            if done >= 10 and time.time() - told > 10:
                told = time.time()
                say(f"  {done / (rounds * each):.0%} trained, {left((told - began) / done * (rounds * each - done))}")
    say("  100% trained, now testing it")
    base.eval()
    return {"tokenizer": tokenizer, "base": base, "head": head.eval(), "seen": inputs, "length": length, "plain": MODEL}


def familiar(net, cut, text):
    with LOCK:
        return float(closeness(net, [text])[0]) >= cut


def guess(net, labels, text, cut=None):
    import torch
    with LOCK, torch.no_grad():
        if cut is not None and float(closeness(net, [text])[0]) < cut:
            return None, 0.0
        odds = net["head"](vectors(net["tokenizer"], net["base"], [text], net["length"])).softmax(1)[0]
    best = int(odds.argmax())
    return labels[best], float(odds[best])


def store(net, folder, shared):
    import torch
    net["tokenizer"].save_pretrained(folder)
    net["base"].save_pretrained(folder)
    torch.save(net["head"].state_dict(), Path(folder) / "head.pt")
    torch.save(net["seen"], Path(folder) / "seen.pt")
    (Path(folder) / "length").write_text(str(net["length"]))
    name = shared / "name"
    if Path(net["plain"]) != shared and not (name.is_file() and name.read_text(encoding="utf-8") == net["plain"]):
        shutil.rmtree(shared, ignore_errors=True)
        tokenizer, base = plain(net["plain"])
        tokenizer.save_pretrained(shared)
        base.save_pretrained(shared)
        name.write_text(net["plain"], encoding="utf-8")


def fetch(folder, shared):
    import torch
    tokenizer, base = load(folder)
    state = torch.load(folder / "head.pt", weights_only=True)
    head = torch.nn.Linear(state["weight"].shape[1], state["weight"].shape[0])
    head.load_state_dict(state)
    size = folder / "length"
    return {"tokenizer": tokenizer, "base": base, "head": head.eval(), "seen": torch.load(folder / "seen.pt", weights_only=True),
            "length": int(size.read_text()) if size.is_file() else 128, "plain": str(shared) if (shared / "name").is_file() else MODEL}
