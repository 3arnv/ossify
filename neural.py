import importlib.util
import math
import os
import random
import sys
import threading
from pathlib import Path

MODEL = os.environ.get("OSSIFY_MODEL", "BAAI/bge-small-en-v1.5")
LOCK = threading.Lock()


def available():
    return all(importlib.util.find_spec(name) for name in ("torch", "transformers"))


def load(source):
    from transformers import AutoModel, AutoTokenizer, logging
    logging.set_verbosity_error()
    logging.disable_progress_bar()
    return AutoTokenizer.from_pretrained(source), AutoModel.from_pretrained(source, use_safetensors=True).eval()


def vectors(tokenizer, base, texts):
    import torch
    batch = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
    return torch.nn.functional.normalize(base(**batch).last_hidden_state[:, 0], dim=1)


def batches(data, order, size=32):
    data = data[:]
    order.shuffle(data)
    data = [r for k in range(0, len(data), size * 50) for r in sorted(data[k:k + size * 50], key=lambda r: len(r[0]))]
    groups = [data[i:i + size] for i in range(0, len(data), size)]
    order.shuffle(groups)
    return groups


def train(rows, labels, say=lambda text: print(text, file=sys.stderr, flush=True)):
    import torch
    torch.manual_seed(0)
    order = random.Random(0)
    say(f"training the small model on {len(rows):,} examples, this takes a while")
    tokenizer, base = load(MODEL)
    number = {y: i for i, y in enumerate(labels)}
    with torch.no_grad():
        inputs = torch.cat([vectors(tokenizer, base, [x for x, _ in rows[i:i + 64]]) for i in range(0, len(rows), 64)])
    truth = torch.tensor([number[y] for _, y in rows])
    head = torch.nn.Linear(inputs.shape[1], len(labels))
    start = torch.optim.Adam(head.parameters(), lr=0.1, weight_decay=1e-5)
    for _ in range(300):
        start.zero_grad()
        torch.nn.functional.cross_entropy(head(inputs), truth).backward()
        start.step()
    opt = torch.optim.AdamW([{"params": base.parameters(), "lr": 2e-5}, {"params": head.parameters(), "lr": 2e-3}])
    rounds = min(10, max(2, math.ceil(300 / math.ceil(len(rows) / 32))))
    for turn in range(rounds):
        base.train()
        for chunk in batches(rows, order):
            loss = torch.nn.functional.cross_entropy(head(vectors(tokenizer, base, [x for x, _ in chunk])), torch.tensor([number[y] for _, y in chunk]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base.parameters(), 1.0)
            opt.step()
        say(f"  round {turn + 1} of {rounds} done")
    base.eval()
    return tokenizer, base, head.eval()


def guess(net, labels, text):
    import torch
    tokenizer, base, head = net
    with LOCK, torch.no_grad():
        odds = head(vectors(tokenizer, base, [text])).softmax(1)[0]
    best = int(odds.argmax())
    return labels[best], float(odds[best])


def store(net, folder):
    import torch
    tokenizer, base, head = net
    tokenizer.save_pretrained(folder)
    base.save_pretrained(folder)
    torch.save(head.state_dict(), Path(folder) / "head.pt")


def fetch(folder):
    import torch
    tokenizer, base = load(folder)
    state = torch.load(Path(folder) / "head.pt", weights_only=True)
    head = torch.nn.Linear(state["weight"].shape[1], state["weight"].shape[0])
    head.load_state_dict(state)
    return tokenizer, base, head.eval()
