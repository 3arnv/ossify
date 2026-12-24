import functools
import math
import random
import struct

from pages import raw

PULL, CLOSE, SWAPS = 2.5, 0.6, 0.45


@functools.lru_cache(maxsize=1)
def table():
    try:
        import numpy as np
    except Exception:
        return None
    data = raw("meaning.bin")
    count, width, size = struct.unpack_from("<III", data)
    names = data[12:12 + size].decode().split("\n")
    scale = np.frombuffer(data, "<f4", count, 12 + size)
    packed = np.frombuffer(data, np.uint8, count * width // 2, 12 + size + 4 * count).reshape(count, width // 2)
    rows = np.empty((count, width), np.float32)
    rows[:, ::2], rows[:, 1::2] = packed >> 4, packed & 15
    rows = (rows - 8) * scale[:, None]
    return {name: i for i, name in enumerate(names)}, names, rows, rows / np.linalg.norm(rows, axis=1, keepdims=True)


def close(seen):
    import numpy as np
    place, _, _, unit = table()
    seen = sorted({place[w] for w in seen if w in place})
    near = np.zeros(len(unit), bool)
    for i in range(0, len(seen), 1000):
        near |= (unit @ unit[seen[i:i + 1000]].T).max(1) >= CLOSE
    return [int(i) for i in np.flatnonzero(near)]


@functools.lru_cache(maxsize=50000)
def alike(word):
    place, names, _, unit = table()
    if word not in place:
        return ()
    scores = unit @ unit[place[word]]
    return tuple(names[i] for i in (-scores).argsort()[1:9] if scores[i] > SWAPS)


def vary(texts, each, seed=0):
    order, swaps, made = random.Random(seed), table() is not None, []
    for text in texts:
        for _ in range(each):
            words, new = text.split(), []
            for word in words:
                luck = order.random()
                if luck < 0.12 and len(words) > 3:
                    continue
                others = alike(word) if luck < 0.4 and swaps else ()
                new.append(order.choice(others) if others else word)
            if order.random() < 0.3:
                other = order.choice(texts).split()
                size = order.randrange(1, len(other) + 1)
                new = new + other[:size] if order.random() < 0.5 else other[-size:] + new
            made.append(" ".join(new) or text)
    return made


def fit(data, count, wide, epochs, speed, drop):
    import numpy as np
    rows = table()[2]
    order, luck = random.Random(0), np.random.default_rng(0)
    weights, pull = np.zeros((count, wide), np.float32), np.zeros((rows.shape[1], wide), np.float32)
    data = [(np.array(found), PULL * rows[words].sum(0) if words else None, truth if isinstance(truth, int) else np.array(truth, np.float32), 1 / math.sqrt(len(found) * (1 - drop))) for found, words, truth in data]
    done, total = 0, len(data) * epochs
    for _ in range(epochs):
        order.shuffle(data)
        for found, sense, truth, scale in data:
            found = found[luck.random(len(found)) >= drop]
            scores = weights[found].sum(0)
            if sense is not None:
                scores = scores + sense @ pull
            scores *= scale
            odds = np.exp(scores - scores.max())
            odds /= -odds.sum()
            if isinstance(truth, int):
                odds[truth] += 1
            else:
                odds += truth
            odds *= speed * (1 + math.cos(math.pi * done / total)) / 2 * scale
            weights[found] += odds
            if sense is not None:
                pull += np.outer(sense, odds)
            done += 1
    return weights, PULL * rows @ pull
