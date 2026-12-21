import hashlib
import json
import sys
import threading
import urllib.error
import urllib.request
from collections import OrderedDict, defaultdict, deque
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from core import answer, build, norm, save, shrink


class State:
    def __init__(self, bundle, upstream, log, check_every=20, shrink=False, learn=None, shadow=False, cost=0.002, cache=False, cap=False, price=None):
        self.shrink = shrink
        self.learn, self.fresh, self.building = learn, 0, False
        self.shadow, self.cost, self.cache, self.cap = shadow, cost, cache, cap
        self.memo = OrderedDict()
        self.price, self.up_calls, self.tok_in, self.tok_out = price, 0, 0, 0
        self.shadow_seen = defaultdict(lambda: [0, 0])
        self.bundle, self.upstream, self.log, self.check_every = bundle, upstream.rstrip("/"), log, check_every
        self.lock = threading.Lock()
        self.tasks = {task["system"]: task for task in bundle["tasks"]}
        self.recent = defaultdict(lambda: deque(maxlen=50))
        self.local = defaultdict(int)
        self.disabled = set()
        self.counts = {"code": 0, "model": 0, "cache": 0, "llm": 0}

    def usage(self, data):
        try:
            used = json.loads(data)["usage"]
            tokens = (int(used.get("prompt_tokens", 0)), int(used.get("completion_tokens", 0)))
        except (ValueError, KeyError, TypeError, AttributeError):
            return
        with self.lock:
            self.up_calls += 1
            self.tok_in += tokens[0]
            self.tok_out += tokens[1]

    def per_call(self):
        if self.price and self.up_calls:
            return (self.tok_in * self.price[0] + self.tok_out * self.price[1]) / 1e6 / self.up_calls
        return self.cost

    def key(self, body, task):
        parts = [body.get("model"), body.get("temperature"), body.get("max_tokens"), task]
        return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()

    def remember(self, key, data, kind):
        with self.lock:
            self.memo[key] = (data, kind)
            while len(self.memo) > 5000:
                self.memo.popitem(last=False)

    def capped(self, raw, system):
        if not self.cap or system is None:
            return raw
        try:
            body = json.loads(raw)
            if "max_tokens" in body or "max_completion_tokens" in body:
                return raw
            longest = max(len(label) for label in self.tasks[system]["model"]["labels"])
            body["max_tokens"] = max(16, longest + 4)
            return json.dumps(body).encode()
        except (ValueError, KeyError, TypeError):
            return raw

    def shadow_note(self, tier, same):
        with self.lock:
            seen = self.shadow_seen[tier]
            seen[0] += 1
            seen[1] += same

    def miss(self, text, local, big):
        with self.lock, open(f"{self.log}.misses", "a") as f:
            f.write(json.dumps({"input": text, "ossify": local, "big_ai": big}) + "\n")

    def match(self, system):
        if system in self.tasks:
            return system
        if len(self.tasks) == 1 and "" in self.tasks:
            return ""

    def record(self, system, text, output):
        with self.lock, open(self.log, "a") as f:
            f.write(json.dumps({"system": system, "input": text, "output": output}) + "\n")
        if self.learn and self.learn["every"]:
            with self.lock:
                self.fresh += 1
                start = self.fresh >= self.learn["every"] and not self.building
                self.building = self.building or start
            if start:
                threading.Thread(target=self.relearn, daemon=True).start()

    def relearn(self):
        try:
            sources = [p for p in (self.learn.get("data"), self.log, self.learn.get("fixes")) if p and Path(p).is_file()]
            print("learning from new calls, this runs in the background", file=sys.stderr, flush=True)
            bundle, results, _ = build(sources, self.bundle.get("target", 0.95), self.learn["kind"])
            save(bundle, self.learn["out"])
            with self.lock:
                self.bundle = bundle
                self.tasks = {task["system"]: task for task in bundle["tasks"]}
                self.disabled.clear()
                self.recent.clear()
            handled = [(r["stats"]["code"][0] + r["stats"]["model"][0]) / r["tested"] for r in results]
            print(f"learned: {len(bundle['tasks'])} task(s) updated, share handled {', '.join(f'{h:.0%}' for h in handled)}", file=sys.stderr, flush=True)
        except (SystemExit, Exception) as e:
            print(f"not learned yet: {e}", file=sys.stderr, flush=True)
        finally:
            with self.lock:
                self.fresh = 0
                self.building = False

    def compare(self, system, same):
        with self.lock:
            recent = self.recent[system]
            recent.append(same)
            if len(recent) >= 20 and sum(recent) / len(recent) < self.bundle["target"]:
                self.disabled.add(system)


PAGE = b"""<!doctype html><meta charset=utf-8><title>Ossify</title><body style="font:16px system-ui;max-width:32rem;margin:3rem auto"><h1>Ossify</h1><pre id=o>loading</pre><script>async function t(){try{const r=await(await fetch('/')).json();o.textContent=JSON.stringify(r,null,2)}catch(e){o.textContent='cannot reach Ossify'}}t();setInterval(t,2000)</script>"""


def parse(body):
    try:
        messages = body["messages"]
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        others = [m for m in messages if m["role"] != "system"]
        if len(others) != 1 or others[0]["role"] != "user" or not isinstance(others[0]["content"], str):
            return None
        if body.get("stream") or body.get("tools") or body.get("response_format") or body.get("n", 1) != 1:
            return None
        return system, others[0]["content"]
    except (KeyError, TypeError):
        return None


def shorten(raw):
    try:
        body = json.loads(raw)
        for m in body["messages"]:
            if m["role"] == "system" and isinstance(m["content"], str):
                m["content"] = shrink(m["content"])
        return json.dumps(body).encode()
    except (ValueError, KeyError, TypeError):
        return raw


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, data, kind="application/json", tier="llm"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Ossify-Tier", tier)
            self.end_headers()
            self.wfile.write(data)

        def forward(self, raw):
            headers = {"Content-Type": "application/json"}
            if self.headers.get("Authorization"):
                headers["Authorization"] = self.headers["Authorization"]
            request = urllib.request.Request(state.upstream + "/chat/completions", raw, headers)
            try:
                with urllib.request.urlopen(request, timeout=120) as r:
                    return r.status, r.read(), r.headers.get("Content-Type", "application/json")
            except urllib.error.HTTPError as e:
                return e.code, e.read(), "application/json"
            except (urllib.error.URLError, TimeoutError):
                return 502, b'{"error":"upstream unreachable"}', "application/json"

        def do_GET(self):
            if self.path.rstrip("/") == "/dashboard":
                return self.send(200, PAGE, "text/html")
            free = state.counts["code"] + state.counts["model"] + state.counts["cache"]
            report = {"tasks": len(state.tasks), "switched_off": len(state.disabled), **state.counts,
                      "cost_per_call": round(state.per_call(), 5),
                      "cost_source": "measured" if state.price and state.up_calls else "estimate",
                      "saved_dollars": round(free * state.per_call(), 4)}
            if state.shadow:
                report["shadow"] = {t: {"would_answer": n, "agreed": k} for t, (n, k) in state.shadow_seen.items()}
            self.send(200, json.dumps(report).encode())

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if not self.path.endswith("/chat/completions"):
                return self.send(404, b'{"error":"not found"}')
            try:
                body = json.loads(raw)
                task = parse(body)
            except ValueError:
                body = task = None
            system = state.match(task[0]) if task else None
            label, tier, checking = None, "llm", False
            if system is not None and system not in state.disabled:
                label, tier = answer(state.tasks[system], norm(task[1]))
            shadow = None
            if label is not None and state.shadow:
                shadow, label = label, None
            if label is not None:
                with state.lock:
                    state.local[system] += 1
                    checking = state.local[system] % state.check_every == 0
            if label is not None and not checking:
                state.counts[tier] += 1
                body = {"object": "chat.completion", "model": f"ossify-{tier}",
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": label}}]}
                return self.send(200, json.dumps(body).encode(), tier=tier)
            key = state.key(body, task) if state.cache and not state.shadow and task else None
            if key is not None and key in state.memo:
                state.counts["cache"] += 1
                data, kind = state.memo[key]
                return self.send(200, data, kind, tier="cache")
            out = shorten(raw) if state.shrink else raw
            capped = state.capped(out, system)
            status, data, kind = self.forward(capped)
            if status == 400 and capped is not out:
                status, data, kind = self.forward(out)
            state.counts["llm"] += 1
            if status == 200:
                state.usage(data)
            if key is not None and status == 200:
                state.remember(key, data, kind)
            if task and status == 200:
                try:
                    output = json.loads(data)["choices"][0]["message"]["content"].strip()
                    state.record(task[0] if system is None else system, task[1], output)
                    if checking:
                        state.compare(system, output == label)
                        if output != label:
                            state.miss(task[1], label, output)
                    if shadow is not None:
                        state.shadow_note(tier, output == shadow)
                        if output != shadow:
                            state.miss(task[1], shadow, output)
                except (ValueError, KeyError, IndexError, AttributeError):
                    pass
            self.send(status, data, kind)

    return Handler


def serve(state, port=8787, host="127.0.0.1"):
    return ThreadingHTTPServer((host, port), make_handler(state))
