import functools
import hashlib
import hmac
import http.client
import json
import os
import sys
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict, defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import formats
from core import NO_SYSTEM, answer, build, canon, clicked, failing, fix_files, norm, save, shrink, stamp, swap
from data import hide
from pages import DASHBOARD

OPENAI, ANTHROPIC, GOOGLE = "https://api.openai.com/v1", "https://api.anthropic.com/v1", "https://generativelanguage.googleapis.com"
HOP = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade", "expect", "accept-encoding", "proxy-authorization", "proxy-connection", "x-ossify-key"}
TRIAL = 20
CHATS = "(chats and other calls)"
BIGGEST, LOG_LIMIT, KEPT = 100_000_000, 500_000_000, 1_000_000
EXAMPLES = 3
WAIT, PATIENCE, MEMORY, SHOWN = 600, 60, 100_000_000, 200
SPARE = object()
HOME = {"127.0.0.1", "localhost", "[::1]", "host.docker.internal"}


class Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


OPENER = urllib.request.build_opener(Stay)


class Wire:
    def __init__(self):
        self.idle, self.lock, self.trust = defaultdict(list), threading.Lock(), None

    def fresh(self, scheme, place):
        if scheme == "http":
            return http.client.HTTPConnection(place, timeout=WAIT)
        self.trust = self.trust or ssl.create_default_context()
        return http.client.HTTPSConnection(place, timeout=WAIT, context=self.trust)

    def take(self, spot):
        with self.lock:
            while self.idle[spot]:
                line, since = self.idle[spot].pop()
                if time.time() - since < 20:
                    return line
                line.close()

    def give(self, spot, line):
        with self.lock:
            if len(self.idle[spot]) < 64:
                return self.idle[spot].append((line, time.time()))
        line.close()

    def ask(self, spot, line, wait, *request):
        line.request(*request)
        plug = line.sock
        plug.settimeout(wait)
        got = line.getresponse()
        plug.settimeout(WAIT)
        return Reply(self, spot, line, got)

    def call(self, method, url, body, headers, wait):
        spot = (url.scheme, url.netloc)
        path = (url.path or "/") + (f"?{url.query}" if url.query else "")
        line = self.take(spot)
        if line:
            try:
                return self.ask(spot, line, wait, method, path, body, headers)
            except (ConnectionError, http.client.BadStatusLine, http.client.CannotSendRequest, ssl.SSLEOFError):
                line.close()
            except BaseException:
                line.close()
                raise
        line = self.fresh(*spot)
        line.timeout = wait
        try:
            try:
                line.connect()
            except ConnectionError:
                time.sleep(0.2)
                line.connect()
            return self.ask(spot, line, wait, method, path, body, headers)
        except BaseException:
            line.close()
            raise


class Reply:
    def __init__(self, wire, spot, line, got):
        self.wire, self.spot, self.line, self.got = wire, spot, line, got
        self.status, self.headers, self.read, self.read1 = got.status, got.headers, got.read, got.read1

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if self.got.isclosed() and not self.got.will_close:
            self.wire.give(self.spot, self.line)
        else:
            self.got.close()
            self.line.close()


WIRE = Wire()


def reach(method, address, body, headers, wait=WAIT):
    url = urllib.parse.urlsplit(address)
    if urllib.request.getproxies().get(url.scheme) and not urllib.request.proxy_bypass(url.hostname or ""):
        try:
            return OPENER.open(urllib.request.Request(address, body, headers, method=method), timeout=wait)
        except urllib.error.HTTPError as e:
            return e
    return WIRE.call(method, url, body, headers, wait)


def say(text):
    print(text, file=sys.stderr, flush=True)


def busy(status):
    return status in (408, 429) or status >= 500


def notify(address, event, text, task):
    place = urllib.parse.urlsplit(address).hostname or ""
    body = {"text": text} if place.endswith("slack.com") else {"content": text} if place.endswith(("discord.com", "discordapp.com")) else {"event": event, "text": text, "task": task, "at": round(time.time())}
    try:
        with reach("POST", address, json.dumps(body).encode(), {"Content-Type": "application/json", "User-Agent": "ossify"}, 15) as r:
            r.read()
            if r.status >= 300:
                say(f"the alert was refused with code {r.status}")
    except (OSError, http.client.HTTPException) as e:
        say(f"could not send the alert: {e}")


@functools.lru_cache(maxsize=64)
def names_for(system):
    key = stamp(system) or NO_SYSTEM
    return key, hide(key)


def name_of(system, text):
    return hashlib.sha256(json.dumps([system, text]).encode()).hexdigest()[:16]


class State:
    def __init__(self, bundle, upstream, log, check_every=20, shrink=False, learn=None, shadow=False, cost=0.002, cache=False, cap=False, price=None, stats=None, key=None, alert=None, hiding=True, fixes=None):
        self.key, self.alert, self.hiding = key, alert, hiding
        self.fix_path = Path(fixes) if fixes else None
        self.fixes, self.misses = clicked(self.fix_path), OrderedDict()
        self.shrink, self.shadow, self.cost, self.cache, self.cap, self.price = shrink, shadow, cost, cache, cap, price
        self.learn, self.fresh, self.building, self.learned = learn, 0, False, None
        self.upstream, self.log, self.check_every = upstream.rstrip("/") if upstream else None, log, check_every
        self.lock, self.files = threading.Lock(), threading.Lock()
        self.held, self.unchecked = 0, 0
        self.memo, self.uncapped, self.openings = OrderedDict(), set(), OrderedDict()
        self.recent = defaultdict(lambda: deque(maxlen=100))
        self.trials, self.links = defaultdict(list), {}
        self.local = defaultdict(int)
        self.disabled = set()
        self.counts = {"code": 0, "model": 0, "cache": 0, "llm": 0}
        self.errors, self.full = 0, set()
        self.seen, self.days = {}, {}
        self.events = deque(maxlen=40)
        self.started, self.saved_at = time.time(), 0
        self.stats = Path(stats) if stats else None
        self.use(bundle)
        self.recall()
        self.reopen()

    def use(self, bundle):
        self.bundle = bundle
        self.tasks = {task["system"]: task for task in bundle["tasks"]}
        shape = [[t["system"], t["rules"], t["model"]["labels"], t["threshold"], t["model"].get("cut")] for t in bundle["tasks"]]
        self.mark = hashlib.sha256(json.dumps(shape).encode()).hexdigest()

    def recall(self):
        if not self.stats or not self.stats.is_file():
            return
        try:
            old = json.loads(self.stats.read_text(encoding="utf-8"))
            self.counts.update(old["counts"])
            self.seen, self.days = old["seen"], old["days"]
            if old["mark"] == self.mark:
                self.disabled, self.links = set(old["disabled"]), old["links"]
        except (OSError, ValueError, KeyError, TypeError):
            say(f"could not read the old counters in {self.stats}, starting from zero")

    def keep(self, now=False):
        if not self.stats or (not now and time.time() - self.saved_at < 5):
            return
        self.saved_at = time.time()
        with self.lock:
            text = json.dumps({"mark": self.mark, "counts": self.counts, "seen": self.seen, "days": self.days, "disabled": sorted(self.disabled), "links": self.links})
        try:
            with self.files:
                self.stats.parent.mkdir(parents=True, exist_ok=True)
                swap(self.stats, text)
        except OSError as e:
            say(f"could not save the counters: {e}")

    def about(self, key):
        return self.seen.setdefault(key, {"code": 0, "model": 0, "cache": 0, "llm": 0, "calls": 0, "in": 0, "out": 0, "checked": 0, "agreed": 0, "would": 0, "would_agreed": 0})

    def per_call(self, key):
        seen = self.seen.get(key)
        if self.price and seen and seen["calls"]:
            return (seen["in"] * self.price[0] + seen["out"] * self.price[1]) / 1e6 / seen["calls"]
        return self.cost

    def find(self, key):
        if key in self.tasks:
            return self.tasks[key], "on"
        if None in self.tasks:
            return self.tasks[None], self.links.get(key, "trial")
        return None, "none"

    def tell(self, event, text, key=""):
        say(text)
        if self.alert:
            threading.Thread(target=notify, args=(self.alert, event, f"Ossify: {text}", " ".join(key.split())[:80]), daemon=True).start()

    def clean(self, text):
        return hide(text) if self.hiding else text

    def key_of(self, system):
        key, short = names_for(system)
        return short if self.hiding and key not in self.tasks else key

    def decide(self, task, text):
        short = self.clean(text)
        for seen in dict.fromkeys((norm(text), norm(short))):
            fix = self.fixes.get((task["system"], seen))
            if fix and fix["output"] is not None:
                return fix["output"], "code", True
            if not fix and seen in task.get("fixed", {}):
                return task["fixed"][seen], "code", True
        return *answer({**task, "fixed": {}}, short), False

    def reopen(self):
        path = f"{self.log}.misses" if self.log else None
        if not path or not os.path.isfile(path):
            return
        try:
            with open(path, "rb") as f:
                f.seek(max(0, os.path.getsize(path) - 2_000_000))
                lines = f.read().split(b"\n")
        except OSError:
            return
        for line in lines:
            try:
                row = json.loads(line)
                self.wrong(row.get("system"), row["input"], row["ossify"], row["big_ai"])
            except (ValueError, KeyError, TypeError, AttributeError):
                continue

    def wrong(self, system, text, local, big):
        seen = norm(text)
        if (self.fixes.get((system, seen)) or {}).get("output") is not None:
            return
        number = name_of(system, seen)
        self.misses.pop(number, None)
        self.misses[number] = {"system": system, "input": text, "ossify": local, "big_ai": big}
        while len(self.misses) > SHOWN:
            self.misses.popitem(last=False)

    def review(self):
        with self.lock:
            place = {system: i for i, system in enumerate(self.tasks)}
            waiting = [{"id": n, "task": place[m["system"]], "input": m["input"][:2000], "ossify": m["ossify"], "big_ai": m["big_ai"]} for n, m in reversed(self.misses.items()) if m["system"] in place]
            done = [{"id": name_of(*spot), "input": f["input"][:2000], "output": f["output"]} for spot, f in reversed(self.fixes.items()) if f["output"] is not None]
            return {"saving": bool(self.log and self.fix_path), "tasks": [{"name": " ".join((t["system"] or NO_SYSTEM).split())[:80], "labels": t["model"]["labels"]} for t in self.tasks.values()], "misses": waiting, "fixes": done[:SHOWN]}

    def fix(self, number, output):
        if not self.fix_path:
            raise ValueError("fixes cannot be saved here")
        with self.lock:
            before = dict(self.fixes)
            if output is None:
                spot = next((s for s in self.fixes if name_of(*s) == number), None)
                if not spot:
                    raise ValueError("that fix is not there any more")
                self.fixes[spot] = {**self.fixes.pop(spot), "output": None}
            else:
                miss = self.misses.get(number)
                task = self.tasks.get(miss["system"]) if miss else None
                if not task:
                    raise ValueError("that message is not in the list any more, reload the page")
                output = next((y for y in (*task["model"]["labels"], miss["big_ai"].strip()) if canon(y) == canon(output)), None)
                if output is None:
                    raise ValueError("pick one of the answers in the list")
                spot = (miss["system"], norm(miss["input"]))
                self.fixes.pop(spot, None)
                self.fixes[spot] = {"input": miss["input"], "output": output}
            try:
                self.fix_path.parent.mkdir(parents=True, exist_ok=True)
                swap(self.fix_path, "".join(json.dumps({"system": s, **f}) + "\n" for (s, _), f in self.fixes.items()), True)
            except OSError as e:
                self.fixes = before
                raise ValueError(f"could not save the fix: {e.strerror}")
            if output is not None:
                self.misses.pop(number, None)

    def repeats(self, key):
        if key in self.tasks:
            return True
        key = hashlib.sha256(key.encode("utf-8", "surrogatepass")).digest()
        with self.lock:
            self.openings[key] = self.openings.pop(key, 0) + 1
            while len(self.openings) > 5000:
                self.openings.popitem(last=False)
            return self.openings[key] > EXAMPLES

    def trial(self, key, same):
        with self.lock:
            tries = self.trials[key]
            tries.append(same)
            if tries.count(False) > 2:
                self.links[key] = "off"
                self.seen.get(key, {}).update(would=0, would_agreed=0)
            elif len(tries) >= TRIAL:
                self.links[key] = "on"
            while len(self.links) > 5000:
                self.links.pop(next(iter(self.links)))
            verdict = self.links.get(key)
            if verdict or len(self.trials) > 2000:
                self.trials.pop(key, None)
        if verdict == "on":
            say("a new prompt matched your trained answers, so Ossify now answers it")

    def compare(self, key, same):
        with self.lock:
            seen, recent = self.about(key), self.recent[key]
            seen["checked"] += 1
            seen["agreed"] += same
            recent.append(same)
            if key in self.disabled:
                latest = list(recent)[-50:]
                if len(latest) == 50 and sum(latest) / 50 >= self.bundle["target"]:
                    self.disabled.discard(key)
                    recent.clear()
                    self.tell("switched_on", "a task matches the big AI again, so it is back on", key)
            elif failing(recent, self.bundle["target"]):
                self.disabled.add(key)
                recent.clear()
                self.tell("switched_off", "a task stopped matching the big AI, so the big AI answers it again", key)

    def count(self, key, tier, label=None, ms=0, used=None):
        with self.lock:
            self.counts[tier] += 1
            day = self.days.setdefault(time.strftime("%Y-%m-%d"), {"local": 0, "llm": 0, "saved": 0})
            day["llm" if tier == "llm" else "local"] += 1
            if tier != "llm":
                day["saved"] = round(day["saved"] + self.per_call(key), 6)
            while len(self.days) > 400:
                del self.days[min(self.days)]
            seen = self.seen.get(key) or (self.about(key) if len(self.seen) < 500 else self.about("(other calls)"))
            seen[tier] += 1
            if used:
                seen["calls"] += 1
                seen["in"] += used[0]
                seen["out"] += used[1]
            self.events.append({"at": time.time(), "task": " ".join(key.split())[:60], "tier": tier, "label": label, "ms": round(ms)})

    def write(self, path, row):
        if not path or path in self.full:
            return
        try:
            if os.path.exists(path) and os.path.getsize(path) > LOG_LIMIT:
                self.full.add(path)
                return self.tell("log_full", f"{path} reached 500 MB, so no more calls are saved to it. Train on it, then move it away and restart")
            with self.files, os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except OSError as e:
            say(f"could not write to {path}: {e}")

    def miss(self, system, text, local, big):
        if self.log:
            row = {"system": system, "input": self.clean(text), "ossify": local, "big_ai": self.clean(big)}
            with self.lock:
                self.wrong(*row.values())
            self.write(f"{self.log}.misses", row)

    def record(self, system, text, output):
        self.write(self.log, {"system": system, "input": self.clean(text), "output": self.clean(output)})
        if not (self.learn and self.learn["every"]):
            return
        with self.lock:
            self.fresh += 1
            start = self.fresh >= self.learn["every"] and not self.building
            self.building = self.building or start
        if start:
            threading.Thread(target=self.relearn, daemon=True).start()

    def relearn(self):
        try:
            own = Path(self.learn["out"]) / "examples.jsonl"
            sources = [p for p in (own, self.learn.get("data"), self.log) if p and Path(p).is_file()]
            say("learning from new calls, this runs in the background")
            fixes = self.learn.get("fixes")
            bundle, results, _ = build(sources, self.bundle.get("target", 0.95), self.learn["kind"], fix_files(fixes if fixes and Path(fixes).is_file() else None, self.learn["out"]), before=self.bundle)
            fresh = {task["system"]: task for task in bundle["tasks"]}
            for system, old in self.tasks.items():
                if system not in fresh or fresh[system]["share"] < old.get("share", 0) / 2:
                    fresh[system] = old
            bundle["tasks"] = list(fresh.values())
            save(bundle, self.learn["out"])
            with self.lock:
                self.use(bundle)
                self.disabled.clear()
                self.recent.clear()
            self.learned = time.time()
            shares = ", ".join(f"{t.get('share', 0):.0%}" for t in fresh.values())
            say(f"learned: {len(fresh)} task(s) ready, share handled {shares}")
        except (SystemExit, Exception) as e:
            say(f"not learned yet: {e}")
        finally:
            with self.lock:
                self.fresh = 0
                self.building = False

    def recalled(self, key):
        with self.lock:
            found = self.memo.get(key)
            if found and time.time() - found[2] < 86400:
                return found
            self.drop(key)

    def drop(self, key):
        self.held -= len(self.memo.pop(key, (b"",))[0])

    def remember(self, key, data, headers):
        if len(data) > 200000:
            return
        with self.lock:
            self.drop(key)
            self.memo[key] = (data, headers, time.time())
            self.held += len(data)
            while len(self.memo) > 5000 or self.held > MEMORY:
                self.drop(next(iter(self.memo)))

    def report(self):
        with self.lock:
            tasks, spent_local = [], 0
            for key, seen in self.seen.items():
                _, status = self.find(key)
                local = seen["code"] + seen["model"] + seen["cache"]
                rate = self.per_call(key)
                would = seen["would"] * (1 - 1 / self.check_every) * rate
                spent_local += local * rate
                if key in self.disabled:
                    status = "switched off"
                tasks.append({"task": " ".join(key.split())[:80], "status": status, "local": local, "big_ai": seen["llm"], "checked": seen["checked"], "agreed": seen["agreed"],
                              "would_answer": seen["would"], "would_agree": seen["would_agreed"], "cost_per_call": rate, "saved": local * rate, "would_save": would})
            priced = [s for s in self.seen.values() if s["calls"]] if self.price else []
            calls = sum(s["calls"] for s in priced)
            rate = sum(s["in"] * self.price[0] + s["out"] * self.price[1] for s in priced) / 1e6 / calls if calls else self.cost
            result = {"tasks": len(self.tasks), "switched_off": len(self.disabled), **self.counts, "errors": self.errors, "checks_missed": self.unchecked, "misses": len(self.misses),
                      "cost_per_call": round(rate, 8), "cost_source": "measured" if calls else "estimate", "saved_dollars": round(spent_local, 4),
                      "mode": "shadow" if self.shadow else "on" if self.tasks else "collecting", "learning": self.building, "learned_at": self.learned,
                      "by_task": sorted(tasks, key=lambda t: -(t["local"] + t["big_ai"]))[:50], "days": dict(sorted(self.days.items())[-30:]), "events": list(self.events)[::-1]}
            if self.shadow:
                n, k = sum(t["would_answer"] for t in tasks), sum(t["would_agree"] for t in tasks)
                result["shadow"] = {"would_answer": n, "agreed": k, "would_save_dollars": round(sum(t["would_save"] for t in tasks), 4)}
            return result


def shorten(raw):
    try:
        body = json.loads(raw)
        for m in body.get("messages") or []:
            if m["role"] in ("system", "developer") and isinstance(m["content"], str):
                m["content"] = shrink(m["content"])
        for key in ("system", "instructions"):
            if isinstance(body.get(key), str):
                body[key] = shrink(body[key])
        return json.dumps(body).encode()
    except (ValueError, KeyError, TypeError, AttributeError):
        return raw


def is_json(text):
    try:
        json.loads(text)
        return text.strip()[:1] in "{["
    except ValueError:
        return False


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        protocol_version, server_version, sys_version = "HTTP/1.1", "Ossify", ""
        disable_nagle_algorithm = True
        timeout = 900

        def log_message(self, *args):
            pass

        def send(self, status, data, headers=None, tier="llm"):
            self.send_response(status)
            for name, value in (headers or [("Content-Type", "application/json")]):
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Ossify-Tier", tier)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def payload(self):
            if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
                parts = []
                while True:
                    size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                    if size < 0 or sum(map(len, parts)) + size > BIGGEST:
                        raise ValueError
                    if not size:
                        while self.rfile.readline().strip():
                            pass
                        return b"".join(parts)
                    parts.append(self.rfile.read(size))
                    self.rfile.readline()
            size = int(self.headers.get("Content-Length") or 0)
            if not 0 <= size <= BIGGEST:
                raise ValueError
            return self.rfile.read(size)

        def target(self, path):
            if state.upstream:
                return state.upstream + path
            if self.headers.get("x-goog-api-key") or path.startswith("/v1beta/"):
                return GOOGLE + (path if path.startswith("/v1") else "/v1" + path)
            claude = self.headers.get("anthropic-version") or self.headers.get("x-api-key")
            return (ANTHROPIC if claude else OPENAI) + path

        def open(self, path, raw, wait=WAIT):
            return reach(self.command, self.target(path), raw or None, {k: v for k, v in self.headers.items() if k.lower() not in HOP}, wait)

        def back(self, headers):
            return [(k, v) for k, v in headers.items() if k.lower() not in HOP | {"date", "server"}]

        def failed(self, e):
            state.errors += 1
            self.send(502, json.dumps({"error": {"message": f"Ossify could not reach the AI provider: {e}", "type": "upstream_unreachable", "code": 502}}).encode())

        def forward(self, path, raw, wait=WAIT):
            with self.open(path, raw, wait) as r:
                return r.status, r.read(), self.back(r.headers)

        def relay(self, path, raw, keep=False, spare=False):
            try:
                r = self.open(path, raw, PATIENCE if spare else WAIT)
            except (OSError, http.client.HTTPException) as e:
                return SPARE if spare else self.failed(e)
            if spare and busy(r.status):
                with r:
                    return SPARE
            kept, size = [], 0
            with r:
                self.send_response(r.status)
                for name, value in self.back(r.headers):
                    self.send_header(name, value)
                self.send_header("X-Ossify-Tier", "llm")
                bare = self.command == "HEAD" or r.status in (204, 304)
                chunked = not bare and self.request_version != "HTTP/1.0"
                if chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                elif not bare:
                    self.close_connection = True
                    self.send_header("Connection", "close")
                self.end_headers()
                while not bare:
                    try:
                        piece = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                    except (OSError, http.client.HTTPException):
                        self.close_connection = True
                        return
                    if chunked:
                        self.wfile.write(f"{len(piece):x}\r\n".encode() + piece + b"\r\n")
                    else:
                        self.wfile.write(piece)
                    if not piece:
                        break
                    size += len(piece)
                    if keep and size <= KEPT:
                        kept.append(piece)
                r.read()
            return (b"".join(kept) if size <= KEPT else b"") if r.status == 200 else None

        def handle_one_request(self):
            try:
                super().handle_one_request()
            except (BrokenPipeError, ConnectionError, TimeoutError):
                self.close_connection = True

        def let_in(self):
            if not state.key or hmac.compare_digest(self.headers.get("X-Ossify-Key", "").encode(), state.key.encode()):
                return True
            self.close_connection = True
            self.send(403, b'{"error":{"message":"Ossify needs its key in the X-Ossify-Key header","type":"ossify_key","code":403}}', None, "ossify")
            return False

        def trusted(self):
            if state.key:
                return self.let_in()
            if self.server.server_address[0] == "127.0.0.1" and self.headers.get("Host", "").rsplit(":", 1)[0] in HOME:
                return True
            self.close_connection = True
            self.send(403, b'{"error":{"message":"start Ossify with --key to see and fix messages from other machines"}}', None, "ossify")
            return False

        def repair(self):
            if not self.trusted():
                return
            try:
                if self.headers.get("X-Ossify-Fix") != "1":
                    raise ValueError("send the header X-Ossify-Fix: 1")
                body = json.loads(self.payload())
                if not isinstance(body, dict) or not isinstance(body.get("id"), str) or not isinstance(body.get("output"), (str, type(None))) or "output" not in body:
                    raise ValueError("send an id and an output")
                state.fix(body["id"], body["output"])
            except ValueError as e:
                self.close_connection = True
                return self.send(400, json.dumps({"error": {"message": str(e)}}).encode(), None, "ossify")
            self.send(200, b'{"ok":true}', None, "ossify")

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path == "/health":
                return self.send(200, b'{"ok":true}', None, "ossify")
            if path == "/dashboard":
                return self.send(200, DASHBOARD, [("Content-Type", "text/html; charset=utf-8"), ("Cache-Control", "no-store")], "ossify")
            if path == "/dashboard/misses":
                return self.trusted() and self.send(200, json.dumps(state.review()).encode(), [("Content-Type", "application/json"), ("Cache-Control", "no-store")], "ossify")
            if path == "/favicon.ico":
                return self.send(200, b"", None, "ossify")
            if path == "":
                if not state.key and self.server.server_address[0] == "127.0.0.1" and self.headers.get("Host", "").rsplit(":", 1)[0] not in HOME:
                    return self.send(403, b'{"error":{"message":"open this with 127.0.0.1 or localhost"}}', None, "ossify")
                return self.let_in() and self.send(200, json.dumps(state.report()).encode(), None, "ossify")
            self.other()

        def other(self):
            if self.path.startswith("/dashboard/"):
                self.close_connection = True
                return self.send(404, b'{"error":{"message":"not found"}}', None, "ossify")
            if not self.let_in():
                return
            try:
                raw = self.payload()
            except ValueError:
                self.close_connection = True
                return self.send(400, b'{"error":{"message":"bad or oversized request body"}}')
            self.relay(self.path[3:] if self.path.startswith("/v1/") else self.path, raw)

        do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = other

        def do_POST(self):
            began = time.time()
            if self.path.split("?")[0] == "/dashboard/fix":
                return self.repair()
            if not self.let_in():
                return
            try:
                raw = self.payload()
            except ValueError:
                self.close_connection = True
                return self.send(400, b'{"error":{"message":"bad or oversized request body"}}')
            path = self.path[3:] if self.path.startswith("/v1/") else self.path
            form = formats.of(path.split("?")[0].rstrip("/"))
            try:
                body = json.loads(raw) if form else None
            except ValueError:
                body = None
            if not isinstance(body, dict):
                return self.relay(path, raw)
            streamed = form.streams(path, body)
            task = formats.understand(form, body)
            if task and form is formats.Gemini and streamed and "alt=sse" not in path:
                task = None
            key = state.key_of(task[0]) if task else CHATS
            if task and task[2] and not state.repeats(key):
                task, key = None, CHATS
            tool = task[3] if task else None
            found, status = state.find(key) if task else (None, "none")
            label, tier, sure = None, "llm", False
            if found and status != "off":
                try:
                    label, tier, sure = state.decide(found, task[1])
                except Exception as e:
                    say(f"the small model failed, using the big AI: {e}")
                    label = None
                if label is not None and (tool or form.json_mode(body)) and not is_json(label):
                    label = None
            watching = state.shadow or status == "trial" or key in state.disabled and not sure
            spare = label is not None and not watching

            def settled():
                data = form.stream(label, tier, body, tool) if streamed else json.dumps(form.reply(label, tier, body, tool)).encode()
                state.count(key, tier, label, (time.time() - began) * 1000)
                self.send(200, data, [("Content-Type", "text/event-stream; charset=utf-8"), ("Cache-Control", "no-cache")] if streamed else None, tier)
                state.keep()

            if spare:
                with state.lock:
                    state.local[key] += not sure
                    checking = not sure and state.local[key] % state.check_every == 0
                if not checking:
                    return settled()
            memo = None
            if state.cache and not state.shadow and label is None and not streamed:
                who = [self.headers.get(name) or "" for name in ("Authorization", "x-api-key", "api-key", "x-goog-api-key")]
                memo = hashlib.sha256(json.dumps([path, who, body], sort_keys=True).encode()).hexdigest()
                held = state.recalled(memo)
                if held:
                    state.count(key, "cache", None, (time.time() - began) * 1000)
                    self.send(200, held[0], held[1], "cache")
                    return state.keep()
            out = shorten(raw) if state.shrink else raw
            if streamed:
                whole = self.relay(path, out, True, spare)
                if whole is SPARE:
                    state.unchecked += 1
                    return settled()
                if whole is None:
                    state.errors += 1
                else:
                    self.settle(form, key, task, label, sure, status, found, began, *formats.outcome(form, whole, True))
                return state.keep()
            capped = self.capped(form, body, out, found if status == "on" else None)
            try:
                code, data, headers = self.forward(path, capped, PATIENCE if spare else WAIT)
                if capped is not out and (code == 400 or (code == 200 and not formats.outcome(form, data)[2])):
                    state.uncapped = state.uncapped if len(state.uncapped) < 1000 else set()
                    state.uncapped.add(str(body.get("model")))
                    code, data, headers = self.forward(path, out, PATIENCE if spare else WAIT)
            except (OSError, http.client.HTTPException) as e:
                if not spare:
                    return self.failed(e)
                code = 503
            if spare and busy(code):
                state.unchecked += 1
                return settled()
            if code == 200:
                output, used, done = formats.outcome(form, data)
                if memo and done:
                    state.remember(memo, data, headers)
                self.settle(form, key, task, label, sure, status, found, began, output, used, done)
            else:
                state.errors += 1
            self.send(code, data, headers)
            state.keep()

        def settle(self, form, key, task, label, sure, status, found, began, output, used, done):
            state.count(key, "llm", None, (time.time() - began) * 1000, used)
            if not (task and output and done):
                return
            shared = found and found["system"] is None
            state.record(None if shared and status == "on" else key, task[1], output)
            if label is None:
                return
            same = canon(output) == canon(label)
            if state.shadow and key not in state.disabled:
                with state.lock:
                    seen = state.about(key)
                    seen["would"] += 1
                    seen["would_agreed"] += same
            if status == "trial":
                state.trial(key, same)
            elif not sure:
                state.compare(key, same)
            if not same and not sure and state.links.get(key) != "off":
                state.miss(None if shared else key, task[1], label, output)

        def capped(self, form, body, raw, found):
            if not state.cap or not found or not form.caps or any(c in body for c in form.caps) or str(body.get("model")) in state.uncapped:
                return raw
            longest = max(len(label) for label in found["model"]["labels"])
            try:
                return json.dumps({**json.loads(raw), form.caps[0]: max(16, longest + 4)}).encode()
            except ValueError:
                return raw

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256
    allow_reuse_address = os.name != "nt"

    def handle_error(self, request, address):
        kind, error, _ = sys.exc_info()
        if not issubclass(kind, (ConnectionError, TimeoutError)):
            say(f"a request failed: {kind.__name__}: {error}")


def serve(state, port=8787, host="127.0.0.1"):
    return Server((host, port), make_handler(state))
