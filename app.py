import atexit
import csv
import hmac
import json
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import install
import neural
from core import tasks_of, unfit
from data import INPUTS, OUTPUTS, find, read, table, text_of
from demo_data import rows as demo_rows
from export import KINDS
from pages import APP, page

WORK = Path(os.environ.get("OSSIFY_WORK") or Path.home() / "Ossify")
TABLES = (".csv", ".tsv", ".txt", ".xlsx", ".xlsm")


class Job:
    def __init__(self):
        self.lines, self.percent, self.done, self.code, self.process = [], 0, True, 0, None

    def start(self, args):
        if not self.done:
            raise ValueError("something is already running, wait for it to finish")
        self.lines, self.percent, self.done, self.code = [], 0, False, None
        self.process = launch(args)
        threading.Thread(target=self.follow, daemon=True).start()

    def follow(self):
        for line in self.process.stdout:
            line = line.rstrip()
            self.lines = (self.lines + [line])[-200:]
            seen = re.match(r"\s*(\d+)% ", line)
            self.percent = int(seen[1]) if seen else self.percent
        self.code = self.process.wait()
        self.percent, self.done = 100, True


def launch(args):
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    return subprocess.Popen(install.command(*args), cwd=WORK, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")


def browse(address):
    kept = dict(os.environ)
    os.environ.clear()
    os.environ.update(install.outside())
    try:
        webbrowser.open(address)
    finally:
        os.environ.clear()
        os.environ.update(kept)


def free_port(port):
    while port < 8900:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)):
                return port
        port += 1
    raise ValueError("no free port found")


class Desk:
    def __init__(self):
        self.job, self.proxy, self.port, self.scanned = Job(), None, 0, False
        atexit.register(self.stop)

    def stop(self):
        for process in (self.proxy, self.job.process):
            if process and process.poll() is None:
                process.terminate()
        self.proxy = None

    def serving(self):
        return self.port if self.proxy and self.proxy.poll() is None else 0

    def summary(self):
        path = WORK / "out" / "summary.json"
        return json.loads(path.read_text(encoding="utf-8")) if self.scanned and self.job.done and not self.job.code and path.is_file() else None

    def look(self, name):
        path, columns, given, wanted = WORK / name, [], None, None
        text = None if path.suffix.lower() in (".xlsx", ".xlsm") else text_of(path)
        if path.suffix.lower() in TABLES and not (text or "").lstrip()[:1] in ("{", "["):
            columns = [c.strip() for c in next(table(path, text), []) if c.strip()]
            given = find(columns, INPUTS)
            wanted = find(columns, OUTPUTS, None, given)
        if columns and not (given and wanted):
            return {"name": name, "columns": columns, "input": given, "output": wanted, "info": "Pick the column with the message and the column with the answer."}
        rows, skipped = read(path)
        if not rows:
            raise ValueError("no usable examples in this file: " + (", ".join(f"{n} with {r}" for r, n in skipped.items()) or "it is empty"))
        tasks = tasks_of([rows])
        good = [pairs for _, pairs in tasks if not unfit(pairs)]
        info = f"{len(rows):,} examples found."
        if good:
            top = Counter(y for _, y in good[0]).most_common(4)
            info += " Answers look like: " + ", ".join(y[:40] for y, _ in top) + "."
        else:
            info += f" It {unfit(tasks[0][1]) if tasks else 'has no messages'}."
        return {"name": name, "columns": columns, "input": given, "output": wanted, "info": info}

    def serve(self):
        if self.serving():
            return self.port
        self.port = free_port(8787)
        self.proxy = launch(["serve", "--shadow", "--port", str(self.port)])
        lines = []
        threading.Thread(target=lambda p: [lines.append(x) for x in p.stdout], args=(self.proxy,), daemon=True).start()
        for _ in range(600):
            if self.proxy.poll() is not None:
                raise ValueError("could not start: " + " ".join(lines[-3:]).strip())
            with socket.socket() as s:
                if not s.connect_ex(("127.0.0.1", self.port)):
                    return self.port
            time.sleep(0.2)
        raise ValueError("it did not start in time")


def make_handler(desk, token, home):
    class Handler(BaseHTTPRequestHandler):
        server_version, sys_version = "Ossify", ""

        def log_message(self, *args):
            pass

        def send(self, status, data, kind="application/json", name=None):
            self.send_response(status)
            if name:
                self.send_header("Content-Disposition", f'attachment; filename="{name}"')
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(data)

        def allowed(self, given):
            return self.headers.get("Host") == home() and hmac.compare_digest((given or "").encode(), token.encode())

        def do_GET(self):
            url = urllib.parse.urlsplit(self.path)
            if url.path == "/" and self.headers.get("Host") == home():
                return self.send(200, APP, "text/html; charset=utf-8")
            if url.path == "/license":
                return self.send(200, page("LICENSE.txt") + b"\n\n" + page("THIRD_PARTY.txt"), "text/plain; charset=utf-8")
            report = WORK / "ossify_report.html"
            if url.path == "/report" and self.allowed(urllib.parse.parse_qs(url.query).get("t", [""])[0]) and report.is_file():
                return self.send(200, report.read_bytes(), "text/html; charset=utf-8")
            given = urllib.parse.parse_qs(url.query)
            made = WORK / f"ossify{given.get('kind', [''])[0]}"
            if url.path == "/file" and self.allowed(given.get("t", [""])[0]) and made.suffix in KINDS and made.is_file():
                return self.send(200, made.read_bytes(), "text/plain; charset=utf-8", made.name)
            self.send(200 if url.path == "/favicon.ico" else 404, b"" if url.path == "/favicon.ico" else b'{"error":"not found"}')

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            if not self.allowed(self.headers.get("X-Ossify-Token")):
                self.close_connection = True
                return self.send(403, b'{"error":"Open Ossify again from the window you started it in."}')
            url = urllib.parse.urlsplit(self.path)
            try:
                if url.path == "/upload":
                    if not install.agreed():
                        self.close_connection = True
                        raise ValueError("read and accept the license first")
                    name = re.sub(r"[^\w. -]", "_", Path(urllib.parse.parse_qs(url.query)["name"][0].replace("\\", "/")).name).lstrip(".") or "data.csv"
                    with open(WORK / name, "wb") as f:
                        while size > 0:
                            piece = self.rfile.read(min(size, 1 << 20))
                            if not piece:
                                break
                            f.write(piece)
                            size -= len(piece)
                    answer = desk.look(name)
                else:
                    answer = self.act(url.path, json.loads(self.rfile.read(size) or b"{}"))
                self.send(200, json.dumps(answer).encode())
            except (SystemExit, ValueError, OSError, KeyError, IndexError, csv.Error) as e:
                self.send(400, json.dumps({"error": str(e) or "that did not work"}).encode())

        def act(self, path, body):
            if path == "/state":
                return {"agreed": install.agreed(), "better": neural.available(), "done": desk.job.done, "summary": desk.summary(), "serving": desk.serving()}
            if path == "/agree":
                install.agree()
                return {}
            if not install.agreed():
                raise ValueError("read and accept the license first")
            if path == "/progress":
                return {"lines": desk.job.lines[-60:], "percent": desk.job.percent, "done": desk.job.done, "code": desk.job.code, "summary": desk.summary(), "serving": desk.serving()}
            if path == "/demo":
                with open(WORK / "made-up-tickets.csv", "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["input", "output"])
                    w.writerows((r["input"], r["output"]) for r in demo_rows()[:600])
                return desk.look("made-up-tickets.csv")
            if path == "/scan":
                name = Path(body["name"]).name
                args = ["scan", "./" + name]
                for flag, key in (("--input-col", "input"), ("--output-col", "output")):
                    if body.get(key):
                        args.append(f"{flag}={body[key]}")
                calls, bill = float(body.get("calls") or 0), float(body.get("bill") or 0)
                if calls >= 1 and bill > 0:
                    args += ["--calls", str(int(calls)), "--cost", f"{bill / int(calls):.12f}"]
                desk.job.start(args)
                desk.scanned = True
                return {}
            if path == "/export":
                if body.get("kind") not in KINDS:
                    raise ValueError("pick a kind of file")
                desk.job.start(["export", str(Path("out") / "examples.jsonl"), "--file", "ossify" + body["kind"]])
                return {}
            if path == "/serve":
                return {"port": desk.serve()}
            if path == "/stop":
                if desk.serving():
                    desk.proxy.terminate()
                    try:
                        desk.proxy.wait(15)
                    except subprocess.TimeoutExpired:
                        desk.proxy.kill()
                return {}
            raise ValueError("not found")

    return Handler


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    desk, token = Desk(), secrets.token_urlsafe(24)
    server = ThreadingHTTPServer(("127.0.0.1", int(os.environ.get("OSSIFY_APP_PORT") or 0)), make_handler(desk, token, lambda: f"127.0.0.1:{server.server_port}"))
    server.daemon_threads = True
    address = f"http://127.0.0.1:{server.server_port}/#{token}"
    print(f"Ossify is open in your browser. If it is not, go to:\n\n  {address}\n\nfiles are kept in {WORK}\nkeep this window open. Press Ctrl+C to stop.", flush=True)
    if not os.environ.get("OSSIFY_NO_BROWSER"):
        browse(address)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        server.serve_forever()
    finally:
        desk.stop()
