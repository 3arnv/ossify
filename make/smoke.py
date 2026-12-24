import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BIN = os.path.abspath(sys.argv[1]) if os.path.exists(sys.argv[1]) else sys.argv[1]


class AI(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        data = json.dumps({"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "from the big AI"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def go(*args, **more):
    print("$ ossify", *args, flush=True)
    done = subprocess.run([BIN, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace", timeout=2400, **more)
    print(done.stdout, flush=True)
    assert done.returncode == 0, f"ossify {args} failed"
    return done.stdout


def ask(port, system, text):
    body = json.dumps({"model": "m", "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]}).encode()
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=60) as r:
        return r.headers["X-Ossify-Tier"], json.load(r)["choices"][0]["message"]["content"]


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    os.chdir(folder)
    os.environ["OSSIFY_HOME"] = str(Path(folder) / "home")
    assert re.fullmatch(r"ossify \d+\.\d+\.\d+", go("--version").strip())
    assert "FREE USE LICENSE" in go("license")
    assert "torch" in go("license", "--third-party")
    go("setup")
    go("demo")
    rows = Path("demo.jsonl").read_text(encoding="utf-8").splitlines()
    Path("small.jsonl").write_text("\n".join(rows[:260]), encoding="utf-8")
    said = go("scan", "small.jsonl", "--model", "neural")
    assert int(re.search(r"kept off the big AI: (\d+)%", said)[1]) > 60
    assert any(p.name.startswith("task1-") for p in Path("out").iterdir()), "the small model was not saved"
    go("export", "--quick", "--file", "ossify.py")
    go("export", "--quick", "--file", "ossify.mjs")
    sys.path.insert(0, folder)
    import ossify
    system = json.loads(rows[0])["system"]
    assert ossify.answer("want my money back please help") == "refund"
    ai = ThreadingHTTPServer(("127.0.0.1", 0), AI)
    threading.Thread(target=ai.serve_forever, daemon=True).start()
    process = subprocess.Popen([BIN, "serve", "--port", "8931", "--upstream", f"http://127.0.0.1:{ai.server_port}/v1"])
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen("http://127.0.0.1:8931/health", timeout=2)
                break
            except OSError:
                time.sleep(0.5)
        tier, label = ask(8931, system, "want my money back please help")
        assert tier in ("code", "model") and label == "refund", (tier, label)
        assert ask(8931, system, "write a long poem about the stormy sea") == ("llm", "from the big AI")
        with urllib.request.urlopen("http://127.0.0.1:8931/dashboard") as r:
            assert b"Ossify" in r.read()
        began = time.time()
        for _ in range(20):
            ask(8931, system, "the app crashes on my phone")
        print(f"20 calls in {time.time() - began:.2f} s")
    finally:
        process.terminate()
        process.wait(30)
print("everything works")
