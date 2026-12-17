import csv
import json
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import answer, build, load, restore, save, shrink
from demo_data import SYSTEM
from proxy import State, serve


class Fake(BaseHTTPRequestHandler):
    reply = "upstream"

    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        data = json.dumps({"choices": [{"message": {"content": self.reply}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def run(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    path = tmp_path_factory.mktemp("d") / "logs.jsonl"
    path.write_text(subprocess.check_output([sys.executable, ROOT / "demo_data.py"], text=True))
    return build(path)


def ask(url, text, system=SYSTEM):
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]}
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as r:
        return json.load(r)["choices"][0]["message"]["content"], r.headers["X-Ossify-Tier"]


def test_accuracy_on_unseen(built):
    _, stats, total = built
    for tier in ("code", "model"):
        n, right = stats[tier]
        assert not n or right / n >= 0.9
    assert stats["code"][0] + stats["model"][0] > total * 0.3


def test_save_and_restore(built, tmp_path):
    bundle = built[0]
    save(bundle, tmp_path)
    again = restore(tmp_path)
    for text in ("charged twice please help", "reset my password", "zzz qqq"):
        assert answer(again, text) == answer(bundle, text)


def test_proxy_routes_and_falls_back(built, tmp_path):
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    state = State(built[0], run(upstream), tmp_path / "log.jsonl", check_every=1000)
    server = serve(state, 0)
    url = run(server)
    assert ask(url, "reset my password")[0] == "account"
    assert ask(url, "zzz qqq") == ("upstream", "llm")
    assert ask(url, "reset my password", "other task") == ("upstream", "llm")
    state.check_every = 1
    for _ in range(20):
        ask(url, "reset my password")
    assert not state.enabled
    assert ask(url, "reset my password") == ("upstream", "llm")
    server.shutdown()
    upstream.shutdown()


def test_csv_gives_same_result_as_jsonl(built, tmp_path):
    lines = subprocess.check_output([sys.executable, ROOT / "demo_data.py"], text=True).splitlines()
    path = tmp_path / "tickets.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Input", "Output"])
        writer.writerows((r["input"], r["output"]) for r in map(json.loads, lines))
    assert build(path)[1] == built[1]


def test_report_holds_no_messages(tmp_path):
    (tmp_path / "logs.jsonl").write_text(subprocess.check_output([sys.executable, ROOT / "demo_data.py"], text=True))
    subprocess.run([sys.executable, ROOT / "cli.py", "logs.jsonl"], cwd=tmp_path, check=True, capture_output=True)
    text = (tmp_path / "ossify_report.txt").read_text()
    assert "calls kept off the big AI" in text
    assert "password" not in text


def test_messy_files(tmp_path):
    path = tmp_path / "excel.csv"
    path.write_text("Message,Tag\nfactura está mal,cuenta\nне могу войти,account\n", encoding="utf-8")
    assert [x for _, rows in [load(path)] for x, _ in rows] == ["factura está mal", "не могу войти"]
    path.write_bytes("text,label\nfactura está mal,cuenta\n".encode("cp1252"))
    assert load(path)[1] == [("factura está mal", "cuenta")]
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n")
    for broken in (bad, tmp_path / "missing.csv"):
        with pytest.raises(SystemExit):
            load(broken)


def test_shrink_keeps_meaning_parts():
    text = 'I would like you to please label the ticket.\n\n\n\nReply "please wait" in order to hold.\n```\nplease   keep\n```\n  - indented'
    out = shrink(text)
    assert out.startswith("label the ticket.")
    assert '"please wait" to hold' in out
    assert "please   keep" in out
    assert "\n  - indented" in out
    assert len(out) < len(text)


def test_unfamiliar_messages_go_to_big_ai(built):
    for text in ("do you have a student discount", "what are your hours on friday", "my dog ate the router"):
        assert answer(built[0], text)[1] == "llm"
