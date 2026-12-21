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

import neural
from core import answer, build, load, restore, save, shrink
from demo_data import SYSTEM
from proxy import State, serve


class Fake(BaseHTTPRequestHandler):
    reply = "upstream"

    def log_message(self, *args):
        pass

    def do_POST(self):
        Fake.seen = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        data = json.dumps({"choices": [{"message": {"content": self.reply}}], "usage": {"prompt_tokens": 1000, "completion_tokens": 10}}).encode()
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
    result = built[1][0]
    stats, total = result["stats"], result["tested"]
    for tier in ("code", "model"):
        n, right = stats[tier]
        assert not n or right / n >= 0.9
    assert stats["code"][0] + stats["model"][0] > total * 0.3


def test_save_and_restore(built, tmp_path):
    bundle = built[0]
    save(bundle, tmp_path)
    again = restore(tmp_path)
    for text in ("charged twice please help", "reset my password", "zzz qqq"):
        assert answer(again["tasks"][0], text) == answer(bundle["tasks"][0], text)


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
    assert SYSTEM in state.disabled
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
    page = (tmp_path / "ossify_report.html").read_text()
    assert "Ossify report" in page and "password" not in page


def test_messy_files(tmp_path):
    path = tmp_path / "excel.csv"
    path.write_text("Message,Tag\nfactura está mal,cuenta\nне могу войти,account\n", encoding="utf-8")
    assert [x for x, _ in load(path)[0][1]] == ["factura está mal", "не могу войти"]
    path.write_bytes("text,label\nfactura está mal,cuenta\n".encode("cp1252"))
    assert load(path)[0][1] == [("factura está mal", "cuenta")]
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
        assert answer(built[0]["tasks"][0], text)[1] == "llm"


def demo_rows():
    return [json.loads(line) for line in subprocess.check_output([sys.executable, ROOT / "demo_data.py"], text=True).splitlines()]


def test_several_tasks_and_skips_the_rest(tmp_path):
    rows = demo_rows()
    other = "Which team should take this?"
    teams = {"billing": "money", "refund": "money", "bug": "engineering", "account": "support"}
    rows += [{"system": other, "input": r["input"], "output": teams[r["output"]]} for r in rows]
    rows += [{"system": "Write a reply.", "input": f"question {i}", "output": f"long answer {i}"} for i in range(200)]
    path = tmp_path / "logs.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    bundle, results, skipped = build(path)
    assert len(results) == 2 and len(skipped) == 1
    save(bundle, tmp_path / "out")
    tasks = {task["system"]: task for task in restore(tmp_path / "out")["tasks"]}
    assert answer(tasks[SYSTEM], "reset my password")[0] == "account"
    assert answer(tasks[other], "reset my password")[0] == "support"


def test_records_without_a_model_then_builds(tmp_path):
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    log = tmp_path / "log.jsonl"
    server = serve(State({"target": 0.95, "tasks": []}, run(upstream), log), 0)
    url = run(server)
    for r in demo_rows()[:150]:
        assert ask(url, r["input"]) == ("upstream", "llm")
    server.shutdown()
    upstream.shutdown()
    assert build(log)[1][0]["examples"] >= 100


@pytest.mark.skipif(not (neural.available() and Path(neural.MODEL).is_dir()), reason="set OSSIFY_MODEL to a local model folder")
def test_neural_model_saves_and_restores(tmp_path):
    rows = demo_rows()[:400]
    path = tmp_path / "logs.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    bundle = build(path, kind="neural")[0]
    save(bundle, tmp_path / "out")
    again = restore(tmp_path / "out")
    for text in ("reset my password", "charged twice please help", "zzz qqq"):
        assert answer(again["tasks"][0], text) == answer(bundle["tasks"][0], text)


def test_learns_while_running(tmp_path):
    import time
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    log = tmp_path / "log.jsonl"
    learn = {"every": 150, "data": None, "out": tmp_path / "out", "kind": "simple"}
    state = State({"target": 0.95, "tasks": []}, run(upstream), log, learn=learn)
    server = serve(state, 0)
    url = run(server)
    rows = demo_rows()
    for r in rows[:150]:
        ask(url, r["input"])
    for _ in range(100):
        if state.tasks:
            break
        time.sleep(0.2)
    assert SYSTEM in state.tasks
    assert (tmp_path / "out" / "model.json").is_file()
    assert ask(url, "reset my password")[1] in ("code", "model", "llm")
    server.shutdown()
    upstream.shutdown()


def test_csv_built_model_still_routes(tmp_path):
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    path = tmp_path / "tickets.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["input", "output"])
        writer.writerows((r["input"], r["output"]) for r in demo_rows())
    bundle = build(path)[0]
    server = serve(State(bundle, run(upstream), tmp_path / "log.jsonl", check_every=1000), 0)
    url = run(server)
    assert ask(url, "reset my password", "some other prompt")[0] == "account"
    server.shutdown()
    upstream.shutdown()


def test_shadow_mode_never_answers_itself(built, tmp_path):
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    log = tmp_path / "log.jsonl"
    state = State(built[0], run(upstream), log, check_every=1000, shadow=True)
    server = serve(state, 0)
    url = run(server)
    assert ask(url, "reset my password") == ("upstream", "llm")
    assert state.shadow_seen["code"][0] + state.shadow_seen["model"][0] >= 1
    assert (tmp_path / "log.jsonl.misses").is_file()
    with urllib.request.urlopen(url + "/") as r:
        assert "shadow" in json.load(r)
    server.shutdown()
    upstream.shutdown()


def test_fixes_beat_the_logs(tmp_path):
    base = tmp_path / "logs.jsonl"
    base.write_text(json.dumps({"input": "hello there", "output": "a"}) + "\n")
    fixes = tmp_path / "fixes.csv"
    fixes.write_text("input,output\nhello there,b\n")
    assert load([base, fixes])[0][1] == [("hello there", "b")]


def test_report_lists_mixed_up_categories(built):
    assert isinstance(built[1][0]["confused"], list)


def test_cache_repeats_and_cap_output(built, tmp_path):
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    state = State(built[0], run(upstream), tmp_path / "log.jsonl", check_every=1000, cache=True, cap=True)
    server = serve(state, 0)
    url = run(server)
    assert ask(url, "zzz qqq") == ("upstream", "llm")
    assert Fake.seen["max_tokens"] == 16
    assert ask(url, "zzz qqq") == ("upstream", "cache")
    assert state.counts["cache"] == 1
    with urllib.request.urlopen(url + "/dashboard") as r:
        assert b"Ossify" in r.read()
    server.shutdown()
    upstream.shutdown()


def test_measures_real_cost(built, tmp_path):
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    state = State(built[0], run(upstream), tmp_path / "log.jsonl", check_every=1000, price=(1.0, 2.0))
    server = serve(state, 0)
    url = run(server)
    ask(url, "zzz qqq")
    assert ask(url, "reset my password")[0] == "account"
    with urllib.request.urlopen(url + "/") as r:
        report = json.load(r)
    assert report["cost_source"] == "measured"
    assert abs(report["cost_per_call"] - 0.00102) < 1e-9
    assert report["saved_dollars"] == 0.001
    server.shutdown()
    upstream.shutdown()


def test_prepare_chat_logs(tmp_path):
    rows = [json.loads(line) for line in (ROOT / "demo.jsonl").read_text().splitlines()[:150]]
    src = tmp_path / "logs.jsonl"
    src.write_text("".join(json.dumps({"messages": [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["input"]}, {"role": "assistant", "content": r["output"]}]}) + "\n" for r in rows))
    out = tmp_path / "t.csv"
    subprocess.run([sys.executable, str(ROOT / "cli.py"), "prepare", str(src), "--out", str(out)], check=True, capture_output=True)
    got = list(csv.DictReader(out.open()))
    assert len(got) == 150 and got[0]["system"] == rows[0]["system"] and got[0]["output"] == rows[0]["output"]
    assert load(out)[0][0] == rows[0]["system"]
