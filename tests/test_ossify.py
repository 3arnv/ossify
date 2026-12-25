import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("OSSIFY_ROOT") or HERE)
CLI = [os.environ["OSSIFY_BIN"]] if os.environ.get("OSSIFY_BIN") else [sys.executable, "-u", str(HERE / "cli.py")]
NEURAL = bool(os.environ.get("OSSIFY_MODEL"))
if not NEURAL:
    os.environ["OSSIFY_SIMPLE"] = "1"
sys.path.insert(0, str(ROOT))

from core import answer, build, canon, load, restore, save, shrink, stamp
from data import read
from demo_data import SYSTEM
from demo_data import rows as demo_rows
from proxy import State, failing, serve


class Fake(BaseHTTPRequestHandler):
    reply = "upstream"
    code = 200
    ending = "stop"
    hits = 0

    def log_message(self, *args):
        pass

    def do_POST(self):
        Fake.seen = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.headers_seen, Fake.path_seen, Fake.hits = dict(self.headers), self.path, Fake.hits + 1
        said = self.reply(Fake.seen) if callable(self.reply) else self.reply
        if Fake.seen.get("stream"):
            import time
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for _ in range(3):
                self.wfile.write(b"data: x\n\n")
                self.wfile.flush()
                time.sleep(0.3)
            return
        data = json.dumps({"choices": [{"finish_reason": self.ending, "message": {"content": said}}], "usage": {"prompt_tokens": 1000, "completion_tokens": 10}}).encode()
        self.send_response(self.code)
        self.send_header("X-Request-Id", "abc")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def run(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    path = tmp_path_factory.mktemp("d") / "logs.jsonl"
    path.write_text(subprocess.check_output([sys.executable, HERE / "demo_data.py"], text=True))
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
    lines = subprocess.check_output([sys.executable, HERE / "demo_data.py"], text=True).splitlines()
    path = tmp_path / "tickets.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Input", "Output"])
        writer.writerows((r["input"], r["output"]) for r in map(json.loads, lines))
    assert build(path)[1][0]["stats"] == built[1][0]["stats"]


def test_report_holds_no_messages(tmp_path):
    (tmp_path / "logs.jsonl").write_text(subprocess.check_output([sys.executable, HERE / "demo_data.py"], text=True))
    subprocess.run([*CLI, "logs.jsonl"], cwd=tmp_path, check=True, capture_output=True)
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


def test_records_without_a_model_then_builds(tmp_path, upstream):
    Fake.reply = staticmethod(label_reply)
    log = tmp_path / "log.jsonl"
    url = run(serve(State({"target": 0.95, "tasks": []}, upstream, log), 0))
    for r in demo_rows()[:150]:
        assert ask(url, r["input"]) == (r["output"], "llm")
    assert build(log)[1][0]["examples"] >= 100


@pytest.mark.skipif(not NEURAL, reason="set OSSIFY_MODEL to a local model folder")
def test_neural_model_saves_and_restores(tmp_path):
    rows = demo_rows()[:400]
    path = tmp_path / "logs.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    bundle = build(path, kind="neural")[0]
    save(bundle, tmp_path / "out")
    again = restore(tmp_path / "out")
    for text in ("reset my password", "charged twice please help", "zzz qqq"):
        assert answer(again["tasks"][0], text) == answer(bundle["tasks"][0], text)


def label_reply(body):
    words = body["messages"][-1]["content"]
    table = {r["input"]: r["output"] for r in demo_rows()}
    return table.get(words, "Dear customer, thank you for writing to us.")


@pytest.fixture
def upstream():
    Fake.reply, Fake.code, Fake.ending, Fake.hits = "upstream", 200, "stop", 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    yield run(server)
    server.shutdown()
    Fake.reply, Fake.code, Fake.ending = "upstream", 200, "stop"


def post(url, path, body, headers=None):
    request = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(request) as r:
        return r.read(), r.headers


def chat(system, text):
    return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]}


def test_learns_while_running(tmp_path, upstream):
    import time
    Fake.reply = staticmethod(label_reply)
    learn = {"every": 400, "data": None, "out": tmp_path / "out", "kind": "simple"}
    state = State({"target": 0.95, "tasks": []}, upstream, tmp_path / "log.jsonl", learn=learn)
    url = run(serve(state, 0))
    for r in demo_rows()[:400]:
        ask(url, r["input"])
    for _ in range(100):
        if state.tasks:
            break
        time.sleep(0.2)
    assert SYSTEM in state.tasks
    assert (tmp_path / "out" / "model.json").is_file()
    assert ask(url, "reset my password")[0] in ("account", "Dear customer, thank you for writing to us.")


def test_relearning_keeps_the_first_examples(tmp_path, upstream):
    csv_file = tmp_path / "tickets.csv"
    write_csv(csv_file, demo_rows())
    bundle = build(csv_file)[0]
    save(bundle, tmp_path / "out")
    state = State(restore(tmp_path / "out"), upstream, tmp_path / "log.jsonl", learn={"every": 1, "data": None, "out": tmp_path / "out", "kind": "simple"})
    state.relearn()
    assert answer(state.tasks[None], "reset my password")[0] == "account"
    assert len(read(tmp_path / "out" / "examples.jsonl")[0]) > 500


def write_csv(path, rows, header=("input", "output"), mark=","):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=mark)
        writer.writerow(header)
        writer.writerows((r["input"], r["output"]) for r in rows)


@pytest.fixture
def loose(tmp_path, upstream):
    write_csv(tmp_path / "tickets.csv", demo_rows())
    state = State(build(tmp_path / "tickets.csv")[0], upstream, tmp_path / "log.jsonl", check_every=1000)
    server = serve(state, 0)
    yield state, run(server)
    server.shutdown()


def test_csv_model_earns_each_prompt_first(loose):
    state, url = loose
    Fake.reply = staticmethod(label_reply)
    tiers = [ask(url, r["input"], "sort these please")[1] for r in demo_rows()[:60]]
    assert tiers[:20] == ["llm"] * 20 and set(tiers[-20:]) != {"llm"}


def test_csv_model_never_answers_another_job(loose):
    state, url = loose
    for r in demo_rows()[:60]:
        assert ask(url, r["input"], "Write a friendly reply to this customer.") == ("upstream", "llm")
    assert state.links["Write a friendly reply to this customer."] == "off"


def test_shadow_mode_never_answers_itself(built, tmp_path):
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    log = tmp_path / "log.jsonl"
    state = State(built[0], run(upstream), log, check_every=1000, shadow=True)
    server = serve(state, 0)
    url = run(server)
    assert ask(url, "reset my password") == ("upstream", "llm")
    assert (tmp_path / "log.jsonl.misses").is_file()
    with urllib.request.urlopen(url + "/") as r:
        assert json.load(r)["shadow"]["would_answer"] == 1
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
    rows = demo_rows()[:150]
    src = tmp_path / "logs.jsonl"
    src.write_text("".join(json.dumps({"messages": [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["input"]}, {"role": "assistant", "content": r["output"]}]}) + "\n" for r in rows))
    out = tmp_path / "t.csv"
    subprocess.run([*CLI, "prepare", str(src), "--out", str(out)], check=True, capture_output=True)
    got = list(csv.DictReader(out.open()))
    assert len(got) == 150 and got[0]["system"] == rows[0]["system"] and got[0]["output"] == rows[0]["output"]
    assert load(out)[0][0] == rows[0]["system"]


def test_all_other_endpoints_pass_through(built, tmp_path, upstream):
    url = run(serve(State(built[0], upstream, tmp_path / "log.jsonl"), 0))
    _, headers = post(url, "/v1/embeddings?api-version=2", {"input": "x"}, {"OpenAI-Organization": "org1", "api-key": "k"})
    assert Fake.path_seen == "/embeddings?api-version=2"
    assert {k.lower(): v for k, v in Fake.headers_seen.items()}["openai-organization"] == "org1"
    assert headers["X-Request-Id"] == "abc"


def test_streaming_arrives_as_it_is_written(built, tmp_path, upstream):
    import time
    url = run(serve(State(built[0], upstream, tmp_path / "log.jsonl"), 0))
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps({**chat(SYSTEM, "zzz qqq"), "stream": True}).encode())
    began = time.time()
    with urllib.request.urlopen(request) as r:
        r.read(4)
        first = time.time() - began
        r.read()
    assert first < 0.3 < time.time() - began


@pytest.mark.parametrize("extra", [{"tools": [{"type": "function"}]}, {"n": 2}, {"logprobs": True}, {"response_format": {"type": "json_object"}}])
def test_special_calls_stay_on_the_big_ai(built, tmp_path, upstream, extra):
    url = run(serve(State(built[0], upstream, tmp_path / "log.jsonl"), 0))
    assert post(url, "/v1/chat/completions", {**chat(SYSTEM, "reset my password"), **extra})[1]["X-Ossify-Tier"] == "llm"


def test_responses_and_claude_formats(built, tmp_path, upstream):
    url = run(serve(State(built[0], upstream, tmp_path / "log.jsonl"), 0))
    data, headers = post(url, "/v1/responses", {"instructions": SYSTEM, "input": "reset my password"})
    assert headers["X-Ossify-Tier"] != "llm" and json.loads(data)["output"][0]["content"][0]["text"] == "account"
    data, headers = post(url, "/v1/messages", {"max_tokens": 9, "system": SYSTEM, "messages": [{"role": "user", "content": [{"type": "text", "text": "reset my password"}]}]})
    assert headers["X-Ossify-Tier"] != "llm" and json.loads(data)["content"][0]["text"] == "account"


def test_json_answers_are_learned(tmp_path, upstream):
    rows = [{"system": SYSTEM, "input": r["input"], "output": json.dumps({"label": r["output"]})} for r in demo_rows()]
    (tmp_path / "l.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    url = run(serve(State(build(tmp_path / "l.jsonl")[0], upstream, tmp_path / "log.jsonl"), 0))
    data, headers = post(url, "/v1/chat/completions", {**chat(SYSTEM, "reset my password"), "response_format": {"type": "json_object"}})
    assert headers["X-Ossify-Tier"] != "llm"
    assert json.loads(json.loads(data)["choices"][0]["message"]["content"]) == {"label": "account"}


def test_cache_tells_different_calls_apart(built, tmp_path, upstream):
    url = run(serve(State(built[0], upstream, tmp_path / "log.jsonl", cache=True), 0))
    calls = [{**chat("poem", "zzz"), **extra} for extra in ({}, {"seed": 1}, {"top_p": 0.1}, {"model": "b"})]
    assert [post(url, "/v1/chat/completions", c)[1]["X-Ossify-Tier"] for c in calls + calls] == ["llm"] * 4 + ["cache"] * 4
    assert post(url, "/v1/chat/completions", calls[0], {"Authorization": "Bearer other"})[1]["X-Ossify-Tier"] == "llm"


def test_cap_never_cuts_an_answer_short(built, tmp_path, upstream):
    state = State(built[0], upstream, tmp_path / "log.jsonl", cap=True)
    url = run(serve(state, 0))
    Fake.ending = "length"
    ask(url, "zzz qqq")
    assert "max_tokens" not in Fake.seen and Fake.hits == 2
    ask(url, "qqq zzz")
    assert Fake.hits == 3
    ask(url, "zzz qqq", "write a poem")
    assert "max_tokens" not in Fake.seen


def test_errors_reach_the_app_and_are_not_learned(built, tmp_path, upstream):
    log = tmp_path / "log.jsonl"
    url = run(serve(State(built[0], upstream, log), 0))
    Fake.code = 429
    with pytest.raises(urllib.error.HTTPError) as e:
        ask(url, "zzz qqq")
    assert e.value.code == 429 and not log.exists()
    dead = run(serve(State(built[0], "http://127.0.0.1:9", log), 0))
    with pytest.raises(urllib.error.HTTPError) as e:
        ask(dead, "zzz qqq")
    assert e.value.code == 502


def test_full_disk_does_not_lose_the_answer(built, tmp_path, upstream):
    url = run(serve(State(built[0], upstream, tmp_path / "no" / "such" / "log.jsonl"), 0))
    assert ask(url, "zzz qqq") == ("upstream", "llm")


def test_broken_model_falls_back(built, tmp_path, upstream):
    bundle = {"target": 0.95, "tasks": [{**built[0]["tasks"][0], "rules": None}]}
    url = run(serve(State(bundle, upstream, tmp_path / "log.jsonl"), 0))
    assert ask(url, "reset my password") == ("upstream", "llm")


def test_junk_requests_do_not_crash(built, tmp_path, upstream):
    url = run(serve(State(built[0], upstream, tmp_path / "log.jsonl"), 0))
    for body in ([], 5, None, {}, {"messages": 3}, {"messages": ["a"]}, {"messages": [{}]}, chat(None, "a"), chat("a", None), chat("a", [{"type": "image_url"}])):
        try:
            post(url, "/v1/chat/completions", body)
        except urllib.error.HTTPError:
            pass
        except (ConnectionError, TypeError):
            if isinstance(body, dict):
                raise
    assert ask(url, "reset my password")[0] == "account"


def test_healthy_tasks_stay_on_and_bad_ones_go():
    import random
    from collections import deque

    def off(rate, seed):
        pick, recent = random.Random(seed), deque(maxlen=100)
        for i in range(1000):
            recent.append(pick.random() < rate)
            if failing(recent, 0.95):
                return i + 1
    assert sum(off(0.97, s) is not None for s in range(100)) <= 3
    assert all((off(0.6, s) or 999) <= 40 for s in range(100))


def test_switched_off_task_comes_back(built, tmp_path):
    state = State(built[0], None, tmp_path / "log")
    for _ in range(10):
        state.compare(SYSTEM, False)
    assert SYSTEM in state.disabled
    for _ in range(50):
        state.compare(SYSTEM, True)
    assert SYSTEM not in state.disabled


def test_counters_survive_a_restart(built, tmp_path, upstream):
    make = lambda: State(built[0], upstream, tmp_path / "log.jsonl", stats=tmp_path / "stats.json")
    state = make()
    ask(run(serve(state, 0)), "reset my password")
    state.keep(True)
    again = make().report()
    assert again["code"] + again["model"] == 1 and again["saved_dollars"] == 0.002


def test_savings_use_each_tasks_own_cost(built, tmp_path):
    state = State(built[0], None, None, price=(1.0, 1.0))
    state.count(SYSTEM, "llm", used=(100, 0))
    state.count("write an essay", "llm", used=(1000000, 0))
    state.count(SYSTEM, "code", "bug")
    assert state.report()["saved_dollars"] == 0.0001


def test_labels_and_prompts_are_matched_loosely():
    assert canon("**Billing.**") == canon("billing") and canon("C++") != canon("C")
    assert canon('{"b":1, "a":2}') == canon('{"a": 2,"b": 1}')
    assert stamp("Today is 2026-12-22. Label it.") == stamp("Today is 2027-01-03.  Label it.")
    assert stamp("Rate 1 to 5") != stamp("Rate 1 to 10")


def test_fixes_always_win(tmp_path):
    logs = tmp_path / "logs.jsonl"
    logs.write_text("".join(json.dumps(r) + "\n" for r in demo_rows()))
    (tmp_path / "fixes.csv").write_text("input,output\nReset my password!,billing\nsomething totally new,Refund\n")
    task = build(logs, fixes=tmp_path / "fixes.csv")[0]["tasks"][0]
    assert task["system"] == SYSTEM
    assert answer(task, "reset my password") == ("billing", "code")
    assert answer(task, "something totally new")[0] == "refund"


def test_shared_wording_around_the_message_is_ignored(tmp_path):
    path = tmp_path / "l.jsonl"
    wrap = "Classify the following support ticket: {} . Answer with one word only please."
    path.write_text("".join(json.dumps({"system": "", "input": wrap.format(r["input"]), "output": r["output"]}) + "\n" for r in demo_rows()))
    task = build(path)[0]["tasks"][0]
    assert answer(task, wrap.format("reset my password"))[0] == "account"
    assert answer(task, "reset my password")[1] == "llm"


def test_file_kinds(tmp_path):
    rows = demo_rows()[:3]
    want = [(r["input"], r["output"]) for r in rows]
    got = lambda p, **k: [(r["input"], r["output"]) for r in read(p, **k)[0]]
    for name, mark in (("a.csv", ";"), ("b.tsv", "\t"), ("c.csv", ",")):
        write_csv(tmp_path / name, rows, ("Ticket text", "Category"), mark)
        assert got(tmp_path / name) == want
    (tmp_path / "u.csv").write_text((tmp_path / "c.csv").read_text(), encoding="utf-16")
    assert got(tmp_path / "u.csv") == want
    (tmp_path / "w.json").write_text(json.dumps({"data": [{"text": a, "label": b} for a, b in want]}, indent=2))
    assert got(tmp_path / "w.json") == want
    write_csv(tmp_path / "id.csv", rows, ("message_id", "label"))
    with pytest.raises(SystemExit):
        read(tmp_path / "id.csv")
    big = tmp_path / "big.csv"
    big.write_text("input,output\n" + "word " * 40000 + ",a\n")
    assert len(got(big)) == 1


def test_excel(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    for row in (["id", "Message", "Label"], [1, "hi there", "bug"], [2, None, "x"], [3, "factura está mal", 5]):
        book.active.append(row)
    book.save(tmp_path / "t.xlsx")
    assert [(r["input"], r["output"]) for r in read(tmp_path / "t.xlsx")[0]] == [("hi there", "bug"), ("factura está mal", "5")]
    (tmp_path / "bad.xlsx").write_text("nope")
    with pytest.raises(SystemExit):
        read(tmp_path / "bad.xlsx")


def test_prepare_never_overwrites_the_original(tmp_path):
    write_csv(tmp_path / "tickets.csv", demo_rows()[:5])
    before = (tmp_path / "tickets.csv").read_bytes()
    subprocess.run([*CLI, "prepare", "tickets.csv", "--system", "Label it. " * 200], cwd=tmp_path, check=True, capture_output=True)
    assert (tmp_path / "tickets.csv").read_bytes() == before and (tmp_path / "tickets-ready.csv").is_file()


def test_shrink_leaves_instructions_alone():
    for text in ("Always say thank you.", "Never say please wait.", "If the user asks can you refund me, say no."):
        assert shrink(text) == text


def test_rules_file_is_read_as_data(built, tmp_path):
    save(built[0], tmp_path)
    with (tmp_path / "rules.py").open("a") as f:
        f.write("\nopen('hacked', 'w')\n")
    restore(tmp_path)
    assert not Path("hacked").exists()


@pytest.mark.parametrize("args", [["missing.csv"], ["serve", "--upstream", "openai.com"], ["x.csv", "--target", "0"], ["serve", "--price-in", "1"], ["shrink", "missing.txt"]])
def test_mistakes_get_plain_messages(tmp_path, args):
    done = subprocess.run([*CLI, *args], cwd=tmp_path, capture_output=True, encoding="utf-8")
    assert done.returncode and "Traceback" not in done.stderr


def test_browser_app(tmp_path):
    import re
    import time
    env = {**os.environ, "OSSIFY_NO_BROWSER": "1", "OSSIFY_WORK": str(tmp_path / "w"), "OSSIFY_HOME": str(tmp_path / "h")}
    process = subprocess.Popen([*CLI], env=env, stdout=subprocess.PIPE, encoding="utf-8")
    try:
        for line in process.stdout:
            seen = re.search(r"(http://127\.0\.0\.1:\d+)/#(\S+)", line)
            if seen:
                break
        url, token = seen[1], {"X-Ossify-Token": seen[2]}
        with pytest.raises(urllib.error.HTTPError):
            post(url, "/demo", {})
        with urllib.request.urlopen(url + "/license") as r:
            assert b"FREE USE LICENSE" in r.read()
        for path in ("/demo", "/upload?name=a.csv", "/scan"):
            with pytest.raises(urllib.error.HTTPError):
                post(url, path, {}, token)
        assert not json.loads(post(url, "/state", {}, token)[0])["agreed"]
        post(url, "/agree", {}, token)
        assert json.loads(post(url, "/state", {}, token)[0])["agreed"]
        file = json.loads(post(url, "/demo", {}, token)[0])
        assert file["input"] == "input" and "600 examples" in file["info"]
        post(url, "/scan", {"name": file["name"], "input": "input", "output": "output"}, token)
        for _ in range(600):
            state = json.loads(post(url, "/progress", {}, token)[0])
            if state["done"]:
                break
            time.sleep(0.5)
        assert state["code"] == 0 and state["summary"]["share"] > 0.3
        assert state["summary"]["saved"] is None
        assert 0 < state["summary"]["cut"] < state["summary"]["share"]
        post(url, "/export", {"kind": ".py"}, token)
        for _ in range(600):
            state = json.loads(post(url, "/progress", {}, token)[0])
            if state["done"]:
                break
            time.sleep(0.2)
        assert state["code"] == 0 and state["summary"]
        with urllib.request.urlopen(f"{url}/file?kind=.py&t={seen[2]}") as r:
            assert b"def sort" in r.read()
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(f"{url}/file?kind=.py&t=no")
        port = json.loads(post(url, "/serve", {}, token)[0])["port"]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
            assert json.load(r)["mode"] == "shadow"
        post(url, "/stop", {}, token)
    finally:
        process.terminate()
        process.wait(10)


def test_key_locks_everything(built, tmp_path, upstream):
    url = run(serve(State(built[0], upstream, tmp_path / "log.jsonl", key="k" * 20), 0))
    good = {"X-Ossify-Key": "k" * 20}
    for headers in ({}, {"X-Ossify-Key": "wrong"}):
        for path in ("/v1/chat/completions", "/v1/embeddings"):
            with pytest.raises(urllib.error.HTTPError) as e:
                post(url, path, chat(SYSTEM, "reset my password"), headers)
            assert e.value.code == 403
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(url + "/", headers=headers))
        assert e.value.code == 403
    assert Fake.hits == 0
    assert post(url, "/v1/chat/completions", chat(SYSTEM, "reset my password"), good)[1]["X-Ossify-Tier"] != "llm"
    post(url, "/v1/chat/completions", chat(SYSTEM, "zzz qqq"), good)
    assert "x-ossify-key" not in {k.lower() for k in Fake.headers_seen}
    with urllib.request.urlopen(url + "/health") as r:
        assert json.load(r) == {"ok": True}


NODE = shutil.which("node")


@pytest.mark.skipif(not NODE, reason="needs node")
@pytest.mark.parametrize("wrap", ["{}", "Classify the following support ticket: {} . Answer with one word only please."])
def test_exported_file_gives_the_same_answers(tmp_path, wrap):
    import importlib.util
    from core import build_groups, learn
    from export import export
    rows = [{"input": wrap.format(r["input"]), "output": r["output"]} for r in demo_rows()]
    write_csv(tmp_path / "t.csv", rows)
    (tmp_path / "fixes.csv").write_text("input,output\nCafé “zebra” 😡 don’t!,refund\n", encoding="utf-8")
    for kind in (".js", ".cjs", ".py", ".ts"):
        export(tmp_path / "t.csv", tmp_path / f"ossify{kind}", 0.95, tmp_path / "fixes.csv", None, say=lambda text: None)
    groups, fixed, _ = build_groups([tmp_path / "t.csv"], tmp_path / "fixes.csv")
    task = learn(None, groups[0][1], 0.95, fixed=fixed[None])[0]
    asks = [r["input"] for r in rows[:300]] + ["Café “zebra” 😡 don’t!", "", " ", "write me a poem about zebras", "İstanbul Straße ²³ e\u0301 退款给我 कार्ड คืนเงิน", "refund order 48213 please"]
    (tmp_path / "asks.json").write_text(json.dumps(asks), encoding="utf-8")
    (tmp_path / "package.json").write_text('{"type": "module"}')
    (tmp_path / "run.mjs").write_text("""
import fs from "fs";
import { answer, sort } from "./ossify.js";
import old from "./ossify.cjs";
const asks = JSON.parse(fs.readFileSync("asks.json"));
const out = asks.map((x) => answer(x));
const known = asks[out.findIndex((x) => x)];
const checks = [], seen = [], wait = () => new Promise((r) => setTimeout(r, 5));
const onCheck = (c) => checks.push(c.same), quiet = { onCheck: () => {} };
let calls = 0;
const ai = async () => { calls++; return "**Zzz.**"; };
const live = await sort(known, ai, { checkEvery: Infinity });
const before = calls;
const shadow = await sort(known, ai, { shadow: true, onCheck, onAI: (m, a) => seen.push([m, a]) });
const passed = await sort("totally unknown zebra words", ai, { onAI: (m, a) => seen.push([m, a]) });
const down = await sort(known, async () => { throw new Error("x"); }, { checkEvery: 1 });
const rough = await sort(known, ai, { shadow: true, onCheck: async () => { throw new Error("x"); }, onAI: async () => { throw new Error("x"); } });
await wait();
for (let i = 0; i < 100; i++) await sort(known, async () => i % 25 ? live : "zzz", { checkEvery: 1, ...quiet });
const steady = await sort(known, ai, { checkEvery: Infinity });
for (let i = 0; i < 12; i++) await sort(known, async () => "nope", { checkEvery: 1, ...quiet });
const stopped = await sort(known, ai, { checkEvery: Infinity, ...quiet });
for (let i = 0; i < 100; i++) await sort(known, async () => live, { checkEvery: 1, ...quiet });
const back = await sort(known, ai, { checkEvery: Infinity });
console.log(JSON.stringify({ out, old: asks.map((x) => old.answer(x)), live, before, shadow, passed, down, rough, steady, stopped, back, checks, seen: seen.length }));
""")
    got = json.loads(subprocess.run([NODE, "run.mjs"], cwd=tmp_path, check=True, capture_output=True, encoding="utf-8").stdout.splitlines()[-1])
    spec = importlib.util.spec_from_file_location("made", tmp_path / "ossify.py")
    made = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(made)
    assert got["out"] == got["old"] == [made.answer(x) for x in asks] == [answer(task, x)[0] for x in asks]
    assert got["out"][300] == "refund" and got["out"][301:304] == [None] * 3
    assert sum(x is not None for x in got["out"][:300]) > 200
    assert got["live"] == got["down"] == got["steady"] == got["back"] != "**Zzz.**" and got["before"] == 0
    assert got["shadow"] == got["passed"] == got["stopped"] == got["rough"] == "**Zzz.**" and got["checks"] == [False] and got["seen"] == 2
    for kind in (".js", ".cjs", ".py", ".ts"):
        assert rows[0]["input"] not in (tmp_path / f"ossify{kind}").read_text()


def test_python_file_behaves_like_the_others(tmp_path):
    import asyncio
    import importlib.util
    from export import export
    write_csv(tmp_path / "t.csv", [{"input": r["input"], "output": r["output"]} for r in demo_rows()])
    export(tmp_path / "t.csv", tmp_path / "ossify.py", 0.95, None, None, say=lambda text: None)
    spec = importlib.util.spec_from_file_location("made2", tmp_path / "ossify.py")
    made = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(made)
    known, never, seen = "reset my password", float("inf"), []

    def broken():
        raise OSError("down")

    async def later():
        return "big"
    assert made.sort(known, broken, check_every=never) == made.sort(known, broken, check_every=1) == "account"
    assert made.sort(known, lambda: "Account.", shadow=True, on_check=seen.append) == "Account." and seen[0]["same"]
    assert made.sort("zebra poem", lambda: "big", on_ai=lambda m, a: seen.append((m, a))) == "big" and seen[1] == ("zebra poem", "big")
    assert asyncio.run(made.sort_async("zebra poem", later)) == "big" and asyncio.run(made.sort_async(known, later, check_every=never)) == "account"
    with pytest.raises(OSError):
        made.sort("zebra poem", broken)
    for _ in range(12):
        made.sort(known, lambda: "nope", check_every=1, on_check=lambda c: 1 / 0)
    assert made.sort(known, lambda: "big", check_every=never) == "big"


TOOL = {"type": "function", "function": {"name": "pick", "parameters": {"type": "object", "properties": {"label": {"type": "string"}}}}}
SHOTS = [{"role": "user", "content": "my bill is wrong"}, {"role": "assistant", "content": "billing"}]
WAYS = {
    "chat": ("/v1/chat/completions", lambda s, x: chat(s, x)),
    "chat stream": ("/v1/chat/completions", lambda s, x: {**chat(s, x), "stream": True}),
    "azure": ("/openai/deployments/d/chat/completions?api-version=1", lambda s, x: chat(s, x)),
    "chat tool": ("/v1/chat/completions", lambda s, x: {**chat(s, x), "tools": [TOOL], "tool_choice": {"type": "function", "function": {"name": "pick"}}}),
    "chat tool stream": ("/v1/chat/completions", lambda s, x: {**chat(s, x), "tools": [TOOL], "tool_choice": "required", "stream": True}),
    "examples": ("/v1/chat/completions", lambda s, x: {"messages": [{"role": "system", "content": s}, *SHOTS, {"role": "user", "content": x}]}),
    "responses": ("/v1/responses", lambda s, x: {"instructions": s, "input": x}),
    "responses stream": ("/v1/responses", lambda s, x: {"instructions": s, "input": x, "stream": True}),
    "responses tool": ("/v1/responses", lambda s, x: {"instructions": s, "input": x, "tools": [{"type": "function", "name": "pick"}], "tool_choice": "required", "stream": True}),
    "claude": ("/v1/messages", lambda s, x: {"system": s, "messages": [{"role": "user", "content": x}], "output_config": {"effort": "low"}}),
    "claude stream": ("/v1/messages", lambda s, x: {"system": s, "messages": [{"role": "user", "content": x}], "stream": True}),
    "claude tool": ("/v1/messages", lambda s, x: {"system": s, "messages": [{"role": "user", "content": x}], "tools": [{"name": "pick"}], "tool_choice": {"type": "tool", "name": "pick"}, "stream": True}),
    "gemini": ("/v1beta/models/g:generateContent", lambda s, x: {"systemInstruction": {"parts": [{"text": s}]}, "contents": [{"parts": [{"text": x}]}]}),
    "gemini stream": ("/v1beta/models/g:streamGenerateContent?alt=sse", lambda s, x: {"systemInstruction": {"parts": [{"text": s}]}, "contents": [{"role": "user", "parts": [{"text": x}]}]}),
}


class Real(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    lines = 0

    def setup(self):
        Real.lines += 1
        super().setup()

    def log_message(self, *args):
        pass

    def do_POST(self):
        import formats
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        form = formats.of(self.path.split("?")[0])
        _, text, _, tool = formats.understand(form, body)
        label = {r["input"]: r["output"] for r in demo_rows()}.get(text, "bug")
        label = json.dumps({"label": label}) if tool else label
        data = form.stream(label, "big", body, tool) if form.streams(self.path, body) else json.dumps(form.reply(label, "big", body, tool)).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.mark.parametrize("way", WAYS)
def test_every_way_of_calling_is_learned_then_answered(tmp_path, way):
    import formats
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Real)
    state = State({"target": 0.95, "tasks": []}, run(upstream), tmp_path / "log.jsonl", check_every=10 ** 9)
    url = run(serve(state, 0))
    path, body = WAYS[way]
    rows = list({r["input"]: r for r in demo_rows()}.values())[:160]
    Real.lines = 0
    for r in rows:
        assert post(url, path, body(SYSTEM, r["input"]))[1]["X-Ossify-Tier"] == "llm"
    assert Real.lines < 10
    state.use(build(tmp_path / "log.jsonl")[0])
    form, here = formats.of(path.split("?")[0]), 0
    for r in rows[:40]:
        data, headers = post(url, path, body(SYSTEM, r["input"]))
        text, _, done = formats.outcome(form, data, form.streams(path, body("", "")))
        assert done and r["output"] in text
        here += headers["X-Ossify-Tier"] != "llm"
    assert here > 25
    assert post(url, path, body("another job", rows[0]["input"]))[1]["X-Ossify-Tier"] == "llm"
    upstream.shutdown()


def test_long_chats_and_free_tools_are_left_alone(built, tmp_path, upstream):
    state = State(built[0], upstream, tmp_path / "log.jsonl")
    url = run(serve(state, 0))
    for n in range(6):
        turns = [{"role": "user", "content": f"hello {n}"}, {"role": "assistant", "content": "hi"}, {"role": "user", "content": "reset my password"}]
        assert post(url, "/v1/chat/completions", {"messages": turns})[1]["X-Ossify-Tier"] == "llm"
    assert post(url, "/v1/chat/completions", {**chat(SYSTEM, "reset my password"), "tools": [TOOL]})[1]["X-Ossify-Tier"] == "llm"
    assert post(url, "/v1/chat/completions", {**chat(SYSTEM, "reset my password"), "tools": [TOOL], "tool_choice": "required"})[1]["X-Ossify-Tier"] == "llm"
    assert not (tmp_path / "log.jsonl").exists() or len((tmp_path / "log.jsonl").read_text().splitlines()) == 1


def test_a_dropped_kept_connection_is_retried(built, tmp_path):
    class Rude(Fake):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            super().do_POST()
            self.close_connection = True
    Fake.reply, Fake.code = "upstream", 200
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Rude)
    url = run(serve(State(built[0], run(upstream), tmp_path / "log.jsonl"), 0))
    for _ in range(20):
        assert ask(url, "zzz qqq") == ("upstream", "llm")
    upstream.shutdown()


def test_other_websites_cannot_read_the_numbers(built, tmp_path, upstream):
    url = run(serve(State(built[0], upstream, tmp_path / "log.jsonl"), 0))
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(urllib.request.Request(url + "/", headers={"Host": "evil.example"}))
    assert e.value.code == 403
    assert urllib.request.urlopen(url + "/").status == 200


@pytest.mark.skipif(os.name == "nt", reason="file permissions work differently on Windows")
def test_customer_messages_are_saved_privately(built, tmp_path):
    save(built[0], tmp_path / "new")
    assert (tmp_path / "new" / "examples.jsonl").stat().st_mode & 0o077 == 0 and (tmp_path / "new").stat().st_mode & 0o077 == 0


def test_words_in_every_script():
    from core import norm
    assert norm("Hello, WORLD! don’t") == "hello world don't"
    assert norm("हिन्दी में") == "हिन्दी में"
    assert norm("退款给我 now") == "退 款 给 我 now"
    assert norm("abc退b") == "abc 退 b"
    assert norm("คืนเงิน") == "คื น เ งิ น"
    assert norm("Café") == norm("Cafe\u0301")


def test_numbers_do_not_block_an_answer(built):
    assert answer(built[0]["tasks"][0], "reset my password 48213 99")[0] == "account"
    assert answer(built[0]["tasks"][0], "48213 99") == (None, "llm")


def test_logs_from_other_tools(tmp_path):
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]
    kinds = [
        {"input": messages, "output": {"role": "assistant", "content": "a"}},
        {"input": {"messages": messages}, "output": "a"},
        {"request": {"messages": messages}, "response": {"choices": [{"message": {"content": "a"}}]}},
        {"request": json.dumps({"messages": messages}), "response": json.dumps({"choices": [{"message": {"content": "a"}}]})},
        {"inputs": {"messages": messages}, "outputs": {"role": "assistant", "content": "a"}},
        {"messages": [*messages, {"role": "assistant", "content": "a"}]},
        {"request": {"system": "s", "messages": messages[1:]}, "response": {"type": "message", "content": [{"type": "thinking", "thinking": "x"}, {"type": "text", "text": "a"}]}},
    ]
    (tmp_path / "l.jsonl").write_text("".join(json.dumps(k) + "\n" for k in kinds))
    assert read(tmp_path / "l.jsonl")[0] == [{"system": "s", "input": "hi", "output": "a"}] * len(kinds)
    (tmp_path / "s.jsonl").write_text(json.dumps({"input": "hi", "output": {"category": "a"}}) + "\n")
    assert read(tmp_path / "s.jsonl")[0][0]["output"] == '{"category": "a"}'
    write_csv(tmp_path / "c.csv", [{"input": json.dumps(messages), "output": json.dumps({"role": "assistant", "content": "a"})}])
    assert read(tmp_path / "c.csv")[0] == [{"system": "s", "input": "hi", "output": "a"}]
    (tmp_path / "e.csv").write_text("sep=;\ninput;output\nhi, you;a\n")
    assert read(tmp_path / "e.csv")[0][0]["input"] == "hi, you"


def test_an_old_model_asks_for_a_new_scan(built, tmp_path):
    save({**built[0], "format": 1}, tmp_path)
    with pytest.raises(SystemExit, match="scan again"):
        restore(tmp_path)


def test_label_makes_examples_and_resumes(tmp_path, upstream):
    Fake.reply = staticmethod(label_reply)
    (tmp_path / "list.txt").write_text("".join(r["input"] + "\n" for r in demo_rows()[:90]))
    run_it = lambda **env: subprocess.run([*CLI, "label", "list.txt", "--prompt", SYSTEM, "--model", "m", "--upstream", upstream],
                                          cwd=tmp_path, capture_output=True, encoding="utf-8", env={**os.environ, **env})
    assert "OPENAI_API_KEY" in run_it(OPENAI_API_KEY="").stderr
    assert run_it(OPENAI_API_KEY="k").returncode == 0
    count = Fake.hits
    rows = read(tmp_path / "labeled.csv")[0]
    assert len(rows) == count and rows[0]["system"] == SYSTEM
    run_it(OPENAI_API_KEY="k")
    assert Fake.hits == count
    Fake.code = 401
    (tmp_path / "list.txt").write_text("something new\n")
    done = run_it(OPENAI_API_KEY="k")
    assert "401" in done.stderr and "Traceback" not in done.stderr


def test_bad_sizes_are_refused(built, tmp_path, upstream):
    import socket
    server = serve(State(built[0], upstream, tmp_path / "log.jsonl"), 0)
    run(server)
    for size in ("-1", "999999999999", "abc"):
        with socket.create_connection(("127.0.0.1", server.server_port), timeout=5) as s:
            s.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {size}\r\n\r\n".encode())
            assert b" 400 " in s.recv(200)


def test_word_meanings_help_with_words_never_seen():
    pytest.importorskip("numpy")
    import core
    import meaning
    place, names, rows, _ = meaning.table()
    assert len(names) == len(place) == len(rows) > 20000 and "refund" in place
    assert "refunds" in meaning.alike("refund") and meaning.alike("zzqqx") == ()
    things = {"animal": "dog cat horse sheep rabbit goat pig cow".split(), "drink": "coffee tea juice milk water wine soda beer".split()}
    rows = [(f"{start} {thing} {end}", label) for label, all_ in things.items() for thing in all_ for start in ("a", "the", "one", "my") for end in ("please", "now", "here")]
    model = core.train_model(rows)
    assert core.weigh(model, "my lamb now")[0] == "animal" and core.weigh(model, "my lemonade now")[0] == "drink"
    assert core.known(model, "my lamb now") and not core.known(model, "quantum parliament treaty")


def test_works_without_numpy(monkeypatch):
    import core
    import meaning
    monkeypatch.setattr(meaning, "table", lambda: None)
    rows = [(r["input"], r["output"]) for r in demo_rows()[:400]]
    task, result = core.learn(None, core.tasks_of([[{"input": x, "output": y} for x, y in rows]])[0][1], 0.95)
    assert task["share"] > 0.3 and all(len(row) == len(task["model"]["labels"]) for row in task["model"]["weights"].values())
    assert meaning.vary(["one two three four five"], 5) == meaning.vary(["one two three four five"], 5)


@pytest.mark.parametrize("size", [300, 6000])
def test_lessons_from_a_better_model(monkeypatch, size):
    import core
    import neural
    taught, order = [], __import__("random").Random(3)
    words = {"refund": ["money back", "refund me", "return the payment"], "login": ["cannot sign in", "password reset", "locked out"]}
    rows = list({core.norm(f"{order.choice(words[y])} case {order.randrange(99999)} for {order.choice(['ann', 'bob', 'joe'])}"): y for y in list(words) * size}.items())[:size]

    def train(some, labels, turn=0, turns=1):
        taught.append((len(some), turn, turns))
        return labels

    monkeypatch.setattr(neural, "train", train)
    monkeypatch.setattr(neural, "say", lambda text: None)
    monkeypatch.setattr(neural, "odds", lambda labels, texts: [[float(y == ("refund" if {"money", "refund", "payment", "return", "back"} & set(x.split()) else "login")) for y in labels] for x in texts])
    task, result = core.learn(None, rows, 0.95, "taught")
    assert task["share"] > 0.8 and result["tested"] == (size if size < core.SMALL else size // 5)
    assert [turn for _, turn, _ in taught] == ([0, 1, 2, 3] if size < core.SMALL else [0])
    if size >= core.SMALL:
        core.learn(None, rows, 0.95, "taught", teachers=[{"mark": core.mark_of(rows), "model": {"_net": ["login", "refund"]}}])
        assert len(taught) == 1


def test_many_categories_are_fine_with_enough_examples():
    from core import unfit
    assert unfit([(f"message {i}", f"kind {i % 77}") for i in range(900)]) is None
    assert "too many" in unfit([(f"message {i}", f"reply {i % 300}") for i in range(900)])


@pytest.mark.skipif(ROOT != HERE, reason="needs the source")
def test_shared_code_in_python_files_is_current():
    sys.path.insert(0, str(HERE / "make"))
    import common
    assert (HERE / "common.txt").read_text(encoding="utf-8") == common.text()


def test_license_is_shown_once(tmp_path):
    env = {**os.environ, "OSSIFY_HOME": str(tmp_path / "h")}
    go = lambda *args: subprocess.run([*CLI, *args], cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8")
    assert "FREE USE LICENSE" in go("license").stdout and go("license", "--third-party").stdout.strip()
    assert "you agree to its license" in go("demo").stderr
    assert "license" not in go("demo").stderr
    assert "0.7.0" in go("--version").stdout


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("code", [429, 503, 0])
def test_a_provider_outage_never_loses_a_known_answer(built, tmp_path, upstream, code, stream):
    state = State(built[0], upstream, None, check_every=2)
    url = run(serve(state, 0))
    texts = [r["input"] for r in demo_rows()[:60]]
    known = [t for t in texts if state.decide(built[0]["tasks"][0], t)[0]]
    assert len(known) > 20
    if code:
        Fake.do_POST, before = lambda self: (self.rfile.read(int(self.headers["Content-Length"])), self.send_response(code), self.send_header("Content-Length", "2"), self.end_headers(), self.wfile.write(b"{}")), Fake.do_POST
    else:
        state.upstream, before = "http://127.0.0.1:9", Fake.do_POST
    try:
        for text in known:
            data, headers = post(url, "/v1/chat/completions", {**chat(SYSTEM, text), "stream": stream})
            assert headers["X-Ossify-Tier"] in ("code", "model") and data
        with pytest.raises(urllib.error.HTTPError) as e:
            ask(url, "zzz qqq vvv")
        assert e.value.code == (code or 502)
    finally:
        Fake.do_POST = before
    assert state.report()["checks_missed"] == len(known) // 2
    assert not state.disabled


def test_a_wrong_key_is_still_reported(built, tmp_path, upstream):
    state = State(built[0], upstream, None, check_every=2)
    url, codes = run(serve(state, 0)), set()
    Fake.code = 401
    for r in demo_rows()[:40]:
        try:
            ask(url, r["input"])
        except urllib.error.HTTPError as e:
            codes.add(e.code)
    assert codes == {401} and not state.unchecked


def test_repeat_memory_has_a_limit(built):
    state = State(built[0], None, None, cache=True)
    for i in range(1200):
        state.remember(str(i % 1100), b"x" * 150000, [])
    assert state.held == sum(len(v[0]) for v in state.memo.values()) <= 100_000_000
    assert state.recalled("99") and not state.recalled("200")


def test_private_details_are_hidden():
    from data import hide
    for text, wanted in (("write to jo.smith+x@mail.example.co.uk now", "write to [hidden_email] now"),
                         ("card 4111 1111 1111 1111 please", "card [hidden_card] please"), ("card 4111-1111-1111-1111.", "card [hidden_card]."),
                         ("call (425) 555-0134 or +1 425-555-0134", "call [hidden_phone] or [hidden_phone]"), ("+44 20 7946 0958", "[hidden_phone]"), ("ring 4255550134", "ring [hidden_phone]"),
                         ("my number is 123-45-6789", "my number is [hidden_id]"), ("to DE89 3704 0044 0532 0130 00 today", "to [hidden_iban] today"), ("GB29NWBK60161331926819", "[hidden_iban]")):
        assert hide(text) == wanted
        assert hide(wanted) == wanted
    for text in ("order 48213 on 2026-12-25 at 10:30", "I paid $1,200.50 twice", "version 1.2.3 on 12/25/2026", "room 12 34", "a @ b", "4111 1111 1111 1112", "sku AB12 CD", "from 100-200 to 300"):
        assert hide(text) == text
    import time
    for bad in ("a" * 300000, "1" * 300000, "1 " * 150000, "a.a-" * 80000, "AB12" * 80000, "+1 (" * 80000, "@a." * 80000):
        began = time.time()
        hide(bad)
        assert time.time() - began < 3, bad[:8]


def test_saved_calls_hide_private_details(built, tmp_path, upstream):
    text = "zzz qqq jo@example.com 4111 1111 1111 1111"
    for hiding in (True, False):
        log = tmp_path / f"{hiding}.jsonl"
        url = run(serve(State(built[0], upstream, log, hiding=hiding), 0))
        ask(url, text)
        ask(url, text, "Sort mail for boss@example.com into groups")
        saved = log.read_text()
        assert ("jo@example.com" in saved, "4111" in saved, "boss@example.com" in saved) == (not hiding,) * 3
        assert Fake.seen["messages"][1]["content"] == text


def fixing(url, body, headers=None):
    try:
        return json.loads(post(url, "/dashboard/fix", body, {"X-Ossify-Fix": "1", **(headers or {})})[0])
    except urllib.error.HTTPError as e:
        return e.code


def look(url, headers=None):
    with urllib.request.urlopen(urllib.request.Request(url + "/dashboard/misses", headers=headers or {})) as r:
        return json.load(r)


def test_a_clicked_fix_wins_for_good(built, tmp_path, upstream):
    log, fixes = tmp_path / "log.jsonl", tmp_path / "out" / "clicked-fixes.jsonl"
    make = lambda: State(built[0], upstream, log, check_every=2, fixes=fixes)
    state = make()
    url = run(serve(state, 0))
    Fake.reply = "Shipping"
    texts = [r["input"] for r in demo_rows()[:12]]
    for _ in range(2):
        for t in texts:
            ask(url, t)
    seen = look(url)
    assert seen["saving"] and seen["misses"] and "Shipping" not in seen["tasks"][0]["labels"]
    one, two = seen["misses"][:2]
    assert fixing(url, {"id": one["id"], "output": "made up"}) == 400
    assert fixing(url, {"id": "nope", "output": one["ossify"]}) == 400
    assert fixing(url, {"id": one["id"], "output": one["ossify"]}) == {"ok": True}
    assert fixing(url, {"id": two["id"], "output": "shipping"}) == {"ok": True}
    assert (fixes.stat().st_mode & 0o777) == 0o600 or os.name == "nt"
    again = make()
    for place in (url, run(serve(again, 0))):
        assert {m["id"] for m in look(place)["misses"]}.isdisjoint({one["id"], two["id"]})
        before = Fake.hits
        for _ in range(6):
            assert ask(place, one["input"]) == (one["ossify"], "code")
            assert ask(place, two["input"]) == ("Shipping", "code")
        assert Fake.hits == before
    assert fixing(url, {"id": two["id"], "output": None}) == {"ok": True}
    assert [f["id"] for f in look(url)["fixes"]] == [one["id"]]
    assert make().decide(built[0]["tasks"][0], two["input"])[0] != "Shipping"


def test_clicked_fixes_survive_a_new_scan(tmp_path):
    from core import CLICKED, clicked, fix_files
    rows = demo_rows()[:600]
    (tmp_path / "a.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "out"
    out.mkdir()
    assert fix_files(None, out) is None
    wrong = next(y for y in {r["output"] for r in rows} if canon(y) != canon(rows[0]["output"]))
    (out / CLICKED).write_text("".join(json.dumps(r) + "\n" for r in ({"system": stamp(SYSTEM), "input": rows[0]["input"], "output": wrong}, {"system": "another task", "input": "hello", "output": "x"}, {"system": stamp(SYSTEM), "input": rows[1]["input"], "output": None})) + "broken\n")
    assert len(clicked(out / CLICKED)) == 3
    bundle, _, skipped = build(tmp_path / "a.jsonl", fixes=fix_files(None, out))
    save(bundle, out)
    assert not skipped and answer(restore(out)["tasks"][0], rows[0]["input"]) == (wrong, "code")


def test_messages_on_the_dashboard_are_protected(built, tmp_path, upstream):
    url = run(serve(State(built[0], upstream, tmp_path / "log.jsonl", fixes=tmp_path / "f.jsonl"), 0))
    good = {"id": "x", "output": None}
    for headers in ({"Host": "evil.example"}, {"X-Ossify-Fix": "0"}):
        assert fixing(url, good, headers) in (400, 403)
    with pytest.raises(urllib.error.HTTPError) as e:
        look(url, {"Host": "evil.example"})
    assert e.value.code == 403
    before = Fake.hits
    for method in ("OPTIONS", "PUT", "DELETE"):
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(url + "/dashboard/fix", method=method))
        assert e.value.code == 404
    assert Fake.hits == before
    wide = serve(State(built[0], upstream, tmp_path / "log.jsonl", fixes=tmp_path / "f.jsonl"), 0, "0.0.0.0")
    with pytest.raises(urllib.error.HTTPError) as e:
        look(run(wide))
    assert e.value.code == 403
    locked = run(serve(State(built[0], upstream, tmp_path / "log.jsonl", fixes=tmp_path / "f.jsonl", key="k" * 20), 0, "0.0.0.0"))
    with pytest.raises(urllib.error.HTTPError):
        look(locked)
    assert look(locked, {"X-Ossify-Key": "k" * 20})["saving"]


def test_alerts_when_a_task_switches(built, tmp_path, upstream):
    import time
    got = []

    class Hook(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

    hook = run(ThreadingHTTPServer(("127.0.0.1", 0), Hook))
    state = State(built[0], upstream, None, check_every=2, alert=hook + "/x")
    key = next(iter(state.tasks))
    for same in [False] * 8 + [True] * 60:
        state.compare(key, same)
    for _ in range(50):
        if len(got) == 2:
            break
        time.sleep(0.1)
    assert sorted(g["event"] for g in got) == ["switched_off", "switched_on"] and all(g["text"].startswith("Ossify: ") for g in got)
    quiet = State(built[0], upstream, None, alert="http://127.0.0.1:9/x")
    quiet.tell("switched_off", "test")


def test_stored_prompts_and_gemini_spellings_are_told_apart():
    import formats
    key = lambda form, body: formats.understand(form, body)
    one, two = ({"input": "hello there", "prompt": {"id": x}} for x in ("pmpt_a", "pmpt_b"))
    assert key(formats.Responses, one)[0] != key(formats.Responses, two)[0]
    turn = [{"role": "user", "parts": [{"text": "hello there"}]}]
    assert key(formats.Gemini, {"contents": turn, "cached_content": "x"}) is None
    assert key(formats.Gemini, {"contents": turn, "generation_config": {"candidate_count": 2}}) is None
    snake = {"contents": turn, "generation_config": {"response_mime_type": "application/json", "response_schema": {"type": "OBJECT"}}}
    other = {"contents": turn, "generationConfig": {"responseMimeType": "application/json", "responseSchema": {"type": "OBJECT"}}}
    assert formats.Gemini.json_mode(snake) and key(formats.Gemini, snake) == key(formats.Gemini, other)


def test_old_clicked_fixes_do_not_leak_into_another_file(tmp_path):
    from core import CLICKED, fix_files
    rows = demo_rows()[:400]
    write_csv(tmp_path / "a.csv", rows)
    (tmp_path / CLICKED).write_text(json.dumps({"system": None, "input": "an old message", "output": "fraud risk"}) + "\n")
    bundle, _, _ = build(tmp_path / "a.csv", fixes=fix_files(None, tmp_path))
    assert "fraud risk" not in bundle["tasks"][0]["model"]["labels"] and not bundle["tasks"][0]["fixed"]


@pytest.mark.parametrize("kind", [".py", pytest.param(".mjs", marks=pytest.mark.skipif(not NODE, reason="needs node"))])
def test_a_fix_in_the_code_file_is_never_overruled(tmp_path, kind):
    from export import export
    rows = demo_rows()[:400]
    write_csv(tmp_path / "a.csv", rows)
    fixed = next(r["output"] for r in rows if r["output"] != rows[0]["output"])
    write_csv(tmp_path / "f.csv", [{"input": rows[0]["input"], "output": fixed}])
    export(tmp_path / "a.csv", tmp_path / f"o{kind}", 0.95, tmp_path / "f.csv", {}, say=lambda t: None, folder=tmp_path)
    text = json.dumps(rows[0]["input"])
    if kind == ".py":
        code = f"import o\nprint({{o.sort({text}, lambda: 'other', check_every=1, on_check=lambda c: None) for _ in range(60)}}, o.sort({text}, lambda: 'other', shadow=True, on_check=lambda c: None))"
        said = subprocess.check_output([sys.executable, "-c", code], cwd=tmp_path, text=True)
    else:
        code = f"import {{sort}} from './o.mjs';const s=new Set();for(let i=0;i<60;i++)s.add(await sort({text},async()=>'other',{{checkEvery:1,onCheck:()=>{{}}}}));console.log([...s],await sort({text},async()=>'other',{{shadow:true,onCheck:()=>{{}}}}))"
        said = subprocess.check_output([NODE, "--input-type=module", "-e", code], cwd=tmp_path, text=True)
    assert fixed in said.split("}" if kind == ".py" else "]")[0] and "other" not in said.split("}" if kind == ".py" else "]")[0] and said.strip().endswith("other")


def test_damaged_excel_files_get_a_plain_message(tmp_path):
    import random
    import zipfile
    sheet = '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>' + "".join(f'<row><c t="s"><v>{i}</v></c><c t="s"><v>0</v></c></row>' for i in range(80)) + "</sheetData></worksheet>"
    whole = tmp_path / "a.xlsx"
    with zipfile.ZipFile(whole, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("xl/worksheets/sheet1.xml", sheet)
    data, order = whole.read_bytes(), random.Random(3)
    for path in [whole] + [tmp_path / "b.xlsx"] * 400:
        if path != whole:
            broken = bytearray(data)
            for _ in range(order.choice((1, 4, 30))):
                broken[order.randrange(len(broken))] = order.randrange(256)
            path.write_bytes(broken)
        with pytest.raises(SystemExit):
            read(path)


def test_the_app_shows_no_screen_before_it_knows_which(tmp_path):
    page = (Path(__file__).resolve().parents[1] / "app.html").read_text(encoding="utf-8")
    import re
    assert [m[1] for m in re.finditer(r'<section id="(s\w)"((?: class="card")?)( hidden)?>', page) if not m[3]] == ["sx"]
