import argparse
import html
import json
import os
import signal
import socket
import sys
import threading
import urllib.parse
from pathlib import Path

import install

COMMANDS = ("scan", "build", "serve", "shrink", "prepare", "setup", "app", "demo", "export", "label", "license")
CHECK = 20


def dollars(value):
    return f"${value:,.2f}" if value >= 0.01 or not value else f"${value:.7f}".rstrip("0")


def page(results, skipped, share, args, note):
    blocks = []
    for number, result in enumerate(results, 1):
        stats, tested = result["stats"], result["tested"]
        rows = "".join(
            f"<tr><td>{name}</td><td>{stats[tier][0] / tested:.0%}</td><td>{f'{stats[tier][1] / stats[tier][0]:.0%}' if stats[tier][0] and tier != 'llm' else ''}</td></tr>"
            for tier, name in (("code", "Code rules"), ("model", "Small model"), ("llm", "Big AI")))
        mixed = "".join(f"<li>{html.escape(a)} / {html.escape(b)}: {n}</li>" for (a, b), n in result["confused"])
        rough = " That is a small test, so treat these as rough numbers." if tested < 200 else ""
        blocks.append(f"<h2>Task {number}</h2><p>{result['examples']:,} different examples, tested on {tested:,} it had not seen.{rough}</p>"
                      f"<table><tr><th>Who answered</th><th>Share</th><th>Matched your answers</th></tr>{rows}</table>"
                      + (f"<p>Categories it mixed up most:</p><ul>{mixed}</ul>" if mixed else ""))
    left = "".join(f"<p>Left on the big AI: {n:,} examples ({html.escape(reason)}).</p>" for n, reason in skipped)
    return ("<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>Ossify report</title>"
            "<style>body{font:16px/1.55 system-ui,sans-serif;max-width:40rem;margin:3rem auto;padding:0 1.2rem;color:#1b2230;background:#fff}h1{font-size:1.2rem}h2{margin-top:2.2rem;font-size:1.1rem}"
            "table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #dde1e8;padding:.5rem .5rem .5rem 0;text-align:left}td:not(:first-child),th:not(:first-child){text-align:right}"
            ".big{font-size:4rem;line-height:1;font-weight:700;color:#6f5fd6}small{color:#5a6475}</style>"
            f"<h1>Ossify report</h1><div class=big>{share:.0%}</div><p>of these calls could be answered without the big AI.</p>"
            f"<p>{html.escape(note)}</p>"
            f"{''.join(blocks)}{left}<p><small>Numbers and category names only. None of your messages are in this file.</small></p></html>")


def report(results, skipped, args):
    lines = []
    free = total = right = answered = spend = bill = 0
    priced = args.price_in is not None and args.price_out is not None
    for number, result in enumerate(results, 1):
        stats, tested = result["stats"], result["tested"]
        lines.append(f"task {number}: {result['examples']:,} different examples, tested on {tested:,} it had not seen")
        for tier, name in (("code", "code"), ("model", "small model"), ("llm", "big AI")):
            n, good = stats[tier]
            match = f", matched your answers {good / n:.0%}" if n and tier != "llm" else ""
            lines.append(f"  {name:12} {n / tested:5.0%}{match}")
            if tier != "llm":
                answered, right = answered + n, right + good
        if tested < 200:
            lines.append("  small test, so treat these as rough numbers")
        if result["confused"]:
            lines.append("  most mixed up (consider merging or fixing these):")
            lines += [f"    {a} / {b}: {n}" for (a, b), n in result["confused"]]
        kept = (stats["code"][0] + stats["model"][0]) / tested * result["examples"]
        cost = (result["sizes"][0] * args.price_in + result["sizes"][1] * args.price_out) / 4e6 if priced else args.cost
        free += kept
        spend += kept * cost
        bill += result["examples"] * cost
        total += result["examples"]
    tried = total
    for count, reason in skipped:
        lines.append(f"left on the big AI: {count:,} examples ({reason})")
        total += count
    share = free / total
    saved = spend / total * args.calls * (1 - 1 / CHECK)
    cut = spend / bill * tried / total * (1 - 1 / CHECK) if bill else 0
    basis = f"your prices of ${args.price_in:g} in and ${args.price_out:g} out per million tokens" if priced else f"{dollars(args.cost)} a call"
    note = f"Estimated saving: {cut:.0%} of what you pay for these calls, or {dollars(saved)} a month at {args.calls:,} calls and {basis}, after the 1 in {CHECK} calls it double-checks."
    if args.guess:
        note += " The call count and price are examples, not yours: set --calls, --price-in and --price-out for a real number."
    lines += [f"calls kept off the big AI: {share:.0%}", note[0].lower() + note[1:]]
    text = "\n".join(lines) + "\n"
    print(text, end="", flush=True)
    try:
        Path("ossify_report.txt").write_text(text, encoding="utf-8")
        Path("ossify_report.html").write_text(page(results, skipped, share, args, note), encoding="utf-8")
        print("saved ossify_report.txt and ossify_report.html (numbers and category names only, none of your messages)")
    except OSError as e:
        print(f"could not save the report here: {e}", file=sys.stderr)
    return {"share": share, "cut": cut, "saved": None if args.guess else saved, "matched": right / answered if answered else None, "tested": sum(r["tested"] for r in results)}


def choose(model):
    import neural
    kind = model if model != "auto" else "neural" if neural.available() else "simple"
    if kind == "neural" and not neural.available():
        raise SystemExit("this copy of Ossify has no small model engine. Get the full one from https://tryossify.com/docs.html#install")
    if kind == "simple" and model == "auto":
        print("WARNING: the small model could not start on this computer, so a simpler one is used that answers fewer calls. Please email hello@tryossify.com" if install.frozen() else "using the simple small model, which answers fewer calls", file=sys.stderr)
    return kind


def share_of(text):
    value = float(text)
    value = value / 100 if value > 1 else value
    if not 0.5 <= value < 1:
        raise argparse.ArgumentTypeError("use a number between 0.5 and 0.99")
    return value


def money(text):
    value = float(text)
    if not 0 <= value < float("inf"):
        raise argparse.ArgumentTypeError("use a number of 0 or more")
    return value


def whole(least):
    def check(text):
        if int(text) < least:
            raise argparse.ArgumentTypeError(f"use a whole number of {least} or more")
        return int(text)
    return check


def address(text):
    url = urllib.parse.urlsplit(text)
    if url.scheme not in ("http", "https") or not url.netloc:
        raise argparse.ArgumentTypeError("use a full address such as https://openrouter.ai/api/v1")
    return text


def options():
    from core import VERSION
    parser = argparse.ArgumentParser(prog="ossify", description="Answers repeat AI calls on your own computer. Run it with nothing after it to open it in your browser.")
    parser.add_argument("--version", action="version", version=f"ossify {VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("app", help="open Ossify in your browser")
    p = sub.add_parser("setup", help="download the base model now, so training later needs no internet")
    p.add_argument("--all", action="store_true", help="also get the one for other languages")
    p = sub.add_parser("license", help="show the license")
    p.add_argument("--third-party", action="store_true", help="show the licenses of the parts made by others")
    p.add_argument("--agree", action="store_true", help="accept the license without opening the app, for servers and scripts")
    sub.add_parser("demo", help="write a file of made-up tickets to try it with")
    for name in ("scan", "build"):
        p = sub.add_parser(name, help="learn from your past calls and report what could be saved" if name == "scan" else "the same as scan")
        p.add_argument("logs", metavar="FILE", help="your past messages and answers: CSV, Excel or JSON")
        p.add_argument("--target", type=share_of, default=0.95, help="how often it must match your AI, default 0.95")
        p.add_argument("--calls", type=whole(1), help="your AI calls a month, for the savings estimate")
        p.add_argument("--cost", type=money, help="price of one AI call in dollars")
        p.add_argument("--price-in", type=money, help="your AI provider's price per million input tokens")
        p.add_argument("--price-out", type=money, help="your AI provider's price per million output tokens")
        p.add_argument("--out", default="out", help="folder to save the trained model in")
        p.add_argument("--model", choices=("auto", "neural", "simple"), default="auto")
        p.add_argument("--fixes", help="a file of corrected examples, these always win")
        p.add_argument("--input-col", help="the column holding the message, if it is not found by itself")
        p.add_argument("--output-col", help="the column holding the AI's answer")
    p = sub.add_parser("export", help="turn your examples into one code file for your app, no server needed")
    p.add_argument("source", nargs="?", help="your examples (default: the ones from your last scan)")
    p.add_argument("--file", default="ossify.js", help="the file to write: .js, .mjs, .cjs, .ts or .py")
    p.add_argument("--target", type=share_of, default=0.95, help="how often it must match your AI, default 0.95")
    p.add_argument("--quick", action="store_true", help="skip the lessons from the better model: done in seconds, answers fewer calls")
    p.add_argument("--fixes", help="a file of corrected examples, these always win")
    p.add_argument("--input-col", help="the column holding the message, if it is not found by itself")
    p.add_argument("--output-col", help="the column holding the AI's answer")
    p = sub.add_parser("label", help="ask your AI to answer a list of messages, to make examples")
    p.add_argument("source", help="a text file with one message per line, or a CSV or Excel file")
    p.add_argument("--prompt", required=True, help="the instructions your app sends, as text or a file")
    p.add_argument("--model", required=True, help="the AI model your app uses")
    p.add_argument("--out", default="labeled.csv")
    p.add_argument("--input-col", help="the column holding the message")
    p.add_argument("--upstream", type=address, help="your AI provider's address, if it is not OpenAI or Claude")
    sub.add_parser("shrink", help="shorten a prompt").add_argument("prompt")
    p = sub.add_parser("prepare", help="turn your logs or export into a CSV ossify can learn from")
    p.add_argument("source", help="the file to check and convert, it is never changed")
    p.add_argument("--out", default="tickets.csv")
    p.add_argument("--input-col", help="the column or field holding the message")
    p.add_argument("--output-col", help="the column or field holding the AI's answer")
    p.add_argument("--system", help="the instructions your app sends with these calls, as text or a file")
    p = sub.add_parser("serve", help="sit between your app and your AI provider")
    p.add_argument("--shadow", action="store_true", help="never answer, only report what would have been saved")
    p.add_argument("--port", type=whole(1), default=8787, help="the port to listen on, default 8787")
    p.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 so apps on other machines can reach it")
    p.add_argument("--key", default=os.environ.get("OSSIFY_KEY"), help="a password callers must send in the X-Ossify-Key header (or set OSSIFY_KEY)")
    p.add_argument("--upstream", type=address, help="your AI provider's address (default: OpenAI, Anthropic for Claude calls, Google for Gemini calls)")
    p.add_argument("--out", default="out", help="folder holding the trained model")
    p.add_argument("--log", default="logs.jsonl", help="where calls answered by the big AI are saved")
    p.add_argument("--no-log", action="store_true", help="do not save any messages")
    p.add_argument("--no-hide", action="store_true", help="save emails, phone, card and ID numbers as they are, instead of blanking them out")
    p.add_argument("--alert", type=address, default=os.environ.get("OSSIFY_ALERT") or None, metavar="URL", help="a Slack, Discord or other web address to message when a task switches off or back on (or set OSSIFY_ALERT)")
    p.add_argument("--check-every", type=whole(2), default=CHECK, metavar="N", help="double-check 1 in N local answers with the big AI, default 20")
    p.add_argument("--learn", type=whole(1), default=0, metavar="N", help="retrain in the background after every N new calls")
    p.add_argument("--data", help="more examples to use in each retraining")
    p.add_argument("--fixes", help="a file of corrected examples, these always win")
    p.add_argument("--cost", type=money, default=0.002, help="price of one big AI call, for the savings counter")
    p.add_argument("--price-in", type=money, help="your AI provider's price per million input tokens, to measure real savings")
    p.add_argument("--price-out", type=money, help="your AI provider's price per million output tokens")
    p.add_argument("--cache", action="store_true", help="answer exact repeats of any call from memory for a day")
    p.add_argument("--cap-output", action="store_true", help="limit big AI replies to label length on sorting tasks")
    p.add_argument("--shrink", action="store_true", help="remove filler from system prompts")
    p.add_argument("--model", choices=("auto", "neural", "simple"), default="auto")
    return parser


def lan():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return "<this machine's address>"


def run(args):
    from core import CLICKED, restore
    from proxy import State, serve
    if (args.price_in is None) != (args.price_out is None):
        raise SystemExit("--price-in and --price-out go together")
    if args.no_log and args.learn:
        raise SystemExit("--learn needs the saved calls, so it cannot be used with --no-log")
    if args.key and len(args.key) < 16:
        raise SystemExit("the key is too short, use at least 16 characters")
    model = Path(args.out) / "model.json"
    bundle = {"target": 0.95, "tasks": []}
    if model.is_file():
        try:
            bundle = restore(args.out)
        except (ImportError, SystemExit, Exception) as e:
            why = "it needs the small model engine, which this copy of Ossify does not have" if isinstance(e, ImportError) else e
            print(f"WARNING: your trained model could not be loaded, so every call goes to the big AI. {why}", file=sys.stderr)
    log = None if args.no_log else args.log
    learn = {"every": args.learn, "data": args.data, "out": args.out, "kind": choose(args.model), "fixes": args.fixes} if args.learn else None
    state = State(bundle, args.upstream, log, args.check_every, shrink=args.shrink, learn=learn, shadow=args.shadow, cost=args.cost, cache=args.cache, cap=args.cap_output,
                  price=(args.price_in, args.price_out) if args.price_in is not None else None, stats=Path(args.out) / ("shadow.json" if args.shadow else "stats.json"), key=args.key,
                  alert=args.alert, hiding=not args.no_hide, fixes=Path(args.out) / CLICKED)
    try:
        server = serve(state, args.port, args.host)
    except OSError as e:
        raise SystemExit(f"could not start on port {args.port}: {e.strerror}. If something else is using it, pick another with --port")
    where = "127.0.0.1" if args.host in ("127.0.0.1", "localhost") else lan() if args.host == "0.0.0.0" else args.host
    print(f"point your app at http://{where}:{args.port}/v1  (for Claude's own library, leave off the /v1)")
    print(f"live numbers: http://{where}:{args.port}/dashboard")
    if args.key:
        print("callers must send your key in the X-Ossify-Key header. For the live numbers, add # and your key to the end of that address")
    elif where != "127.0.0.1":
        print("open to other machines with no key: keep this port inside your private network, or set one with --key", file=sys.stderr)
    if not bundle["tasks"]:
        print("no model yet: every call goes to the big AI" + (f" and is saved to {log}. After a few hundred calls run: ossify {log}" if log else ""))
    if args.shadow:
        print("shadow mode: the big AI answers everything, open the live numbers to see what would have been saved")
    print("press Ctrl+C to stop", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.keep(True)
        server.server_close()


def learn(args):
    from core import build, fix_files, save, swap
    args.guess = args.calls is None or (args.cost is None and args.price_in is None)
    args.calls = args.calls or 100000
    args.cost = 0.002 if args.cost is None else args.cost
    if (args.price_in is None) != (args.price_out is None):
        raise SystemExit("--price-in and --price-out go together")
    try:
        if not Path(args.out).is_dir():
            Path(args.out).mkdir(parents=True, mode=0o700)
        (Path(args.out) / "writable").touch()
        (Path(args.out) / "writable").unlink()
    except OSError as e:
        raise SystemExit(f"cannot write to the folder {args.out}: {e.strerror}")
    kind = choose(args.model)
    bundle, results, skipped = build(args.logs, args.target, kind, fix_files(args.fixes, args.out), {"input_col": args.input_col, "output_col": args.output_col})
    save(bundle, args.out)
    summary = report(results, skipped, args)
    swap(Path(args.out) / "summary.json", json.dumps(summary))
    print(f"saved the trained model in {args.out}/ (it holds your examples, so keep it private)")
    print("next, try it with no risk: ossify serve --shadow" + (f" --out {args.out}" if args.out != "out" else ""))
    print("or get one code file for your app, no server needed: ossify export" + (f" {args.out}/examples.jsonl" if args.out != "out" else ""))


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace", **({} if stream.isatty() else {"encoding": "utf-8"}))
    install.trust()
    argv = sys.argv[1:] or ["app"]
    if argv[0] not in COMMANDS and argv[0] not in ("-h", "--help", "--version"):
        argv = ["scan", *argv]
    args = options().parse_args(argv)
    try:
        if args.command == "license":
            from pages import page as text
            if args.agree:
                install.agree()
                return print(f"accepted license {install.LICENSE}. Read it any time with: ossify license")
            return print(text("THIRD_PARTY.txt" if args.third_party else "LICENSE.txt").decode())
        if args.command != "app" and not install.agreed():
            print(f"by using Ossify you agree to its license: {install.LICENSE_URL}  (or run: ossify license)", file=sys.stderr)
            try:
                install.agree()
            except OSError:
                pass
        if args.command == "app":
            import app
            app.main()
        elif args.command == "setup":
            install.install(args.all)
        elif args.command == "demo":
            from demo_data import rows
            Path("demo.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows()), encoding="utf-8")
            print("wrote 1,500 made-up tickets to demo.jsonl\nnext: ossify demo.jsonl")
        elif args.command == "shrink":
            from core import shrink
            from data import text_of
            if not Path(args.prompt).is_file():
                raise SystemExit(f"cannot find the file {args.prompt}")
            before = text_of(Path(args.prompt))
            after = shrink(before)
            print(after)
            print(f"{len(before)} -> {len(after)} characters ({1 - len(after) / len(before) if before else 0:.0%} shorter)", file=sys.stderr)
        elif args.command == "export":
            from core import fix_files
            from export import KINDS, export
            source = args.source or Path("out") / "examples.jsonl"
            if not args.source and not source.is_file():
                raise SystemExit("name the file with your examples: ossify export tickets.csv")
            if Path(args.file).suffix not in KINDS:
                raise SystemExit("--file must end in " + ", ".join(KINDS))
            import neural
            kind = "taught" if not args.quick and neural.available() else "simple"
            if kind == "simple" and not args.quick:
                print("making the simple version, which answers fewer calls", file=sys.stderr)
            export(source, args.file, args.target, fix_files(args.fixes, Path(source).parent), {"input_col": args.input_col, "output_col": args.output_col}, kind=kind, folder=Path(source).parent)
        elif args.command == "label":
            from label import label
            label(args)
        elif args.command == "prepare":
            from data import prepare
            prepare(args)
        elif args.command == "serve":
            run(args)
        else:
            learn(args)
    except KeyboardInterrupt:
        print("\nstopped", file=sys.stderr)
        raise SystemExit(130)
    except Exception as e:
        if not install.frozen():
            raise
        import traceback
        where = install.HOME / "error.txt"
        try:
            where.write_text(f"ossify {options().format_usage()}{sys.platform}\n{traceback.format_exc()}", encoding="utf-8")
            told = f" and attach {where}"
        except OSError:
            told = ""
        raise SystemExit(f"Ossify hit a problem it did not expect: {type(e).__name__}: {e}\nPlease email hello@tryossify.com{told}")


if __name__ == "__main__":
    main()
