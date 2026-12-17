import argparse
import sys
from pathlib import Path

from core import build, restore, save, shrink
from proxy import State, serve


def report(stats, total, args):
    free = stats["code"][0] + stats["model"][0]
    lines = [f"tested on {total} examples it had not seen"]
    for tier, name in (("code", "code"), ("model", "small model"), ("llm", "big AI")):
        n, right = stats[tier]
        match = f", matched your outputs {right / n:.0%}" if n and tier != "llm" else ""
        lines.append(f"  {name:12} {n / total:5.0%}{match}")
    saved = free / total * args.calls * args.cost
    lines.append(f"calls kept off the big AI: {free / total:.0%}")
    lines.append(f"estimated saving: ${saved:,.2f} a month at {args.calls:,} calls and ${args.cost} each (change with --calls and --cost)")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    Path("ossify_report.txt").write_text(text)
    print("saved ossify_report.txt (numbers only, none of your messages)")


def main():
    parser = argparse.ArgumentParser(prog="ossify")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("scan", "build"):
        p = sub.add_parser(name)
        p.add_argument("logs")
        p.add_argument("--target", type=float, default=0.95)
        p.add_argument("--calls", type=int, default=100000)
        p.add_argument("--cost", type=float, default=0.002)
        p.add_argument("--out", default="out")
    sub.add_parser("shrink").add_argument("prompt")
    p = sub.add_parser("serve")
    p.add_argument("--shrink", action="store_true")
    p.add_argument("--out", default="out")
    p.add_argument("--upstream", default="https://api.openai.com/v1")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--log", default="logs.jsonl")
    argv = sys.argv[1:]
    if argv and argv[0] not in ("scan", "build", "serve", "shrink", "-h", "--help"):
        argv = ["scan", *argv]
    args = parser.parse_args(argv)
    if args.command == "shrink":
        before = Path(args.prompt).read_text(encoding="utf-8-sig")
        after = shrink(before)
        print(after)
        saved = 1 - len(after) / len(before) if before else 0
        print(f"{len(before)} -> {len(after)} characters ({saved:.0%} shorter)", file=sys.stderr)
        return
    if args.command == "serve":
        print(f"point your app at http://127.0.0.1:{args.port}/v1")
        serve(State(restore(args.out), args.upstream, args.log, shrink=args.shrink), args.port).serve_forever()
    bundle, stats, total = build(args.logs, args.target)
    report(stats, total, args)
    if args.command == "build":
        save(bundle, args.out)
        print(f"wrote {args.out}/rules.py ({len(bundle['rules'])} rules) and {args.out}/model.json")


if __name__ == "__main__":
    main()
