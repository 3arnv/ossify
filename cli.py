import argparse
import sys
from pathlib import Path

import neural
from core import build, restore, save, shrink
from proxy import State, serve


def report(results, skipped, args):
    lines = []
    free = total = 0
    for number, result in enumerate(results, 1):
        stats, tested = result["stats"], result["tested"]
        lines.append(f"task {number}: {result['examples']:,} examples, tested on {tested:,} it had not seen")
        for tier, name in (("code", "code"), ("model", "small model"), ("llm", "big AI")):
            n, right = stats[tier]
            match = f", matched your outputs {right / n:.0%}" if n and tier != "llm" else ""
            lines.append(f"  {name:12} {n / tested:5.0%}{match}")
        if result["confused"]:
            lines.append("  most mixed up (consider merging or fixing these):")
            lines += [f"    {a} / {b}: {n}" for (a, b), n in result["confused"]]
        free += (stats["code"][0] + stats["model"][0]) / tested * result["examples"]
        total += result["examples"]
    for count, reason in skipped:
        lines.append(f"left on the big AI: {count:,} examples ({reason})")
        total += count
    share = free / total
    lines.append(f"calls kept off the big AI: {share:.0%}")
    lines.append(f"estimated saving: ${share * args.calls * args.cost:,.2f} a month at {args.calls:,} calls and ${args.cost} each (change with --calls and --cost)")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    Path("ossify_report.txt").write_text(text)
    print("saved ossify_report.txt (numbers and category names only, none of your messages)")


def choose(model):
    kind = model if model != "auto" else "neural" if neural.available() else "simple"
    if kind == "neural" and not neural.available():
        raise SystemExit("the neural model needs: pip install torch transformers")
    if kind == "simple":
        print("using the simple small model (pip install torch transformers for the better one)", file=sys.stderr)
    return kind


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
        p.add_argument("--model", choices=("auto", "neural", "simple"), default="auto")
        p.add_argument("--fixes", help="a file of corrected examples, these always win")
    sub.add_parser("shrink").add_argument("prompt")
    p = sub.add_parser("serve")
    p.add_argument("--shrink", action="store_true")
    p.add_argument("--out", default="out")
    p.add_argument("--upstream", default="https://api.openai.com/v1")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--log", default="logs.jsonl")
    p.add_argument("--learn", type=int, default=0, metavar="N", help="retrain in the background after every N new calls")
    p.add_argument("--data", help="your original examples file, kept in each retraining")
    p.add_argument("--fixes", help="a file of corrected examples, these always win")
    p.add_argument("--shadow", action="store_true", help="never answer, only report what would have been saved")
    p.add_argument("--cost", type=float, default=0.002, help="price of one big AI call, for the savings counter")
    p.add_argument("--cache", action="store_true", help="answer exact repeats of any call from memory")
    p.add_argument("--cap-output", action="store_true", help="limit big AI replies to label length on sorting tasks")
    p.add_argument("--model", choices=("auto", "neural", "simple"), default="auto")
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
        print(f"live numbers: http://127.0.0.1:{args.port}/dashboard")
        if (Path(args.out) / "model.json").is_file():
            bundle = restore(args.out)
        else:
            bundle = {"target": 0.95, "tasks": []}
            print(f"no model yet: every call goes to the big AI and is saved to {args.log}")
            print(f"after a few hundred calls run: ossify build {args.log}")
        learn = {"every": args.learn, "data": args.data, "out": args.out, "kind": choose(args.model), "fixes": args.fixes} if args.learn else None
        state = State(bundle, args.upstream, args.log, shrink=args.shrink, learn=learn, shadow=args.shadow, cost=args.cost, cache=args.cache, cap=args.cap_output)
        if args.shadow:
            print("shadow mode: the big AI answers everything, open the address above to see what would have been saved")
        serve(state, args.port).serve_forever()
        return
    kind = choose(args.model)
    bundle, results, skipped = build([args.logs] + ([args.fixes] if args.fixes else []), args.target, kind)
    report(results, skipped, args)
    if args.command == "build":
        save(bundle, args.out)
        rules = sum(len(task["rules"]) for task in bundle["tasks"])
        print(f"wrote {args.out}/rules.py ({rules} rules) and {args.out}/model.json")


if __name__ == "__main__":
    main()
