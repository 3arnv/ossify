import base64
import inspect
import json
import re
from pathlib import Path

from core import ALONE, KNOWN, VERSION, build_groups, canon, failing, features, grams, learn, norm, restore, sort_of, strip, swap, unfit
from pages import page

KINDS = (".js", ".mjs", ".cjs", ".ts", ".py")
TYPES = re.compile(r"(?<=[\w)?])\??: (?:\(\) => Promise<string>|\(\) => any|Promise<string>|string \| null|string\[\]|any\[\]|Options|string|number|boolean|any)(?=[ ,;)={]|$)", re.M)


def scrambled(text):
    a, b = 0xDEADBEEF, 0x41C6CE57
    for unit in memoryview(text.encode("utf-16-le", "surrogatepass")).cast("H"):
        a = ((a ^ unit) * 2654435761) & 0xFFFFFFFF
        b = ((b ^ unit) * 1597334677) & 0xFFFFFFFF
    a = (((a ^ (a >> 16)) * 2246822507) ^ ((b ^ (b >> 13)) * 3266489909)) & 0xFFFFFFFF
    b = (((b ^ (b >> 16)) * 2246822507) ^ ((a ^ (a >> 13)) * 3266489909)) & 0xFFFFFFFF
    return f"{b:08x}{a:08x}"


def pack(task, target):
    model = task["model"]
    raw = bytes(w & 0xFF for row in model["weights"].values() for w in row)
    return {"labels": model["labels"], "size": model["size"], "low": model["low"], "cut": task["threshold"], "target": target, "affix": task["affix"], "rules": task["rules"],
            "fixed": {scrambled(x): y for x, y in task["fixed"].items()}, "names": "\n".join(model["weights"]), "weights": base64.b64encode(raw).decode()}


def fill(code, **parts):
    return re.sub(r"\b(DATA|KNOWN|ALONE|SHARE|RANGES|COMMON)\b", lambda m: parts.get(m[1], m[1]), code)


def written(out, data):
    kind, shape = Path(out).suffix, json.dumps(data, ensure_ascii=True, separators=(",", ":"))
    top = f"Made by Ossify {VERSION}. Do not edit by hand: run export again."
    if kind == ".py":
        common = "\n\n\n".join(inspect.getsource(f).strip() for f in (sort_of, norm, canon, grams, features, strip, failing, scrambled))
        return f"# {top}\n" + fill(page("inline.txt").decode(), COMMON=common, SHARE=str(KNOWN), RANGES=repr(ALONE), DATA=repr(shape))
    code = page("inline.ts").decode()
    if kind != ".ts":
        code = TYPES.sub("", re.sub(r"export interface Options \{.*?\n\}\n\n", "", code, flags=re.S))
    if kind == ".cjs":
        code = re.sub(r"^export ", "", code, flags=re.M) + "\nmodule.exports = { answer, sort };\n"
    return f"// {top}\n" + fill(code, ALONE="".join(f"\\u{{{a:x}}}-\\u{{{b:x}}}" for a, b in ALONE), KNOWN=str(KNOWN), DATA=shape)


def teachers(folder):
    try:
        return [task for task in restore(folder)["tasks"] if "_net" in task["model"]]
    except (SystemExit, OSError, KeyError):
        return []


def export(source, out, target, fixes, columns, say=print, kind="simple", folder="out"):
    ready = teachers(folder) if kind == "taught" else []
    groups, fixed, _ = build_groups([source], fixes, columns)
    done = []
    for number, (system, rows) in enumerate(groups):
        reason = unfit(rows)
        if reason:
            say(f"skipped {len(rows):,} examples: {reason}")
            continue
        say(f"{100 * number // len(groups)}% learning from {len(rows):,} different examples")
        task, result = learn(system, rows, target, kind, fixed.get(system), ready)
        (rules, a), (model, b), _ = result["stats"].values()
        name = " ".join((system or "(no instructions)").split())
        say(f"task {len(done) + 1}: tested on {result['tested']:,} examples it had not seen  [{name[:60]}]")
        if not rules + model:
            say("  it was never sure enough to answer. More examples may fix that")
        else:
            say(f"  answers {task['share']:.0%} of calls by itself, matched your AI {(a + b) / (rules + model):.0%} of the time" + ("  (small test, treat as rough)" if result["tested"] < 200 else ""))
        done.append(pack(task, target))
    if not done:
        raise SystemExit("nothing to export")
    text = written(out, done)
    swap(Path(out), text)
    say(f"wrote {out} ({len(text.encode()) / 1024:,.0f} KB). It needs no server, no install and no internet")
    say("it holds single words and short phrases from your examples, but no whole messages")
    return done
