import base64
import json
from collections import Counter
from pathlib import Path

from core import VERSION, affix_of, answer, build_groups, features, learn_rules, pick_threshold, split, strip, train_model, unfit

LEVELS = 127


def lean(train, least=2):
    seen = Counter(g for x, _ in train for g in features(x))
    return {g for g, n in seen.items() if n >= least}


def squeeze(model, keep):
    top = max((abs(w) for row in model["weights"].values() for w in row), default=1) or 1
    size = top / LEVELS
    return {"labels": model["labels"], "size": size, "weights": {g: [round(w / size) * size for w in row] for g, row in model["weights"].items() if g in keep}}


def scrambled(text):
    a, b = 0xDEADBEEF, 0x41C6CE57
    for unit in memoryview(text.encode("utf-16-le")).cast("H"):
        a = ((a ^ unit) * 2654435761) & 0xFFFFFFFF
        b = ((b ^ unit) * 1597334677) & 0xFFFFFFFF
    a = (((a ^ (a >> 16)) * 2246822507) ^ ((b ^ (b >> 13)) * 3266489909)) & 0xFFFFFFFF
    b = (((b ^ (b >> 16)) * 2246822507) ^ ((a ^ (a >> 13)) * 3266489909)) & 0xFFFFFFFF
    return f"{b:08x}{a:08x}"


def compact(rows, target, fixed):
    affix = affix_of(rows)
    inner = [(strip(affix, x), y) for x, y in rows] if affix else rows
    train, check, _ = split(inner)
    test = split(rows)[2]
    keep = lean(train)
    model = squeeze(train_model(train), keep)
    task = {"rules": learn_rules(train, check, target), "model": model, "affix": affix, "fixed": {}}
    rest = [(x, y) for x, y in check if answer({**task, "threshold": None}, x)[0] is None]
    task["threshold"] = pick_threshold(model, rest, target)
    given = [(answer(task, x)[0], y) for x, y in test]
    mine = [(a, y) for a, y in given if a is not None]
    task["fixed"] = fixed
    return task, {"tested": len(test), "share": len(mine) / len(test), "matched": sum(a == y for a, y in mine) / len(mine) if mine else None}


def pack(task):
    model = task["model"]
    names = list(model["weights"])
    raw = bytes(round(w / model["size"]) & 0xFF for g in names for w in model["weights"][g])
    return {"labels": model["labels"], "size": model["size"], "cut": task["threshold"], "affix": task["affix"], "rules": task["rules"],
            "fixed": {scrambled(x): y for x, y in task["fixed"].items()}, "names": "\n".join(names), "weights": base64.b64encode(raw).decode()}


CODE = r'''const tasks: any[] = DATA;

const words = (text: string): string[] => text.normalize("NFKC").replace(/\u2019/g, "'").toLowerCase().match(/[\p{L}\p{N}_']+/gu) ?? [];

function pairs(list: string[]): string[] {
  return list.concat(list.slice(1).map((word, i) => list[i] + " " + word));
}

function scrambled(text: string): string {
  let a = 0xdeadbeef, b = 0x41c6ce57;
  for (let i = 0; i < text.length; i++) {
    a = Math.imul(a ^ text.charCodeAt(i), 2654435761);
    b = Math.imul(b ^ text.charCodeAt(i), 1597334677);
  }
  a = Math.imul(a ^ (a >>> 16), 2246822507) ^ Math.imul(b ^ (b >>> 13), 3266489909);
  b = Math.imul(b ^ (b >>> 16), 2246822507) ^ Math.imul(a ^ (a >>> 13), 3266489909);
  return [b, a].map((n) => (n >>> 0).toString(16).padStart(8, "0")).join("");
}

function load(task: any) {
  if (task.rows) return task;
  const raw = atob(task.weights);
  task.table = Int8Array.from(raw, (c) => c.charCodeAt(0));
  task.rows = new Map(task.names.split("\n").map((name: string, i: number) => [name, i]));
  task.phrases = new Map(task.rules);
  return task;
}

/** Returns the answer, or null when the big AI should decide. */
export function answer(message: string, number = 1, coverage = 0.8): string | null {
  const task = load(tasks[number - 1]);
  let list = words(message);
  const fixed = task.fixed[scrambled(list.join(" "))];
  if (fixed !== undefined) return fixed;
  if (task.affix) {
    const [start, end] = task.affix;
    const inside = list.length > start.length + end.length && start.every((w: string, i: number) => list[i] === w) &&
      end.every((w: string, i: number) => list[list.length - end.length + i] === w);
    if (!inside) return null;
    list = list.slice(start.length, list.length - end.length);
  }
  if (!list.length || list.filter((w) => task.rows.has(w)).length / list.length < coverage) return null;
  const found = pairs(list);
  const ruled = new Set<string>(found.filter((p) => task.phrases.has(p)).map((p) => task.phrases.get(p)));
  if (ruled.size === 1) return [...ruled][0];
  if (task.cut === null) return null;
  const parts = new Set(found);
  for (const word of list) {
    const letters = Array.from(`<${word}>`);
    for (let i = 0; i + 4 <= letters.length; i++) parts.add("#" + letters.slice(i, i + 4).join(""));
  }
  const wide = task.labels.length, scores = new Array(wide).fill(0);
  for (const part of parts) {
    const row = task.rows.get(part);
    if (row !== undefined) for (let i = 0; i < wide; i++) scores[i] += task.table[row * wide + i];
  }
  const scale = task.size / Math.sqrt(parts.size), top = Math.max(...scores);
  const sure = 1 / scores.reduce((sum, s) => sum + Math.exp((s - top) * scale), 0);
  return sure >= task.cut ? task.labels[scores.indexOf(top)] : null;
}

const plain = (text: string) => text.trim().replace(/^[*`"'\s]+|[*`"'\s.!]+$/g, "").toLowerCase();

const recent: any[] = [];
let paused = false;

export interface Options {
  task?: number;
  shadow?: boolean;
  checkEvery?: number;
  coverage?: number;
  guard?: boolean;
  onCheck?: (check: { same: boolean; ossify: string; ai: string }) => void;
  onAI?: (message: string, ai: string) => void;
}

/** Answers here when sure, otherwise calls your AI. In shadow mode your AI always answers. */
export async function sort(message: string, askAI: () => Promise<string>, options: Options = {}): Promise<string> {
  const { task = 1, shadow = false, checkEvery = 20, coverage = 0.8, guard = true, onCheck = (c) => console.log(`ossify ${c.same ? "match" : "MISMATCH"}: ${c.ossify} / ${c.ai}`), onAI = () => {} } = options;
  let mine: string | null = null;
  try {
    mine = answer(message, task, coverage);
  } catch (e) {
    console.error("ossify failed, using the big AI", e);
  }
  const ask = async () => {
    const ai = await askAI();
    try {
      onAI(message, ai);
    } catch (e) {
      console.error("ossify onAI failed", e);
    }
    return ai;
  };
  if (mine === null) return ask();
  const watching = shadow || (guard && paused);
  if (!watching && Math.random() * checkEvery >= 1) return mine;
  let ai: string;
  try {
    ai = await ask();
  } catch (e) {
    if (watching) throw e;
    return mine;
  }
  const same = plain(ai) === plain(mine);
  if (guard) {
    recent.push(same);
    if (recent.length > 10) recent.shift();
    const wrong = recent.filter((x) => !x).length;
    if (!paused && recent.length >= 5 && wrong >= 3) {
      paused = true;
      console.warn("ossify paused: too many answers differed from your AI. Your AI answers everything until it matches again.");
    } else if (paused && recent.length >= 10 && wrong <= 1) {
      paused = false;
      console.warn("ossify resumed: it matches your AI again.");
    }
  }
  onCheck({ same, ossify: mine, ai });
  return ai;
}
'''


def untyped(code):
    import re
    code = re.sub(r"export interface Options \{.*?\n\}\n\n", "", code, flags=re.S)
    for old, new in ((": any[]", ""), (": Promise<string>", ""), (": () => Promise<string>", ""), (": Options", ""), ("<string>", ""), (": string[]", ""), (": string | null", ""),
                     (": string", ""), (": number", ""), (": any", "")):
        code = code.replace(old, new)
    return code


def export(source, out, target, fixes, columns, say=print):
    groups, fixed, _ = build_groups([source], fixes, columns)
    done, left = [], 0
    for system, rows in groups:
        reason = unfit(rows)
        if reason:
            left += len(rows)
            say(f"skipped {len(rows):,} examples: {reason}")
            continue
        task, result = compact(rows, target, fixed.get(system, {}))
        name = " ".join((system or "(no instructions)").split())
        say(f"task {len(done) + 1}: {len(rows):,} different examples, tested on {result['tested']:,} it had not seen  [{name[:60]}]")
        if result["matched"] is None:
            say("  it was never sure enough to answer. More examples may fix that")
        else:
            say(f"  answers {result['share']:.0%} of calls by itself, matched your AI {result['matched']:.0%} of the time" + ("  (small test, treat as rough)" if result["tested"] < 200 else ""))
        done.append(pack(task))
    if not done:
        raise SystemExit("nothing to export")
    code = CODE if str(out).endswith(".ts") else untyped(CODE)
    text = f"// Made by Ossify {VERSION}. Do not edit by hand: run export again.\n" + code.replace("DATA", json.dumps(done, ensure_ascii=True, separators=(",", ":")), 1)
    Path(out).write_text(text, encoding="utf-8")
    say(f"wrote {out} ({len(text.encode()) / 1024:,.0f} KB). It needs no server, no install and no internet")
    say("it holds single words and short phrases from your examples, but no whole messages")
    return done
