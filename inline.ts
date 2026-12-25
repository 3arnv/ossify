const tasks: any[] = DATA;

const words = (text: string): string[] => text.normalize("NFKC").replace(/\u2019/g, "'").toLowerCase()
  .replace(/(?=[\p{L}\p{N}])[ALONE]\p{M}*/gu, " $& ").match(/[\p{L}\p{N}\p{M}_']+/gu) ?? [];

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

function load(number: number) {
  const task = tasks[number - 1];
  if (!task) throw new Error(`there is no task ${number} in this file, it has ${tasks.length}`);
  if (task.rows) return task;
  task.table = Int8Array.from(atob(task.weights), (c) => c.charCodeAt(0));
  task.phrases = new Map(task.rules);
  task.recent = [];
  task.paused = false;
  task.rows = new Map(task.names.split("\n").map((name: string, i: number) => [name, i]));
  return task;
}

function pinned(message: string, number: number): boolean {
  return load(number).fixed[scrambled(words(message).join(" "))] !== undefined;
}

/** Returns the answer, or null when the big AI should decide. */
export function answer(message: string, number = 1, coverage = KNOWN): string | null {
  const task = load(number);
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
  const spoken = list.filter((w) => !/[0-9]/.test(w));
  if (!spoken.length || spoken.filter((w) => task.rows.has(w)).length / spoken.length < coverage) return null;
  const found = pairs(list), parts = new Set(found);
  for (const word of list) {
    const letters = Array.from(`<${word}>`);
    for (let i = 0; i + 4 <= letters.length; i++) parts.add("#" + letters.slice(i, i + 4).join(""));
  }
  const wide = task.labels.length, scores = new Array(wide).fill(0), scale = task.size / Math.sqrt(parts.size);
  for (const part of parts) {
    const row = task.rows.get(part);
    if (row !== undefined) for (let i = 0; i < wide; i++) scores[i] += task.table[row * wide + i];
  }
  let best = 0;
  for (let i = 1; i < wide; i++) if (scores[i] > scores[best]) best = i;
  if (scores[best] * scale < task.low) return null;
  const label = task.labels[best];
  const ruled = new Set(found.filter((p) => task.phrases.has(p)).map((p) => task.phrases.get(p)));
  if (ruled.size === 1 && ruled.has(label)) return label;
  if (task.cut === null) return null;
  const sure = 1 / scores.reduce((sum, s) => sum + Math.exp((s - scores[best]) * scale), 0);
  return sure >= task.cut ? label : null;
}

function plain(text: string): string {
  text = text.trim();
  if (/^[{[]/.test(text)) {
    try {
      const tidy = (v: any): any => Array.isArray(v) ? v.map(tidy) : v && typeof v === "object" ? Object.fromEntries(Object.keys(v).sort().map((k) => [k, tidy(v[k])])) : v;
      return JSON.stringify(tidy(JSON.parse(text)));
    } catch {}
  }
  return text.replace(/^[*`"'\s]+|[*`"'\s.!]+$/g, "").replace(/\s+/g, " ").toLowerCase();
}

function judge(task: any, same: boolean) {
  task.recent.push(same);
  if (task.recent.length > 100) task.recent.shift();
  if (task.paused) {
    const last = task.recent.slice(-50);
    if (last.length === 50 && last.filter(Boolean).length / 50 >= task.target) {
      task.paused = false;
      task.recent = [];
      console.warn("ossify: a task matches your AI again, so it is answering again");
    }
    return;
  }
  const n = task.recent.length, wrong = task.recent.filter((x: boolean) => !x).length;
  if (n < 5 || wrong < 3) return;
  let fine = 0, chance = Math.pow(task.target, n);
  for (let k = 0; k < wrong; k++) {
    fine += chance;
    chance *= ((n - k) / (k + 1)) * ((1 - task.target) / task.target);
  }
  if (1 - fine < 0.001) {
    task.paused = true;
    task.recent = [];
    console.warn("ossify: a task stopped matching your AI, so your AI answers it until they match again");
  }
}

async function quietly(run: () => any) {
  try {
    await run();
  } catch (e) {
    console.error("ossify: your onCheck or onAI function failed", e);
  }
}

export interface Options {
  task?: number;
  shadow?: boolean;
  checkEvery?: number;
  coverage?: number;
  guard?: boolean;
  onCheck?: (check: { same: boolean; ossify: string; ai: string; message: string; task: number }) => any;
  onAI?: (message: string, ai: string) => any;
}

/** Answers here when sure, otherwise calls your AI. In shadow mode your AI always answers. */
export async function sort(message: string, askAI: () => Promise<string>, options: Options = {}): Promise<string> {
  const { task = 1, shadow = false, checkEvery = 20, coverage = KNOWN, guard = true, onAI } = options;
  const onCheck = options.onCheck ?? ((c) => console.log(`ossify ${c.same ? "match" : "MISMATCH"}: ${c.ossify} / ${c.ai}`));
  let mine: string | null = null, watching = shadow, sure = false;
  try {
    mine = answer(message, task, coverage);
    sure = pinned(message, task);
    watching = shadow || (guard && !sure && load(task).paused);
  } catch (e) {
    console.error("ossify failed, using the big AI", e);
  }
  if (mine !== null && !watching && (sure || Math.random() * checkEvery >= 1)) return mine;
  let ai: string;
  try {
    ai = await askAI();
  } catch (e) {
    if (mine === null || watching) throw e;
    return mine;
  }
  if (onAI) quietly(() => onAI(message, ai));
  if (mine === null || typeof ai !== "string") return ai;
  const same = plain(ai) === plain(mine), ossify = mine;
  if (guard && !sure) judge(load(task), same);
  quietly(() => onCheck({ same, ossify, ai, message, task }));
  return ai;
}
