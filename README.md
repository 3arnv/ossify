# Ossify

Answers the repeat AI calls that sort text into categories on your own computer: code rules first, a small model second, the big AI last.

## Start

You need Python 3.9 or newer. Download `ossify.pyz` from [tryossify.com](https://tryossify.com), then:

```
python3 ossify.pyz
```

On Windows type `py ossify.pyz`. It opens in your browser. Pick a file, scan it, read the report, and start shadow mode, all without typing another command. It offers to install the better small model the first time (a few hundred MB, once).

Everything below does the same from the terminal, for servers.

## Scan your data

```
python3 ossify.pyz setup
python3 ossify.pyz tickets.csv
```

`setup` installs the better model into its own folder (`~/.ossify`), so it does not touch your other Python programs. Without it a much weaker model is used. The first scan also downloads an open-source base model (BAAI/bge-small-en-v1.5, MIT license, about 130 MB) from Hugging Face. Without a graphics chip, training takes about 10 minutes for 10,000 examples.

It reads CSV, Excel (.xlsx) and JSON: saved OpenAI or Claude calls, fine-tuning files, or any table with a message and an answer. If it cannot tell which columns to use, add `--input-col "Ticket Body" --output-col Category`.

You get `ossify_report.html` and `ossify_report.txt`. They hold only numbers and category names. The trained model is saved in `out/`, which also holds your examples, so keep that folder private.

For a savings number that is really yours, add your volume and prices: `--calls 500000 --price-in 0.15 --price-out 0.60` (dollars per million tokens).

## Try it on live calls with no risk

```
python3 ossify.pyz serve --shadow
```

Send your app's AI calls to it by changing one setting:

| You use | Change |
| --- | --- |
| OpenAI library, any language | `OPENAI_BASE_URL=http://127.0.0.1:8787/v1` |
| Claude library | `ANTHROPIC_BASE_URL=http://127.0.0.1:8787` |
| Another OpenAI-style provider | the OpenAI setting, plus `serve --upstream https://openrouter.ai/api/v1` |

The big AI still answers every call. Open `http://127.0.0.1:8787/dashboard` to see how often Ossify would have answered, how often it matched, and what that would have saved. When you like the numbers, start it again without `--shadow`.

If your app runs on another machine or in a container, add `--host 0.0.0.0` and use this machine's address. Keep the port inside your private network.

If calls must reach it over the internet, for example from Supabase or Vercel functions, set a long random password in `OSSIFY_KEY`, put HTTPS in front of it, and have your app send it in an `X-Ossify-Key` header. Ossify removes that header before passing a call on.

## What it does with each call

- A call it knows and is sure about is answered here. The reply has the same shape your provider uses, and an `X-Ossify-Tier` header says who answered: `code`, `model`, `cache` or `llm`.
- 1 in 20 of those is also checked against the big AI (`--check-every N` changes that). If a task stops matching, it goes back to the big AI by itself, and returns once it matches again.
- If your examples did not say which prompt they belong to, each new prompt is tested on 20 live calls before Ossify answers any of them. A prompt that asks for something else, such as writing a reply, is left alone.
- Everything else goes straight to your provider unchanged: streaming, tool calls, images, embeddings and every other endpoint.
- If Ossify's own model fails to load or breaks, calls go to the big AI.

## Fix wrong answers

Put corrections in a file with `input` and `output` columns:

```
python3 ossify.pyz tickets.csv --fixes fixes.csv
```

A corrected message always gets the corrected answer. Answers that did not match the big AI are saved in `logs.jsonl.misses`, which is a good place to look for them.

## Use it with no server

If you cannot or do not want to run a server, get one code file instead:

```
python3 ossify.pyz export tickets.csv
```

This needs no `setup`. It writes `ossify.js` (use `--file ossify.ts` for TypeScript), which works in Node, Deno, browsers, and Supabase, Vercel or Cloudflare functions. It has no dependencies and calls nothing.

```js
import { sort } from "./ossify.js";

const label = await sort(message, () => askMyAI(message), { shadow: true });
```

Give `sort` the same text your examples have in their `input` column. While `shadow` is on, your AI still answers everything and each comparison prints `ossify match` or `ossify MISMATCH`. Remove `shadow` to go live: `sort` then answers when it is sure, asks your AI when it is not, and still double-checks 1 in 20 (`checkEvery`). If your examples have more than one prompt, pick one with `{ task: 2 }`; `export` prints the numbers.

It uses the simpler small model, so it answers fewer calls than the full version. On public test messages it had never seen:

| Data | Examples | Answered | Matched |
| --- | --- | --- | --- |
| Bank support, 77 answers | 10,000 | 81% | 95% |
| Voice commands, 18 answers | 11,500 | 66% | 97% |
| Voice commands, 18 answers | 1,500 | 45% | 96% |
| Voice commands, 4 answers | 1,000 | 38% | 97% |

It is also easier to fool: between 3% and 13% of messages that had nothing to do with the task got an answer anyway. It cannot retrain or switch itself off, so watch the mismatches and export again when you have new examples. The file holds single words and short phrases from your examples, but no whole messages.

## No saved examples?

Make some from a list of messages, one per line. This asks your AI once per message, so it costs what those calls cost:

```
export OPENAI_API_KEY=...
python3 ossify.pyz label messages.txt --prompt prompt.txt --model gpt-4o-mini
```

Use the prompt and model your app uses. Add `--upstream` for another OpenAI-style provider. If it stops, run it again and it carries on.

## Keep learning while it runs

```
python3 ossify.pyz serve --learn 500
```

After every 500 new calls it retrains in the background on your examples plus what the big AI answered since. Retraining takes minutes to tens of minutes and uses the processor meanwhile.

## Start with no data

Run `python3 ossify.pyz serve`, point your app at it, and calls are saved to `logs.jsonl`. After a few hundred, run `python3 ossify.pyz logs.jsonl`, then `serve` again.

## More ways to save

- `--cache` answers an exact repeat of any call from memory for a day. Leave it off if you want a different reply each time.
- `--cap-output` limits the big AI's answer on sorting tasks to the length of your longest category name. If that ever cuts an answer short, the call is sent again without it.
- `--shrink` removes filler from system prompts. `python3 ossify.pyz shrink prompt.txt` shows you the result first.
- `--price-in` and `--price-out` make the savings counter use your real cost per call.

## Your data

`scan`, `build` and `prepare` run entirely on your computer. `serve` sends only the calls it does not answer to your own AI provider, with your own key, and saves them to `logs.jsonl`, which contains customer text. `--no-log` turns that off. Ossify never sends anything to us.

## Limits

- It only takes over calls that pick one answer from a fixed set. Calls where the AI writes text stay on the big AI.
- Calls with example conversations in the messages, and streaming calls, always go to the big AI.
- "Matched" means it agreed with your AI, not that your AI was right.
- A message unlike anything in your examples goes to the big AI. A few off-topic ones can still slip through.
- The base model is English only. Set `OSSIFY_MODEL` to a multilingual one such as `BAAI/bge-m3` for other languages. This is not tested.
- It does not use a graphics chip.
- Your app now depends on Ossify running. On a server, start it with something that restarts it, such as systemd or Docker.

## From source

```
python3 cli.py demo
python3 cli.py demo.jsonl
python3 -m pytest tests
python3 pack.py
```

## License

Free for now, including on real systems. You can download, run and change Ossify. You cannot sell it, run it as a service for other people, build a competing product from its code, or remove the license. Paid terms, such as a share of what you save, may start for new versions later. Read `LICENSE` for the exact terms.
