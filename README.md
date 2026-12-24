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

`setup` installs the better model into its own folder (`~/.ossify`), so it does not touch your other Python programs. Without it a much weaker model is used. The first scan also downloads an open-source base model (BAAI/bge-small-en-v1.5, MIT license, about 130 MB) from Hugging Face. Without a graphics chip, training takes about 10 to 15 minutes, for 1,000 examples or for 10,000. Under 5,000 examples it trains four times, so that every example gets tested while it is still new to it, and then learns from all of them.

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
| Gemini library | base URL `http://127.0.0.1:8787` |
| Azure OpenAI | endpoint `http://127.0.0.1:8787`, plus `serve --upstream https://YOUR-NAME.openai.azure.com` |
| Another OpenAI-style provider | the OpenAI setting, plus `serve --upstream https://openrouter.ai/api/v1` |

The big AI still answers every call. Open `http://127.0.0.1:8787/dashboard` to see how often Ossify would have answered, how often it matched, and what that would have saved. When you like the numbers, start it again without `--shadow`.

If your app runs on another machine or in a container, add `--host 0.0.0.0` and use this machine's address. Keep the port inside your private network.

If calls must reach it over the internet, for example from Supabase or Vercel functions, set a long random password in `OSSIFY_KEY`, put HTTPS in front of it, and have your app send it in an `X-Ossify-Key` header. Ossify removes that header before passing a call on.

## What it does with each call

- A call it knows and is sure about is answered here. The reply has the same shape your provider uses, and an `X-Ossify-Tier` header says who answered: `code`, `model`, `cache` or `llm`.
- 1 in 20 of those is also checked against the big AI (`--check-every N` changes that). If a task stops matching, it goes back to the big AI by itself, and returns once it matches again.
- If your examples did not say which prompt they belong to, each new prompt is tested on 20 live calls before Ossify answers any of them. A prompt that asks for something else, such as writing a reply, is left alone.
- Plain, streaming, JSON and forced single-tool calls are all answered here in the format your library expects. So are prompts with example messages, as long as the examples stay the same on every call. If you change the JSON format or the tool, that counts as a new job.
- Everything else goes straight to your provider unchanged: longer chats, optional tools, images, embeddings and every other endpoint.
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

If you ran `setup`, the better model first teaches the file: it rewords your examples thousands of ways and shows the file the answers. That takes about 10 to 15 minutes and the file answers more calls. Without `setup`, or with `--quick`, it is done in about a minute. It writes `ossify.js`, which works in Node, Deno, browsers, and Supabase, Vercel or Cloudflare functions. Use `--file ossify.ts` for TypeScript, `ossify.py` for Python, or `ossify.cjs` for Node code that uses `require`. It has no dependencies and calls nothing. The file is about 50 KB for a small task and 2 MB for one with 77 categories.

```js
import { sort } from "./ossify.js";

const label = await sort(message, () => askMyAI(message), { shadow: true });
```

```python
from ossify import sort

label = sort(message, lambda: ask_my_ai(message), shadow=True)
```

Give `sort` the same text your examples have in their `input` column. While `shadow` is on, your AI still answers everything and each comparison prints `ossify match` or `ossify MISMATCH`. Remove `shadow` to go live: `sort` then answers when it is sure, asks your AI when it is not, and still double-checks 1 in 20 (`checkEvery`). If your examples have more than one prompt, pick one with `{ task: 2 }`; `export` prints the numbers.

It answers fewer calls than the full version, most of all when you have few examples. On public test messages it had never seen:

| Data | Examples | Answered | Matched |
| --- | --- | --- | --- |
| Bank support, 77 answers | 10,000 | 90% | 96% |
| Assistant requests, 150 answers | 18,000 | 91% | 97% |
| Voice commands, 18 answers | 11,500 | 81% | 96% |
| Voice commands, 18 answers | 1,500 | 67% | 96% |
| Voice commands, 4 answers | 1,000 | 80% | 99.7% |
| Voice commands, 4 answers | 300 | 66% | 99.8% |

Those are with `setup` done. Without it, the 1,500-example set gets 53% and the 300-example set 46%.

It is easier to fool than the full version. In our tests up to 4% of messages that had nothing to do with the task still got an answer, and 12% of trick questions written to sound close to the task did. If your categories include a catch-all such as `general`, off-topic messages often land there: with two of those, 17% got an answer. If its answers start to differ from your AI, that task switches itself off and comes back once they match again. Save your AI's answers with `onAI` and export again to teach it more. The file holds single words and short phrases from your examples, but no whole messages.

## No saved examples?

Make some from a list of messages, one per line. This asks your AI once per message, so it costs what those calls cost:

```
export OPENAI_API_KEY=...
python3 ossify.pyz label messages.txt --prompt prompt.txt --model your-model
```

Use the prompt and model your app uses. For Claude, set `ANTHROPIC_API_KEY` instead. Add `--upstream` for another OpenAI-style provider. If it stops, run it again and it carries on.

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

`scan`, `build` and `prepare` run entirely on your computer. `serve` sends the calls it does not answer, and the 1 in 20 it double-checks, to your own AI provider, with your own key, and saves them to `logs.jsonl`, which contains customer text. `--no-log` turns that off. Ossify never sends anything to us.

## Limits

- It only takes over calls that pick one answer from a fixed set. Calls where the AI writes text stay on the big AI.
- "Matched" means it agreed with your AI, not that your AI was right.
- A message unlike anything in your examples goes to the big AI. A few off-topic ones can still slip through.
- The one-file version was tested in English and 10 more languages: Spanish, French, German, Portuguese, Hindi, Arabic, Thai, Japanese, Chinese and Korean. It matched 96 to 98% of the time and answered 58 to 83% of messages. The full version picks an English or a multilingual model by itself. We have tested that one in English and Spanish. Set `OSSIFY_MODEL` to use another model.
- It does not use a graphics chip.
- The list of word meanings behind the one-file version is English. Other languages work, but gain less from it.
- Your app now depends on Ossify running. On a server, start it with something that restarts it, such as systemd or Docker.

## From source

```
python3 cli.py demo
python3 cli.py demo.jsonl
python3 -m pytest tests
python3 pack.py
```

## Built on

[BAAI/bge](https://huggingface.co/BAAI/bge-small-en-v1.5) and [multilingual-e5](https://huggingface.co/intfloat/multilingual-e5-small) are the small models. The word meanings in `meaning.bin` come from [potion-base-8M](https://huggingface.co/minishlab/potion-base-8M) by Minish Lab and bge-base. All four are open models their makers publish under the MIT license.
