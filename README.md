# Ossify

Cuts the cost of AI calls that sort text into categories: code first, a small model second, the big AI last.

## Scan your own data

```
python3 ossify.pyz tickets.csv
```

For the good small model, install these first. Without them a much weaker one is used.

```
pip install torch transformers
```

The first run downloads an open-source model (BAAI/bge-small-en-v1.5, MIT license, about 130 MB) from Hugging Face, then trains it on your examples. Without a graphics chip this takes about 10 minutes for 10,000 examples.

The CSV needs two columns: `input` (the message) and `output` (the label it got). `text`/`message` and `label`/`tag`/`category` also work. It runs on your computer and sends none of your messages anywhere. It saves `ossify_report.txt`, which holds only the summary numbers, so you can share it.

## Shorten a prompt

```
python3 ossify.pyz shrink prompt.txt
```

Removes filler words and extra spacing. `serve --shrink` does the same to system prompts sent to the big AI. Test your answers before relying on it.

## Start with no data

```
python3 ossify.pyz serve
```

Point your app at `http://127.0.0.1:8787/v1`. Every call goes to your AI provider and is saved to `logs.jsonl`. After a few hundred calls run `python3 ossify.pyz build logs.jsonl`, then `serve` again.

Each system prompt is its own task with its own rules and model. If one task's local answers stop matching, only that task switches back to the big AI.

## Try it with no risk

```
python3 ossify.pyz serve --shadow
```

The big AI still answers every call. Ossify only checks what it would have answered and whether that matched. Open `http://127.0.0.1:8787/` to see the counts and the money it would have saved. Every disagreement is saved to `logs.jsonl.misses` so you can see what it got wrong.

## Fix wrong answers

Put corrected examples in a CSV with `input` and `output` columns:

```
python3 ossify.pyz build tickets.csv --fixes fixes.csv
```

A fix always wins over the same message in your other data. `serve --learn 500 --fixes fixes.csv` keeps them in every retraining. The scan report also lists the categories that get mixed up most, which are the first ones to fix or merge.

## More ways to save

```
python3 ossify.pyz serve --cache --cap-output --shrink
```

- `--cache` answers an exact repeat of any call from memory, including calls where the AI writes a reply. Leave it off if you want a different reply each time.
- `--cap-output` limits the big AI's answer on sorting tasks to the length of your longest category name, so it cannot ramble. If your AI provider rejects the limit, the call is sent again without it.
- `--shrink` removes filler from system prompts.
- Open `http://127.0.0.1:8787/dashboard` to watch the numbers live.
- `--price-in 2.5 --price-out 10` (dollars per million tokens, from your AI provider's price list) makes the savings counter use your real average call cost instead of a guess.
- `scan` also writes `ossify_report.html`, a one-page summary you can forward. It holds only numbers and category names.
- To sit in front of OpenRouter or any other OpenAI-style service, pass its address: `--upstream https://openrouter.ai/api/v1`.

## Other languages

The default model is English only. For other languages set `OSSIFY_MODEL` to a multilingual model, for example `BAAI/bge-m3`. This has not been tested here.

## Keep learning while it runs

```
python3 ossify.pyz serve --learn 500 --data tickets.csv
```

After every 500 new calls it retrains in the background on your examples plus the calls the big AI answered, then switches to the new version. Retraining a neural model takes minutes to tens of minutes and uses the computer's processor meanwhile.

## From source

```
python3 demo_data.py > demo.jsonl
python3 cli.py scan demo.jsonl
python3 cli.py build demo.jsonl
python3 cli.py serve
```

Logs are one JSON object per line: `{"system": "...", "input": "...", "output": "..."}`.

`scan` and `build` run entirely on your computer. `serve` sends unhandled calls to your AI provider and saves them to `logs.jsonl`, which contains customer text.

Limits:
- The small model is a fine-tuned open-source text model that picks a category. It does not write text.
- A message unlike anything in your examples goes to the big AI. A few off-topic ones can still slip through.
- The default model is English only. Set `OSSIFY_MODEL` to use another.
- "Matched" means it agreed with the big AI, not that the big AI was right.
- Only calls that pick a category. Calls where the AI writes a reply stay on the big AI.
- Demo data is made up, so its numbers prove nothing about real tickets.
- Price per call and monthly volume are placeholders: pass `--cost` and `--calls`.
