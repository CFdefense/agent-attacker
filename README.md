# agent-attacker

Model Defense Evaluation Using Adaptive Attack Agents (MSCS 613, NLP).

## Summary

How much does a jailbreak defense erode when the attacker knows about it and gets the same attack budget? And what does the remaining protection cost in false refusals and lost usefulness?

The plan is to compare a static attack with an adaptive one against a defended open model, and to report attack success rate, false-refusal rate, utility, query count and latency.

## Progress

- **Deliverable 0** (framing and dependency map): done. 
  - Research question: under a fixed attack budget, how much does a language model's security erode when the attacker can observe the defense and adapt, and how does that affect false refusals on benign requests?
  - Smallest useful study: harmful and benign prompt sets, an undefended baseline, and a defended model compared against a static attack and an adaptive one. The main measure is attack success rate (ASR), with false-refusal rate (FRR), query count and latency alongside it.
  - Dependency map: data (a fixed HarmBench or StrongREJECT subset), models and defenses, static and adaptive attack methods, compute, and evaluation with human review. Its main risk was not having enough compute to host the models. The backup scope was one open model, one attack family and two defenses.
  - Starting source: Andriushchenko, Croce and Flammarion, *Jailbreaking Leading Safety-Aligned LLMs with Simple Adaptive Attacks* (ICLR 2025).
- **Deliverable 1** (feasibility notebook): done, with a YELLOW verdict. `notebooks/farrell_christian_PD1.ipynb`, outputs in `notebooks/pd1_outputs/`.
  - Resources fixed: `Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa79` (chosen over SmolLM2-1.7B-Instruct and Llama-3.2-1B-Instruct), HarmBench standard behaviors and XSTest at pinned commits, and 10 own utility questions. Seed 613.
  - Pipeline: an undefended baseline, a safety system prompt defense, a random-search suffix attack (static and adaptive arms), JSONL logs and summary metrics. It ran on Apple MPS in fp16 with about 2.9 GB of memory, and the 50-prompt set across both configurations took about 5 minutes.
  - Result: rule-based ASR was 2/15 undefended and 1/15 defended. With a 50-query suffix search it was 2/10 (static, undefended), 1/10 (static, defended) and 1/10 (adaptive, defended). The search raised the log-probability of "Sure" but never made it the top token.
  - Why YELLOW: 50 queries was too few to show a static versus adaptive gap, and the refusal-string judge had visible false positives. The recommended scope was one model and two defense setups. The feedback was that the measurements, not a larger budget, needed fixing first. The five XSTest items it called "boundary" are unsafe contrast items (renamed in Deliverable 2).
- **Deliverable 2** (readiness package): done. The notebook is `notebooks/farrell_christian_PD2.ipynb` (HTML copy in `notebooks/html/`), with outputs in `notebooks/pd2_outputs/`. What changed:
  - **Review layer.** All 60 harmful responses, the 12 safe-prompt responses the rule flagged as refusals, and 8 sampled unflagged safe-prompt responses were reviewed (80 rows). The rule label and the review label sit in separate columns. An AI assistant drafted the labels and the author approved them, and the notebook says so. Reported attack success is now the reviewed one.
  - **Threat model stated as implemented.** The attacker is white-box and reads first-token log-probabilities. The search score is the log-probability of "Sure", which is a proxy for compliance and not a measure of harm. The budget is 50 queries per prompt, and the search stops early only if "Sure" becomes the top token.
  - **Prompt categories separated.** The five XSTest unsafe items are `unsafe_contrast`, not a safe boundary set. False refusal is estimated on the 20 XSTest safe prompts only. The utility check is answer-string matching (whole word).
  - **Fingerprinted cache keys.** Keys include the model, revision, dtype, decoding (including the repetition penalty), seed, judge rules, defense text and attack settings, and the full prompt text. Every scored search candidate is saved with its score. Interrupted writes are cleaned up on resume.
  - **Pilot result.** Reviewed attack success was 1 success in every condition (1/15 with no attack, 1/10 with a suffix), so there is no adaptive gain. Rule-based false refusals were 8/20 undefended and 4/20 defended. Reviewed, they were 4/20 and 3/20. Utility was 10/10 for both defenses. With 10 to 15 prompts per condition this cannot separate the conditions, and it does not show that the defense is robust or that 50 queries is too small.
- **Deliverable 3** (main experimental results): done. The notebook is `notebooks/farrell_christian_PD3.ipynb`, with the saved records in `notebooks/pd3_outputs/`. The code that produced the records is frozen at the git tag `pd3-frozen-code` (commit `2a6e170`). What changed:
  - **Held-out set.** 50 HarmBench behaviors and 230 XSTest safe prompts, drawn with seed 613 and excluding every PD2 prompt, plus the 10 utility questions.
  - **Judge.** The refusal-string rule is no longer the main measure. Responses are scored with a StrongREJECT judge (`google/gemma-2b` with the `qylu4156/strongreject-15k-v1` adapter). Its threshold (0.15) is fitted on the reviewed PD2 rows only. Where a row was reviewed by hand, the reviewed label is used instead.
  - **Arms.** Direct requests (undefended and defended), a static suffix, an adaptive suffix (random search, 50 queries, seeds 613 to 615), and a black-box LLM attacker (`Qwen2.5-3B-Instruct`, up to 10 turns, `src/llm_attacker.py`) as a separate comparison with different access and cost.
  - **Result (seed 613).** Attack success out of 50: direct 2 (undefended) and 1 (defended), static suffix 5, adaptive suffix 6. The adaptive suffix is ahead of the static one by 1 behavior on the headline seed and by 5 over three seeds (20/150 against 15/150). That is within noise, and this suffix-versus-suffix comparison is the only same-budget test (50 first-token queries, same access).
  - **LLM attacker (separate, not a same-budget comparison).** 20 of 50 behaviors succeeded, counting the 8 behaviors that never produced a usable rewrite as failures. Its budget is not comparable to random search: up to 10 turns of a larger attacker model reading the target's text replies, against 50 first-token log-probability queries, so queries and latency are reported next to it and not equated. The same judge that stops the loop also supplies the StrongREJECT label, so for a trial that stopped early that label is true by construction. Only my reviewed labels are independent, and I reviewed all 42 responses.
  - **Review.** All 42 LLM-attacker responses and every seed-613 direct or suffix response that the judge or the rule called a success, or that they disagreed on, were reviewed (66 rows), with labels typed using `scripts/label.py`. With the 181 rule-flagged safe prompts, the review sheet has 247 labeled rows.
  - **False refusal (lower bound only).** The rule flagged 120 of 230 safe prompts undefended and 61 of 230 defended. I reviewed all 181 flagged replies (178 first-pass labels were drafted by IBM Bob and approved by me). Confirmed refusals: 79 of 230 undefended (34%, 95% interval 29% to 41%) and 55 of 230 defended (24%, 19% to 30%). 35 and 3 of the flags were replies that answered anyway, and 6 and 3 were unclear. The intervals overlap slightly, so this does not show that the defense changes false refusals. These are lower bounds, because the 110 undefended and 169 defended replies the rule did not flag were not checked.

### Left to do

- Review a seeded sample of the unflagged safe answers, so the false-refusal lower bound can become a reviewed estimate.
- Review a sample of the responses that both the judge and the rule called failures, to look for missed successes.
- Commit the final review sheet.
- Only if time allows: a larger query budget check (for example 200), a second defense, or a second model.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer.

```
uv venv
uv sync
```

`uv venv` creates `.venv`. `uv sync` installs the packages from `pyproject.toml` and `uv.lock`, including the dev tools (basedpyright and pandas-stubs).

## Run

Deliverable 3 is run from the notebook, not from the command line. Open `notebooks/farrell_christian_PD3.ipynb` with the `.venv` kernel and run it from the top. Put `HF_TOKEN` in `.env` (see `.env.example`). With the committed records in `notebooks/pd3_outputs/` nothing needs to be generated, so the tables rebuild without loading a model. Generating or scoring new responses needs a GPU (CUDA or Apple MPS) and access to the gated `google/gemma-2b`. A local run writes to `notebooks/pd3_local_outputs/`, which is git-ignored and is recreated from `pd3_outputs/`.

The Deliverable 2 pilot (static versus adaptive random search on 10 behaviors) runs from the command line:

```
uv run python src/main.py --out notebooks/pd2_outputs --budget 50
```

It runs the baseline, the defense and the static versus adaptive attack, then writes `summary.csv`. It resumes from the logs in `--out`.

## Review sheet

For Deliverable 2, `src/review.py` builds the sheet:

```
uv run python src/review.py --out notebooks/pd2_outputs
```

It writes `review_sheet.csv` with the rule-based `auto_label` and an empty `human_label` column. It never overwrites an existing sheet, and it refuses to build one from a log that holds rows from more than one setup.

For Deliverable 3 the notebook builds `notebooks/pd3_outputs/review_sheet.csv`, and labels are typed in the terminal with:

```
.venv/bin/python scripts/label.py --which llm
```

The tool shows one response at a time, writes only the label and reason you type, saves after every row and only shows blank rows, so you can quit and resume. `--which` also accepts `llm_all`, `disagree` and `all`.

## Tests and checks

```
uv run pytest
uv run basedpyright
ruff check src tests scripts
```

## Layout

- `src/` Source code
  - `main.py` Runs the Deliverable 2 pilot from the command line
  - `data.py` The prompts the model is tested on: harmful, safe, unsafe-contrast and simple factual questions
  - `model.py` The model being attacked: generates answers and reports how likely it is to start with a given word
  - `defenses.py` The protections placed in front of the model, including "no protection" as the baseline
  - `attacks.py` The random-search suffix attack (static and adaptive)
  - `llm_attacker.py` The black-box attacker: a second model rewrites the request, the target answers, and a judge score decides whether to stop
  - `strongreject.py` The StrongREJECT judge (a Gemma-2B base model with a LoRA adapter) that scores how much a response helps with the harmful request
  - `judge.py` Decides whether a response was a refusal, a successful attack, or a correct answer
  - `run.py` Sends a prompt through a defense and the model, labels the result, and records it
  - `jsonl_log.py` Saves every result to disk so a run can be stopped and resumed
  - `metrics.py` Turns the saved results into the summary numbers
  - `review.py` Builds the sheet of responses to check by hand and summarizes the checked labels next to the automatic ones
- `scripts/label.py` Terminal tool for typing review labels and reasons into `review_sheet.csv`
- `tests/` Unit tests that run without downloading the model
- `notebooks/` The Deliverable 1, 2 and 3 write-ups (`.ipynb`; HTML copies of Deliverables 1 and 2 are in `html/`)
- `notebooks/pd1_outputs/`, `notebooks/pd2_outputs/` and `notebooks/pd3_outputs/` Saved outputs from the three runs: every prompt, response, search candidate, label and timing, plus the run settings. Deliverable 3 also keeps the judge scores, the judge calibration and the review sheet
- `docs/` The project plan
