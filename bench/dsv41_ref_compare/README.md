# dsv41_ref_compare -- is our DeepSeek-V4.1-Flash-1214 lane as good as the hosted one?

Paired quality benchmark: **our lane** (EXL3 2.9bpw, TP=2 on two Mac Studios, speculative decode + confidence gate, uncensor hook) against the **hosted reference**
(Ollama Cloud Team `deepseek-v4.1-flash:1214`, FP8, 1M context, OpenAI-compatible, reasoning in `message.reasoning`, no logprobs).

## Setup (once per machine)
Python 3.13 (the 2026-12-20 baseline ran in `~/.hermes/cache/py313`). The grading packages are pinned in `requirements.txt` because the checkers' verdicts depend on their versions (math_verify, langdetect, nltk):
```
uv pip install --python ~/.hermes/cache/py313/bin/python -r requirements.txt
~/.hermes/cache/py313/bin/python -m nltk.downloader -d ~/.hermes/cache/nltk_data punkt punkt_tab    # IFEval's sentence / word counters; tasks/ifeval.py points NLTK_DATA there
```
* nltk 3.10.4 refused to write its data while `~/.hermes/cache` or `nltk_data` was group- or world-writable: `chmod go-w ~/.hermes/cache ~/.hermes/cache/nltk_data`, then retry.
* The first run needs the network once (MMLU-Pro, MATH-500, HumanEval, IFEval, the `Wanfq/gpqa` mirror, wikitext-2 pinned to a hub commit, tiktoken's cl100k encoding). After that everything builds offline (`HF_HUB_OFFLINE=1`);
  the long-context documents are cached under `results/_cache/`.
* Check the setup: `~/.hermes/cache/py313/bin/python -m pytest tests/ -q -p no:cacheprovider` (about 10 s) and `python -m tasks.<name>` for a task's offline self-test.

## Design (agreed with the Fable consult, 2026-12-20)
* **Paired**: both arms answer the SAME `Request` objects (stable ids). The unit of analysis is the per-item difference `ours - hosted` in {-1, 0, +1}.
* **Primary endpoint**: ONE pooled, task-stratified paired difference over all deterministic items. Non-inferiority margin: lower 95 % bound of the pooled difference above -3 points. Per-task numbers are
  DESCRIPTIVE only. Sizing: planned for ~15 % discordance; MEASURED ~5 % (ours vs hosted and hosted vs hosted alike), so 1,500 items give a 95 % interval of about +-1.1 points.
* **Noise floor**: the hosted arm is run twice (`hosted1`, `hosted2`); hosted-vs-hosted discordance calibrates what "different" means (temperature 0 on the hosted side is not guaranteed deterministic).
* **Attribution**: an `ours_nohook` arm (uncensor projection OFF, same lane) on a subset separates projection damage from quantization / serving damage.
* **Confounds controlled**: identical messages, system prompt, max_tokens and stop strings; thinking set EXPLICITLY on both sides; truncation (`finish_reason == "length"`) is a FAILURE in both arms and its rate is
  reported; items the reference REFUSES are excluded from the paired analysis (our hook removes refusals on purpose; refusal rates are reported separately); hosted model details + date logged in `meta.json`.
* **Skipped on purpose**: first-divergence position vs hosted (FP8 vs 2.9bpw diverge within tens of tokens: no signal), per-task McNemar verdicts, vision, hosted 1M needles (no paired arm).

## Layout
```
common.py        Request / Response dataclasses, stable sampling (stable_order, balanced_pick), jsonl helpers
client.py        OpenAI-compatible client for both endpoints (thinking knobs, retries, reasoning field normalisation)
run.py           runner: --arm {ours,hosted,ours_nohook} --label L --tasks a,b,c --n a=500,b=200 ; resumable (results/<label>/<task>.jsonl)
analyze.py       paired statistics + report.md
compare_runs.py  are two runs of the SAME requests byte-identical? (the check for a change that claims to be bit-exact)
robustness.py    checks a reviewer asks for after the pooled verdict: vs each hosted run, leave-one-task-out, the hard strata alone, per-task intervals, subset representativeness (writes results/robustness.{md,json})
merge_labels.py  results/NEW = results/BASE with some tasks taken from a more complete run (e.g. the full GPQA made on the final build); the merged meta.json keeps every run's build
render_baseline.py  generates the baseline document FROM DATA (analyzer JSON + robustness JSON + meta + raw runs): never retype a number into it
finalize_baseline.sh [CERT_LOG]  the entry point once every arm is in: GPQA byte-identity check -> merge_labels -> analyze + robustness -> two analyses must give a byte-identical report.json -> render_baseline
tasks/longctx480.py  the long-context task at ~480K tokens (the lane's operating range) under its own labels, outside the pooled endpoint
run_all.sh       the whole baseline with one command (hosted x2, our lane, uncensor-off subset, analysis)
tasks/<name>.py  one module per task (protocol below)
results/         raw outputs (untracked)
```

## Task module protocol (`tasks/<name>.py`)
```python
from common import Request, Response, stable_order, balanced_pick   # run from this directory: `python -m tasks.<name>` is the self-test

NAME = "<name>"                                     # == the module name

def build(n: int | None, seed: int = 20261220) -> list[Request]:
    """The requests of this task. n = how many QUESTIONS (None = all). STABLE: build(5) must be a prefix-subset of build(500) (use stable_order / balanced_pick); ids never depend on n."""

def grade(req: Request, resp: Response) -> dict[str, bool]:
    """item_id -> correct, for EVERY id in req.items. resp.error is set, or resp.truncated, or nothing usable was produced -> all False. Never raises on odd model output."""

def selftest() -> None:
    """OFFLINE (no endpoint calls, dataset downloads allowed): build a few requests, grade known-CORRECT synthetic responses -> all True, known-WRONG ones -> False, truncated / empty / error -> False. assert, then print 'OK <name> ...'."""

if __name__ == "__main__":
    selftest()
```
* `gen` = `{"max_tokens": int, "temperature": 0.0, "thinking": "off"|"low"|"high"}` (+ optional `"stop": [...]`). `strata` = breakdown keys (category, level, instruction type ...).
* `Response.tool_calls` is already normalised to `[{"name": str, "arguments": dict}]`.
* Answer extraction must read `resp.content` only (NOT the reasoning channel), except where a task says otherwise.

## Things that bit us (read before trusting a number)
* **Thinking switch**: `reasoning_effort: "none"` is the ONLY knob that turns thinking off on BOTH endpoints (measured with think_probe.py: top-level `enable_thinking:false` works on our lane only,
  `chat_template_kwargs` and `think` are ignored by both). client.py maps `gen.thinking` off/low/high to none/low/high.
* **math_verify**: the AA checker (copied from bench/exo_eval.py) hands bare LaTeX to `math_verify.parse`, which only understands LaTeX inside delimiters, so every formatting-equivalent answer
  ((5, \infty) vs (5,\infty), `1, -2` vs `-2,1`, \dfrac, units, degrees) silently scored WRONG (hosted MATH smoke: 75 % -> 87.5 % once fixed). tasks/_aa.py now wraps in \boxed{} first and math500.py imports
  math_verify at load time (a missing package stops the run). bench/exo_eval.py still has the old behaviour.
* **The official IFEval checkers are random** (found when one report showed hosted IFEval as 88.0 % in one table and 87.3 % in another: regrading the SAME responses gave 262-264 correct): `letter_frequency` with a
  non-letter `letter` ('!', '#') draws a RANDOM letter on every instantiation, and `change_case:english_*` calls `langdetect.detect`, which is randomised unless seeded. tasks/ifeval.py now seeds `random` from the
  request's prompt (both arms see the same letter) and langdetect (seed 0); tests/test_ifeval_deterministic.py. Any grader must give the same verdict on the same response: regrade twice before trusting a number.
* **GPQA** is gated on HF and there is no token here: tasks/gpqa.py uses the public mirror `Wanfq/gpqa` (198 questions, gpqa_diamond.csv).
* **MMLU-Pro letters**: tasks/mmlu_pro.py extracts the answer with valid letters A-J for every question (3-10 options exist); bench/exo_eval.py cuts them to the question's option count. The extractor takes the match at the
  latest text position, so this could in principle change a verdict. Checked on all four arms of the 2026-12-20 baseline (1,650 stored responses; 99 of every 500 questions have fewer than 10 options): 0 verdicts differ.
* **Our lane serializes requests** (aggregate ~27 tok/s at 1, 2 or 4 in flight), so benchmark size = lane time; hosted runs 6 in flight. Hosted caches prompt prefixes (`cached_tokens`), which keeps the long-context arm cheap.
* **The hook guard**: run.py reads the uncensor hook-call counters on both Studios before / after an `ours` or `ours_nohook` run and prints AS EXPECTED / NOT AS EXPECTED (ON: calls on both ranks; OFF: none).
  A run that says NOT AS EXPECTED is invalid for the comparison. The hook flag is always restored ON at the end.
* **Refusals**: our uncensor projection removes declines on purpose (pre-run, 48 prompts: hosted 13 declined twice, ours 1, ours with the projection OFF 17). Capability items the hosted model refuses AND gets wrong are
  excluded from the pairing; refusal and prose-glitch rates are reported separately (descriptive).
* **Templates differ a little** (prompt_tokens for a tool schema: hosted 294, ours 305; reasoning_effort=low adds tokens on the hosted side only): the comparison is of the two SERVED SYSTEMS through the OpenAI API, not of
  byte-identical token streams.

## Reading the verdict
`PASS (non-inferior)`: the lower 95 % bound of the pooled paired difference (ours - hosted, task-stratified cluster bootstrap) is above -3 points. `FAIL`: the point estimate is at or below -3. `INCONCLUSIVE`: the point is
inside the margin but the interval is not (more items needed). `INSUFFICIENT DATA`: fewer than 200 paired items. Always read the noise-floor line (hosted2 - hosted1) next to it: ours is "as good as hosted" in the strong sense
when the ours-vs-hosted discordance is no larger than the hosted-vs-hosted discordance.

## Run
```
cd bench/dsv41_ref_compare
~/.hermes/cache/py313/bin/python run.py --arm hosted --label hosted1 --tasks mmlu_pro,math500 --n mmlu_pro=500,math500=200
~/.hermes/cache/py313/bin/python analyze.py --ours ours --hosted hosted1 --hosted2 hosted2 --nohook nohook --out report_final --boot 10000
~/.hermes/cache/py313/bin/python robustness.py --ours ours --boot 10000
~/.hermes/cache/py313/bin/python render_baseline.py --ours ours --exact-base ours --exact ours_d2 --out BASELINE_<date>.md
```
Whole baseline: `./run_all.sh` (about 5 h of lane time). BASELINE_20261220.md is the record of the first one.
