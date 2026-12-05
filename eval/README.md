# Bongo-AGI v1.0 — Evaluation Harness

20 hand-written coding tasks that score a model by actually running its code.

## Files

| File | Purpose |
| --- | --- |
| `tasks.json` | 20 tasks: `id`, `task`, `prompt`, `test`, `language`, `reference` |
| `run_eval.py` | Runs the tasks, reports pass@1, writes `results.json` |
| `compare.py` | Side-by-side base-vs-fine-tuned comparison of two results files |
| `results.json` | Latest dummy-mode run (see below) |

## What is measured

pass@1: the fraction of tasks whose candidate solution passes all assertions
in the task's `test`. Each test runs in a fresh subprocess with a 15 s timeout.

Task mix: Python 9 (generate function, fix bug, class, etc.), PHP 5 (functions
+ one Laravel route definition), JavaScript 4, SQL 2 (run against an in-memory
SQLite database seeded by the test). Python tests `exec` the candidate code;
PHP tests run it with `php`, JS with `node`, SQL with `sqlite3`.

## How to run

```bash
# Harness self-test: scores the canned reference solutions. No weights needed.
python3 eval/run_eval.py --offline-dummy
# -> pass@1: 20/20 = 100.00%  (proves the harness works; NOT a model score)

# Score a model's raw outputs (JSON: task id -> output text, fences OK)
python3 eval/run_eval.py --outputs model_outputs.json --results eval/results.json

# Score a local HF checkpoint directly (needs transformers + torch)
python3 eval/run_eval.py --model ~/models/bongo-agi-v1 --max-new-tokens 256

# Score a model behind an HTTP endpoint that accepts {"prompt": ...}
python3 eval/run_eval.py --api-url http://127.0.0.1:8001/generate

# Compare base vs fine-tuned
python3 eval/compare.py base_results.json tuned_results.json
```

## Results so far

| Run | Score |
| --- | --- |
| `--offline-dummy` (reference solutions) | 20/20 (100%) |
| Deliberately wrong outputs (sanity check) | 0/20 (0%) — the harness does catch bad code |

No real model has been evaluated yet: no weights exist for Bongo-AGI v1.0 and
`transformers`/`torch` are not installed in this environment.

## Honest-scores rule

**Do NOT claim HumanEval scores unless HumanEval was actually run.** This
harness is a small, project-flavoured task set (20 tasks) — it measures
whether the model writes working code for these specific prompts, not general
coding ability. Report it as "Bongo-AGI eval (20 tasks): X/20", never as a
HumanEval or MBPP score.

## Comparability warning

Scores are only comparable when both runs used the same `tasks.json`, the same
harness version, the same `--timeout`, and the same hardware/runtime
(Python/PHP/Node versions). `compare.py` prints this warning on every run.
