# Bongo-AGI v1.0 — Model Card

| | |
|---|---|
| **Model** | Bongo-AGI v1.0 |
| **Author** | Shiboshree Roy |
| **Base model** | Qwen/Qwen2.5-Coder-1.5B-Instruct (Apache 2.0) |
| **Parameters** | ~1.5B (base) + LoRA r=32 adapter (strengthened config; first run used r=16) |
| **Method** | QLoRA supervised fine-tuning (4-bit NF4, fp16 compute, 3 epochs, lr 2e-4 cosine) |
| **Training run** | ✅ Completed 2026-12-06 on Kaggle GPU T4 x2 — 184/184 steps, 961 s, train loss 0.211111, val loss 0.223795, mean token accuracy 0.939864 (first config: 2 epochs, r16, 731 train examples). The strengthened config (3 epochs, r32, 19,299 pairs) has **not been trained yet** — expected ~9–10 h on T4 x2. |
| **Quantization** | GGUF Q4_K_M (~1 GB) for llama.cpp / Ollama; Q8_0 (~1.7 GB) optional |
| **Languages** | Python, PHP/Laravel, JavaScript, SQL (code + English/Banglish explanations) |
| **Licence** | Base model Apache 2.0. This fine-tune and its code are released by the author for real-world coding use. |

## What this build adds — Claude-style workflow, not Claude-level capability

There is **no public model called "Claude Fable-5"**, and Bongo-AGI is not
Claude and does not equal Claude. A 1.5B model cannot match a frontier
model's capability. What v1.0 adds is the workflow that makes an assistant
feel powerful: an **agentic coding loop** (`agent.py`: plan → write → run
sandboxed → fix → re-run, up to 5 iterations), **project-aware context**
(`repo.py`: top project files ranked into the prompt, read-only),
**automatic learning** (`feedback.py` + `learn.py`: user corrections become
new training pairs; top-up training is **eval-gated** — the new adapter
only replaces the old one if the 20-task eval score does not drop),
**multi-file generation** (plan a file list first, then write each file),
and a **Gradio demo** (`app.py`, HF / Ollama / GGUF backends, `--share`
public link, feedback wired into the learning loop). See README.md for the
full description and commands.

## Intended use — coding only

Bongo-AGI is a coding assistant. It writes, explains, debugs, refactors and
completes code, writes SQL queries, and helps with Laravel/PHP, Python and
JavaScript. It answers legitimate coding questions directly, with complete
working code, and does not refuse benign coding help or lecture the user.

## Responsible use

- The model was **not** trained on harmful or illicit data. No jailbreak,
  wrongdoing, malware, or illicit-behaviour datasets were used in training.
  The training data is coding instructions only (see `data/README.md`).
- Bongo-AGI must not be used to create malware, attack systems, evade the
  law, or produce disallowed content. It is a coding assistant, not a
  general-purpose uncensored chatbot.
- **Verify generated code before running it in production.** This is a small
  1.5B model: it will make mistakes, hallucinate APIs, and sometimes produce
  code that looks right but does not run. Treat its output as a draft from a
  junior developer, not as reviewed code.

## Training data (summary)

19,299 instruction pairs in `data/train.jsonl` (17,369) + `data/val.jsonl`
(1,930), 90/10 split, seed 42:

- **184 hand-written seed pairs** (Python 45, PHP/Laravel 48, JavaScript 27,
  SQL 25, debugging 18, refactoring 13, explaining 8). Every Python code
  sample was executed; PHP samples were lint-checked.
- **728 pairs mined from the author's own real projects** (railway-eticket,
  ecommerce-app, fleet-rental-erp-v2 — read-only, no secrets, no `.env`):
  "write this function" and "explain this code" pairs from 312 methods and
  112 routes. The "explain" outputs are template-generated from signatures
  and referenced models — accurate on structure, generic in wording.
- **18,387 public pairs** from `iamtarun/python_code_instructions_18k_alpaca`
  (Apache-2.0): 18,612 available − 50 duplicate instructions − 105
  secret-pattern rows dropped. Spot-check (random 50 Python examples):
  45 compile clean, 32 executed clean of 34 runnable, 2 failures, 16
  skipped (heavy deps / network / files / interactive / Python 2-era code).
  The public set is noisy in places; only that 50-row sample was executed.

Dedup by SHA-256 of instruction+output removed 8 duplicates (plus 50
duplicate public instructions removed by instruction hash). The builder
drops secret-pattern rows instead of aborting; the final files contain
0 secret-pattern hits (verified by an independent re-scan).

**Learning data (separate, grows with use):** user corrections saved by
`feedback.py` into `data/learned/learned.jsonl` (dedup + secret scan).
`learn.py` top-up trains on those pairs only, gated by the 20-task eval.
No learned pairs exist yet — the first top-up needs a few corrections.

## Training run — measured results (Kaggle, 2026-12-06)

First real run, notebook
[bongo-agi-train](https://www.kaggle.com/code/shiboshreeroyrordev/bongo-agi-train)
(Version 1, "Bongo-AGI v1.0 trained"), dataset
[bongo-agi-training-data](https://www.kaggle.com/datasets/shiboshreeroyrordev/bongo-agi-training-data)
(731 train / 81 val):

- Accelerator: GPU **T4 x2** (a single T4 was not offered), Tesla T4 15.6 GB VRAM
- Stack: PyTorch 2.11.0+cu130, transformers 5.20.2, trl 1.19.0
- **184 / 184 steps, 2 / 2 epochs, 961 s (~16 min)**
- Final train loss **0.211111**, final val loss **0.223795**
  (eval_loss 0.22379453480243683), mean token accuracy **0.939864**
- Artifacts (3.2 GiB in notebook outputs): LoRA adapter + tokenizer in
  `output/bongo-agi-v1.0`, merged model in `/kaggle/working/bongo-agi-v1.0-merged`

The run needed 5 live fixes (TRL 1.x API, fp16 for the T4, fp32 LoRA cast,
torchao removal for the merge) — all backported into this repo, see
README.md "What changed in v1.0 (Kaggle backport)".

> Display artifact in the saved Kaggle Version 1: the training cell's
> displayed output still shows a stale 3:26am error run from a draft reload.
> The cell source is corrected and the run above succeeded.

## Evaluation — honest numbers only

- `eval/` holds a 20-task harness (Python 9, PHP 5, JavaScript 4, SQL 2).
  Each task runs the candidate code in a subprocess and scores pass/fail.
- Reference solutions score **20/20** in `--offline-dummy` mode — that is a
  **harness self-test**, not a model score.
- **No HumanEval or other benchmark score is claimed.** The 20-task harness
  has not been run on the fine-tuned model yet — after downloading the
  adapter, run `python eval/run_eval.py --model output/bongo-agi-v1.0` and
  `python eval/compare.py` to get the real base-vs-fine-tuned numbers, and
  report those — not the dummy score. The training losses above (0.211 /
  0.224) are the only measured model numbers so far.

## What has and has not been run

- ✅ All Python files compile; unit tests pass (`python -m pytest tests/` —
  **157 passed**).
- ✅ `train.py --dry-run` passes on the real 17,369-example dataset (config,
  dataset and prompts valid, no model loaded, nothing downloaded).
- ✅ Eval harness self-test 20/20 (dummy) and 0/20 on deliberately wrong
  outputs (the harness catches bad code).
- ✅ `serve.py` mock API tested end-to-end (health/models/chat/completions
  200, empty messages 422, no-model chat 503).
- ✅ **Full fine-tune HAS been run — on Kaggle, 2026-12-06** (see "Training
  run" above: 184/184 steps, ~16 min, train loss 0.211, val loss 0.224).
  That run used the first config (2 epochs, r16, 731 train examples).
- ✅ Live test of that trained model on Kaggle (~04:57 +06): 3/3 prompts
  answered with correct, complete working code in 14.2 s total.
- ✅ GGUF export of that model: `bongo-agi-v1.0-q4_k_m.gguf`,
  986,048,192 bytes (941 MB).
- ❌ **The strengthened re-train has NOT run yet** — 3 epochs, r32/alpha64,
  19,299 pairs, ~9–10 h on Kaggle T4 x2. Config and notebook are ready.
- ❌ No real GGUF conversion and no real-model inference quality measured
  yet for the strengthened model — those happen after the re-train.
- ❌ The 20-task eval harness has not been run on the fine-tuned model yet.
- ❌ The learning loop has no real learned pairs yet; `learn.py`'s top-up
  and eval gate are tested with mocks only.
- ❌ The Gradio app has not been launched live here (no model weights in
  this VM); backends and feedback wiring are tested with mocks.

## Hardware

| Setup | Q4_K_M (~1 GB) | Q8_0 (~1.7 GB) |
|---|---|---|
| 8 GB GPU / CPU-only | ✅ runs (llama.cpp, slower on CPU) | ⚠️ tight on 8 GB VRAM |
| 12 GB GPU | ✅ comfortable | ✅ runs |
| 16 GB GPU | ✅ comfortable, 4096 ctx | ✅ comfortable |
| Kaggle free T4 x2 (16 GB) | ✅ training + inference | ✅ inference |

## Limitations

- Small model (1.5B): weaker than large coding models on hard problems,
  long files, and rare frameworks. It is strongest on short, common tasks.
- Trained mostly on short examples (seq len 2048); long contexts may degrade.
- Project-mined "explain" data is template-generated, so explanations can
  sound generic.
- No guarantee of correctness, security, or fitness for any purpose.
