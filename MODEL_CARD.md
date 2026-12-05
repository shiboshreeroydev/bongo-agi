# Bongo-AGI v1.0 — Model Card

| | |
|---|---|
| **Model** | Bongo-AGI v1.0 |
| **Author** | Shiboshree Roy |
| **Base model** | Qwen/Qwen2.5-Coder-1.5B-Instruct (Apache 2.0) |
| **Parameters** | ~1.5B (base) + LoRA r=16 adapter |
| **Method** | QLoRA supervised fine-tuning (4-bit NF4, fp16 compute, 2 epochs, lr 2e-4 cosine) |
| **Training run** | ✅ Completed 2026-12-06 on Kaggle GPU T4 x2 — 184/184 steps, 961 s, train loss 0.211111, val loss 0.223795, mean token accuracy 0.939864 |
| **Quantization** | GGUF Q4_K_M (~1 GB) for llama.cpp / Ollama; Q8_0 (~1.7 GB) optional |
| **Languages** | Python, PHP/Laravel, JavaScript, SQL (code + English/Banglish explanations) |
| **Licence** | Base model Apache 2.0. This fine-tune and its code are released by the author for real-world coding use. |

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

812 instruction pairs in `data/train.jsonl` (731) + `data/val.jsonl` (81),
90/10 split, seed 42:

- **84 hand-written seed pairs** (Python 20, PHP/Laravel 18, JavaScript 12,
  SQL 10, debugging 10, refactoring 6, explaining 8). Every Python code
  sample was executed; PHP samples were lint-checked.
- **736 pairs mined from the author's own real projects** (railway-eticket,
  ecommerce-app, fleet-rental-erp-v2 — read-only, no secrets, no `.env`):
  "write this function" and "explain this code" pairs from 312 methods and
  112 routes. The "explain" outputs are template-generated from signatures
  and referenced models — accurate on structure, generic in wording.
- **0 public pairs in the shipped build.** `data/build_dataset.py` can
  optionally load `iamtarun/python_code_instructions_18k_alpaca`
  (`--include-public`, default cap 2000, `--seed-subset` caps at 200);
  that loader needs `pip install datasets` and a re-run — it was not
  executed in the build environment.

Dedup by SHA-256 of instruction+output removed 8 duplicates. The builder
asserts zero secret-pattern matches in the final dataset (verified: 0 hits).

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

- ✅ All Python files compile; unit tests pass (`python -m pytest tests/`).
- ✅ `train.py --dry-run` passes on the real 731-example dataset (config,
  dataset and prompts valid, no model loaded, nothing downloaded).
- ✅ Eval harness self-test 20/20 (dummy) and 0/20 on deliberately wrong
  outputs (the harness catches bad code).
- ✅ `serve.py` mock API tested end-to-end (health/models/chat/completions
  200, empty messages 422, no-model chat 503).
- ✅ **Full fine-tune HAS been run — on Kaggle, 2026-12-06** (see "Training
  run" above: 184/184 steps, ~16 min, train loss 0.211, val loss 0.224).
  It has not been re-run from this backported code yet — the backport makes
  the local code match what actually ran, and the next Kaggle run is the
  proof.
- ❌ No real GGUF conversion and no real-model inference quality measured
  yet — those happen after the adapter/merged model is downloaded from
  Kaggle outputs, on the user's machine.
- ❌ The 20-task eval harness has not been run on the fine-tuned model yet.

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
