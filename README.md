# Bongo-AGI v1.0

A brand-new, lightweight, real-world **coding model by Shiboshree Roy** —
built to run on a single GPU (or even CPU), not a data-centre.

Bongo-AGI starts from **Qwen2.5-Coder-1.5B-Instruct** (Apache 2.0, ~1.5B params, pretrained on 5.5T tokens) and fine-tunes it with QLoRA for coding, so the finished model is ~1 GB as GGUF Q4_K_M and runs on one free Kaggle T4, one local GPU, or CPU via llama.cpp / Ollama.

It answers legitimate coding questions directly, with complete working code —
no refusing benign coding help, no lecturing. It is a **coding assistant
only**: it was not trained on harmful or illicit data, and it must not be
used for wrongdoing (see `MODEL_CARD.md`).

## Honest note: "Claude-style", not Claude

There is **no public model called "Claude Fable-5"**, and Bongo-AGI is not
Claude and does not equal Claude. A 1.5B model cannot match a frontier
model's capability — it will always be weaker on hard problems, long files,
and rare frameworks. What this build adds is Claude-**style workflow**
around the small model, which is what makes an assistant feel powerful in
daily use:

- **Agentic coding loop** (`agent.py`) — plan → write code → **run it** →
  read the error → fix → re-run, up to 5 times, instead of one-shot answers.
- **Project-aware context** (`repo.py`) — the model reads your project
  files before answering, so it writes code that fits your codebase.
- **Automatic learning** (`feedback.py` + `learn.py`) — when you correct
  the model's code, that correction becomes new training data, and the
  model is re-trained on it (only if the eval score does not drop).
- **Multi-file generation** — plan a file list first, then write each file.
- **Gradio demo** (`app.py`) — test the model in your browser, with
  thumbs-up/down and corrections wired into the learning loop.

The model is small; the workflow is what makes it useful. No benchmark
score is claimed anywhere that was not actually measured.

## ✅ Training completed — real measured results (Kaggle, 2026-12-06)

## Real-world fix v2 — 2026-12-07 (why the powered-up run kept dying)

The first v1.0 run worked. The powered-up run (19,299 pairs, 3 epochs, 6,514 steps) died twice — step 251, then step 645 — and **both times everything was lost, with no resume possible**. The root causes were not the model, they were the run setup:

1. **Interactive session, not a committed run.** Everything lived only in `/kaggle/working`. When an interactive session is cancelled, that folder is wiped. No code can save it afterwards.
2. **No resume.** The notebook called plain `trainer.train()` — a restart began at step 0 every time. `train.py --resume` existed but the notebook never used it.
3. **Eval/save every 100 steps.** On a 6,514-step run that is 65 evals of 1,930 val examples + 65 checkpoint writes — hours of extra work and a real timeout risk.
4. **GGUF was a separate manual step.** The 941 MB GGUF only ever existed in the dead live session, so it vanished with it. Same for the merged model.
5. **No dataset guard.** The notebook silently fell back to a 5-example seed set if no dataset was attached, and silently accepted the old 731-row dataset.

What v2 changes (`bongo-agi-train.ipynb` now 21 cells, `train.py`, `train_config.yaml`):
- **Run as "Save & Run All" (committed run)** — stated in the notebook header. A committed run saves `/kaggle/working` as a Version, so outputs survive.
- **Resume from the latest `checkpoint-*`** — in the notebook and in `train.py` (`find_latest_checkpoint()`, `--resume` now finds it explicitly and prints it).
- **Eval/save every 500 steps** (13 evals, not 65), `save_total_limit` 2.
- **Dataset guard** — refuses to run if the attached set has < 5,000 train rows (old set = 731, full set = 17,369).
- **GGUF export inside the notebook** (clone llama.cpp, convert F16, quantize Q4_K_M) writing to `/kaggle/working/output/`, with size + SHA-256 check.
- **Smoke test after merge** (the same 3 prompts as the first live test) and a final `results_summary.json` manifest listing every artifact with size + SHA-256.
- **Gradio demo + Hugging Face upload** are in the notebook as guarded optional steps (only run if you set them), so they can never fail a training run.

Verified locally 2026-12-07: 33 tests pass (`test_notebook`, `test_config_prompt`, `test_dataset`, `test_quantize`), `train.py --dry-run` passes, notebook JSON validates, resume helper returns the highest checkpoint. The full 9–10 h training run itself has **not** been started yet — it needs a free GPU (the Army prototype was holding Kaggle's only GPU) and the new 19,299-pair dataset attached on Kaggle.

The first real training run **succeeded on Kaggle** (run 02:44–04:04 +06,
notebook [bongo-agi-train](https://www.kaggle.com/code/shiboshreeroyrordev/bongo-agi-train),
Version 1 "Bongo-AGI v1.0 trained"; dataset
[bongo-agi-training-data](https://www.kaggle.com/datasets/shiboshreeroyrordev/bongo-agi-training-data),
731 train / 81 val):

| | Measured |
|---|---|
| Accelerator | GPU **T4 x2** (single T4 was not offered), Tesla T4 15.6 GB VRAM |
| PyTorch | 2.11.0+cu130 · transformers 5.20.2 · trl 1.19.0 |
| Steps | **184 / 184** (2 epochs) |
| Wall time | **961 s (~16 min)** — not the ~90 min originally estimated |
| Final train loss | **0.211111** |
| Final val loss | **0.223795** (eval_loss 0.22379453480243683) |
| Mean token accuracy | **0.939864** |
| Artifacts (3.2 GiB in notebook outputs) | LoRA adapter + tokenizer in `output/bongo-agi-v1.0`; merged model in `/kaggle/working/bongo-agi-v1.0-merged` |
| GGUF export | `bongo-agi-v1.0-q4_k_m.gguf`, **986,048,192 bytes (941 MB)**, via F16 + llama-quantize |

The run only succeeded after **5 fixes in the live notebook** (TRL 1.x API,
fp16 for the T4, fp32 LoRA cast, torchao removal for the merge) — all five
are backported into this repo (`train.py`, `train_config.yaml`,
`bongo-agi-train.ipynb`, `quantize.py`, `requirements.txt`), so a re-run
works first time. See "What changed in v1.0 (Kaggle backport)" below.

> Note: the saved Kaggle Version 1 has one display artifact — the training
> cell's *displayed output* still shows a stale 3:26am error run from a
> draft reload. The cell **source** is corrected and the run above
> succeeded; no action needed.

**Live test, same Kaggle session (~04:57 +06):** the merged model answered
3/3 prompts with correct, complete working code — a Python prime-number
function with correct test cases, a Laravel route + controller using
`paginate(10)`, and a JavaScript 300 ms debounce function. Total generation
time 14.2 s, no errors.

## What's new in this build (same v1.0, made more powerful)

| Feature | File | What it does |
|---|---|---|
| Agentic coding loop | `agent.py` | Plan → write → run sandboxed → fix → re-run (max 5 iterations). Tools: `write_file`, `read_file`, `run_command` (allow-list: python3, php, node, pytest, ls, cat — no `rm`, no sudo, no network). 30 s run timeout, working-dir jail. `python agent.py "write a prime checker" --dir ./work --run "python3 main.py"`; `--multi` for multi-file. |
| Project-aware context | `repo.py` | Ranks your project files by keyword overlap with the task and loads the top 5 (8,000-char budget) into the prompt. Read-only; never reads `.env`, `storage/`, `vendor/`, `node_modules/`, `.git/`. |
| Automatic learning | `feedback.py` + `learn.py` | Every exchange is logged; thumbs-up/down and — most importantly — your **corrections** are saved as new instruction pairs in `data/learned/learned.jsonl` (dedup + secret scan). `learn.py` top-up trains the existing adapter on learned pairs only (1 epoch, max 50 steps, lr 1e-4, same fp16/T4-safe settings) and **only promotes the new adapter if the 20-task eval score does not drop** — otherwise the old adapter stays and the new one is kept aside as `-rejected`. Weekly path: `learn-and-retrain.ipynb` (15 cells, Kaggle, attach the `bongo-agi-learned-data` dataset). |
| Multi-file generation | `agent.py` (`parse_file_plan`) | The agent plans a file list first (a ````plan` block or JSON list), then writes each file in turn. |
| Gradio demo | `app.py` | Browser chat UI with three backends (HF merged model, Ollama, GGUF), `--share` for a public link, feedback wired into the learning loop. See "Test it in your browser" below. |
| Bigger training | `data/` + `train_config.yaml` | Dataset grew 812 → **19,299 pairs** (see Dataset). Config strengthened to **3 epochs, LoRA r=32/alpha=64** (was 2 epochs, r16/alpha32). Base model is now swappable via one setting, `base_model_id` (a 3B base can be tried later by changing only that value). **Not yet trained** — the next Kaggle run is ~9–10 h (see below). |

## What is in this zip

```
bongo-agi/
├── train.py / train_config.yaml     QLoRA SFT (r=32, NF4, fp16, 3 epochs, lr 2e-4)
├── bongo-agi-train.ipynb           Kaggle T4 notebook — run top to bottom
├── data/                           19,299-pair dataset (17,369 train / 1,930 val) + builder
│   ├── seed/seed.jsonl             184 hand-written, code-verified pairs
│   ├── build_dataset.py            seed + project mining + full public data
│   ├── train.jsonl / val.jsonl     built dataset (90/10 split, seed 42)
│   └── learned/learned.jsonl       created automatically by the learning loop
├── eval/                           20-task harness, pass/fail by running code
├── agent.py / repo.py              agentic loop + project-aware retriever
├── feedback.py / learn.py          learning loop + eval-gated top-up training
├── learn-and-retrain.ipynb         weekly re-train notebook (Kaggle)
├── app.py                          Gradio demo (HF / Ollama / GGUF backends)
├── serve.py / chat.py / web/       FastAPI (OpenAI-compatible, :8002) + CLI + web chat
├── Modelfile                      Ollama (FROM the GGUF, system prompt baked in)
├── quantize.py / export_gguf.sh    merge adapter → GGUF Q4_K_M (Q8_0 option)
├── run-bongo.bat / run-bongo.sh    one-click run on Windows / Linux
├── MODEL_CARD.md / README.md
└── tests/                          unit tests (see Tests)
```

**The zip does NOT contain model weights.** The base model (~3 GB FP16)
and the fine-tuned GGUF (~1 GB Q4_K_M) are downloaded/built separately —
see below. No `.env`, no API keys, no `__pycache__`, no datasets cache,
no `data/logs/` (runtime logs only).

## Quick start — Kaggle T4 (recommended, free)

1. Open [kaggle.com](https://www.kaggle.com/) (signed in as Shiboshree Roy),
   create a new Notebook, turn the accelerator on (**GPU T4 x2** — a single
   T4 was not offered on the first run).
2. Create a new private Kaggle dataset from this repo's `data/train.jsonl`,
   `data/val.jsonl`, `train.py` and `train_config.yaml`, and attach it to
   the notebook — the notebook picks up any attached `train.jsonl` /
   `val.jsonl` automatically. (The old dataset
   [bongo-agi-training-data](https://www.kaggle.com/datasets/shiboshreeroyrordev/bongo-agi-training-data)
   holds the first run's 731/81 pairs; the new files are the 17,369/1,930
   set — attach the new ones for the stronger run.)
3. Upload `bongo-agi-train.ipynb` (or paste its cells) and **Run All**.
4. **Time — read this first:** the full run is **~9–10 hours**
   (17,369 train examples × 3 epochs / effective batch 8 = 6,514 steps at
   the first run's measured 5.2 s/step). That is about a third of Kaggle's
   free 30 h/week GPU quota. Run it as a committed **"Save & Run All"**
   background run, not an interactive session you watch. For a quick trial
   first: `train.py --max-steps 50` (or the notebook's dry-run path).
5. Download the adapter, then on your PC run the export:
   `python quantize.py --base Qwen/Qwen2.5-Coder-1.5B-Instruct --adapter output/bongo-agi-v1.0 --out bongo-agi-v1.0-q4_k_m.gguf`
   (or `bash export_gguf.sh`).

## Quick start — local single GPU

```bash
pip install -r requirements.txt          # torch: install the CUDA build for your GPU first
python data/build_dataset.py --include-public   # rebuilds data/train.jsonl + val.jsonl (19,299 pairs)
python train.py                          # QLoRA run, saves adapter to output/bongo-agi-v1.0
python quantize.py --base Qwen/Qwen2.5-Coder-1.5B-Instruct \
    --adapter output/bongo-agi-v1.0 --out bongo-agi-v1.0-q4_k_m.gguf
```

Tiny check first (no GPU, no weights — proves the pipeline is wired up):

```bash
python train.py --dry-run                # config + dataset + prompts valid
python eval/run_eval.py --offline-dummy  # harness self-test (20/20 = harness works)
BONGO_MOCK=1 python serve.py            # mock API on http://127.0.0.1:8002
```

## Run it (after export)

```bash
# Ollama
ollama create bongo-agi -f Modelfile    # needs bongo-agi-v1.0-q4_k_m.gguf next to it
ollama run bongo-agi

# or one-click (checks Ollama/llama-server, starts the API on :8002)
run-bongo.bat                            # Windows
bash run-bongo.sh                        # Linux

# or directly
python serve.py                          # API: http://127.0.0.1:8002, web UI at /
python chat.py                           # CLI chat ( --mock for a no-weights test)
```

API is OpenAI-compatible: `GET /health`, `GET /v1/models`,
`POST /v1/chat/completions`, `POST /v1/completions`, plus
`POST /v1/feedback` (rating / correction for the learning loop). Without a
model loaded the API returns **503** with a clear message — never a fake
answer.

## Test it in your browser — Gradio demo (`app.py`)

```bash
# On Kaggle, in the same session after training (public link you can open):
python app.py --share
#   -> prints a https://....gradio.live link; open it in your browser.

# On your PC, with Ollama running the model:
ollama create bongo-agi -f Modelfile
python app.py --backend ollama            # http://127.0.0.1:7860

# With the GGUF file directly:
python app.py --backend gguf --model ./bongo-agi-v1.0-q4_k_m.gguf

# With the merged HF model:
python app.py --backend hf --model ./bongo-agi-v1.0-merged
```

The demo has thumbs-up / thumbs-down and a "correct this answer" box on
every reply — corrections are saved through `feedback.py` into the learning
loop (dedup + secret scan, same as everywhere else). If the model path or
backend is missing, the app shows a clear error instead of a fake answer.

## The agentic loop (`agent.py`)

```bash
# Single file, run it until it passes:
python agent.py "write a Python function that checks if a number is prime, with tests" \
    --dir ./work --entry main.py --run "python3 main.py"

# Multi-file project:
python agent.py "build a tiny Flask todo API with tests" --dir ./work --multi
```

How it works: the agent asks the model for a plan, writes the code, runs
your `--run` command in a sandboxed subprocess (30 s timeout, working-dir
jail, command allow-list), reads the error output, asks the model to fix
it, and re-runs — up to 5 iterations. It stops early when the run exits 0.
The model backend is the local API (`serve.py` on :8002 by default), so
the loop works with any backend `serve.py` can load — or the Gradio app's
backends. `repo.py` can be used alongside it to load the most relevant
project files into the prompt first.

## Automatic learning — how it works end-to-end

```
use  →  correct  →  learn  →  re-train  →  better
```

1. **Use** the model (API, CLI, Gradio, or the agent). Every exchange is
   logged to `data/logs/exchanges.jsonl`.
2. **Correct** it when it is wrong: thumbs-down, or paste your corrected
   code (Gradio "correct this answer", `chat.py` `[c]orrect`, or
   `POST /v1/feedback`). The correction is saved as a new instruction pair
   (your prompt → your corrected code) in `data/learned/learned.jsonl` —
   **only after dedup and a secret scan** (a correction containing a
   password, API key or `APP_KEY` is blocked, never saved).
3. **Learn**: `python learn.py --adapter output/bongo-agi-v1.0` top-up
   trains the existing adapter on the learned pairs only (1 epoch, max 50
   steps, lr 1e-4, same fp16/T4-safe settings as the main run).
4. **Eval-gated promotion**: `learn.py` runs the 20-task eval on the old
   adapter and on the new one. **The new adapter only replaces the old one
   if its score does not drop.** If it drops, the old adapter stays and the
   new one is kept aside as `output/bongo-agi-v1.0-learned-rejected`. No
   silent regressions. (`--dry-run` prints the plan without training;
   `--no-eval` never auto-promotes unless you also pass `--force-promote`.)
5. **Weekly**: `learn-and-retrain.ipynb` does the same on Kaggle — attach
   a `bongo-agi-learned-data` dataset holding `data/learned/learned.jsonl`,
   run `learn.py`, let the eval gate decide. Run it once a week once you
   have a handful of learned pairs (fewer than 3 pairs → it tells you so
   and stops).

## Evaluate it (after training)

```bash
python eval/run_eval.py --model output/bongo-agi-v1.0        # fine-tuned score
python eval/run_eval.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct  # base score
python eval/compare.py base.json tuned.json                   # side-by-side table
```

Report those numbers. Do **not** quote the dummy 20/20 as a model score —
it only proves the harness works. No HumanEval score is claimed anywhere.

## Dataset

| Source | Pairs |
|---|---|
| Hand-written seed (`data/seed/seed.jsonl`) | **184** (84 original + 100 new, all code-verified) |
| Mined from author's own Laravel projects (read-only, secrets excluded) | **728** (736 mined − 8 duplicates) |
| Public `iamtarun/python_code_instructions_18k_alpaca` (Apache-2.0) | **18,387** (18,612 available − 50 duplicate instructions − 105 secret-pattern rows dropped) |
| **Total after dedup** | **19,299 → train 17,369 / val 1,930** (90/10, seed 42) |

Seed categories now: Python 45, PHP/Laravel 48, JavaScript 27, SQL 25,
debugging 18, refactoring 13, explaining 8. All 31 new Python blocks ran
clean; all 39 new PHP blocks pass `php -l` (3 are class-method excerpts,
same convention as v1.0).

**Spot-check of the public data (honest):** a random sample of 50 public
Python examples: **45 compile clean, 32 executed clean** out of 34 that
could be run, 2 execution failures, 16 skipped (heavy deps like
tensorflow, network, files, interactive input, or Python 2-era `print`
statements). The public set is noisy in places — a few snippets are
incomplete or Python 2 code. Only this 50-row sample was executed; the
other ~18k rows were schema-checked and secret-scanned, not run.

Rebuild: `python data/build_dataset.py --include-public`
(add `--seed-only` for just the seed set; the builder drops secret-pattern
rows instead of aborting, and dedups public rows by instruction hash).

## What changed in v1.0 (Kaggle backport, 2026-12-06)

The first real run needed 5 fixes live on Kaggle. All five are now in this
repo, so a re-run works first time:

1. **TRL 1.x API** — `SFTConfig` rejects `warmup_ratio` (use `warmup_steps=5`)
   and `max_seq_length` was renamed/removed (use `max_length`). The
   notebook's unpinned install pulled trl 1.19.0 / transformers 5.20.2.
   `train.py`, the notebook, and `train_config.yaml` now use the 1.x API;
   `requirements.txt` floors trl to `>=1.0,<2` and transformers to `>=5.0,<6`.
2. **T4 is compute capability 7.5: bf16 GEMM/autocast fails** — the 4-bit
   compute dtype and autocast switched from bf16 to **fp16**
   (`train_config.yaml`, `train.py`, notebook).
3. **GradScaler cannot unscale bf16 grads** — the model is loaded with
   `dtype=torch.float16`.
4. **"Attempting to unscale FP16 gradients"** — the trainable (LoRA) weights
   are cast to **float32** before `trainer.train()` (standard QLoRA setup:
   fp32 LoRA + fp16 base + fp16 autocast + GradScaler).
5. **Merge: torchao 0.10.0 incompatible with PEFT's dispatcher** (needs
   >0.16.0) — the notebook removes torchao in the install cell and guards
   the merge cell; `quantize.py` now refuses to merge with an old torchao
   (clear error + fix commands, `--allow-old-torchao` to override);
   `requirements.txt` pins `torchao>=0.16.0`.

## Tests

```bash
pip install -r requirements.txt
python -m pytest tests/ -q
```

**157 tests pass** (dataset schema/dedup/secrets + built-dataset counts,
config validation incl. `base_model_id` resolution, prompt template, eval
scoring, serve API mock + no-model 503, notebook structure, quantize
torchao guard, agent loop + repo retriever with mock backends,
feedback/learn incl. the eval-gate promotion rule, Gradio app backends +
feedback wiring). The config/notebook tests lock in the TRL 1.x + fp16
setup above, so the old broken API cannot come back silently.

## Hardware

| Setup | Q4_K_M (~1 GB) | Q8_0 (~1.7 GB) |
|---|---|---|
| Kaggle free T4 x2 (16 GB) | ✅ train + run | ✅ run |
| 8 GB GPU / CPU-only | ✅ runs | ⚠️ tight |
| 12–16 GB GPU | ✅ comfortable | ✅ runs |

## What remains untested

- **The strengthened re-train has NOT run yet** — 3 epochs, r32/alpha64,
  19,299 pairs, ~9–10 h on Kaggle T4 x2. The config and notebook are ready;
  the run itself is the next step.
- **Eval on the fine-tuned model** — the 20-task harness has not been run
  against the trained adapter yet; run `eval/run_eval.py --model
  output/bongo-agi-v1.0` and `eval/compare.py` and report the real
  base-vs-fine-tuned numbers. No HumanEval or other benchmark score is
  claimed.
- **The learning loop has no real learned pairs yet** — `learn.py`'s
  top-up and eval gate are tested with mocks; the first real top-up needs
  a few user corrections saved in `data/learned/learned.jsonl`.
- **Gradio app not launched live here** (no model weights in this VM) —
  backends and feedback wiring are tested with mocks; the first live launch
  is on Kaggle (`--share`) or the PC (Ollama backend).
- `run-bongo.bat` was reviewed, not executed (no Windows shell here);
  `run-bongo.sh` was syntax-checked only.
- The agent loop was tested with a mock model backend; its first run
  against the real model is still to be done.

## Responsible use

Coding only. No harmful/illicit training data was used. Do not use Bongo-AGI
to create malware, attack systems, or break the law. Always verify generated
code before running it in production — a 1.5B model makes mistakes.
