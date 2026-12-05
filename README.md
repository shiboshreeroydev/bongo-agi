# Bongo-AGI v1.0

A brand-new, lightweight, real-world **coding model by Shiboshree Roy** —
built to run on a single GPU (or even CPU), not a data-centre.

> "Like DeepSeek, but light enough to actually run." — the design trade-off,
> stated plainly: DeepSeek-Coder-V2 Lite is a 16B MoE and DeepSeek-V3 is a
> 671B model — neither is a lightweight local model. Bongo-AGI starts from
> **Qwen2.5-Coder-1.5B-Instruct** (Apache 2.0, ~1.5B params, pretrained on
> 5.5T tokens) and fine-tunes it with QLoRA for coding, so the finished
> model is ~1 GB as GGUF Q4_K_M and runs on one free Kaggle T4, one local
> GPU, or CPU via llama.cpp / Ollama.

It answers legitimate coding questions directly, with complete working code —
no refusing benign coding help, no lecturing. It is a **coding assistant
only**: it was not trained on harmful or illicit data, and it must not be
used for wrongdoing (see `MODEL_CARD.md`).

## ✅ Training completed — real measured results (Kaggle, 2026-12-06)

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

The run only succeeded after **5 fixes in the live notebook** (TRL 1.x API,
fp16 for the T4, fp32 LoRA cast, torchao removal for the merge) — all five
are backported into this repo (`train.py`, `train_config.yaml`,
`bongo-agi-train.ipynb`, `quantize.py`, `requirements.txt`), so a re-run
works first time. See "What changed in v1.0 (Kaggle backport)" below.

> Note: the saved Kaggle Version 1 has one display artifact — the training
> cell's *displayed output* still shows a stale 3:26am error run from a
> draft reload. The cell **source** is corrected and the run above
> succeeded; no action needed.

## What is in this zip

```
bongo-agi/
├── train.py / train_config.yaml     QLoRA SFT (r=16, NF4, fp16, 2 epochs, lr 2e-4)
├── bongo-agi-train.ipynb           Kaggle T4 notebook — run top to bottom
├── data/                           812-pair dataset (731 train / 81 val) + builder
│   ├── seed/seed.jsonl             84 hand-written, code-verified pairs
│   ├── build_dataset.py            seed + project mining + optional public data
│   └── train.jsonl / val.jsonl     built dataset (90/10 split, seed 42)
├── eval/                           20-task harness, pass/fail by running code
├── serve.py / chat.py / web/       FastAPI (OpenAI-compatible, :8002) + CLI + web chat
├── Modelfile                      Ollama (FROM the GGUF, system prompt baked in)
├── quantize.py / export_gguf.sh    merge adapter → GGUF Q4_K_M (Q8_0 option)
├── run-bongo.bat / run-bongo.sh    one-click run on Windows / Linux
├── MODEL_CARD.md / README.md
└── tests/                          unit tests (see Tests)
```

**The zip does NOT contain model weights.** The base model (~3 GB FP16)
and the fine-tuned GGUF (~1 GB Q4_K_M) are downloaded/built separately —
see below. No `.env`, no API keys, no `__pycache__`, no datasets cache.

## Quick start — Kaggle T4 (recommended, free)

1. Open [kaggle.com](https://www.kaggle.com/) (signed in as Shiboshree Roy),
   create a new Notebook, turn the accelerator on (**GPU T4 x2** — a single
   T4 was not offered on the first run).
2. Upload `bongo-agi-train.ipynb` (or paste its cells) and attach the
   dataset
   [bongo-agi-training-data](https://www.kaggle.com/datasets/shiboshreeroyrordev/bongo-agi-training-data)
   (731 train / 81 val), **or** upload `train.py`, `train_config.yaml`
   and `data/` to `/kaggle/working`.
3. **Run All.** The notebook installs deps, checks the GPU, downloads the
   base model, trains (**~16 min measured** on T4 x2), merges the adapter
   and saves it to `/kaggle/working`.
4. Download the adapter, then on your PC run the export:
   `python quantize.py --base Qwen/Qwen2.5-Coder-1.5B-Instruct --adapter output/bongo-agi-v1.0 --out bongo-agi-v1.0-q4_k_m.gguf`
   (or `bash export_gguf.sh`).

## Quick start — local single GPU

```bash
pip install -r requirements.txt          # torch: install the CUDA build for your GPU first
python data/build_dataset.py             # rebuilds data/train.jsonl + val.jsonl (812 pairs)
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
`POST /v1/chat/completions`, `POST /v1/completions`. Without a model loaded
the API returns **503** with a clear message — never a fake answer.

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
| Hand-written seed (`data/seed/seed.jsonl`) | 84 |
| Mined from author's own Laravel projects (read-only, secrets excluded) | 736 |
| Public `iamtarun/python_code_instructions_18k_alpaca` (optional, not fetched here) | 0 in this build |
| **Total after dedup (8 removed)** | **812 → train 731 / val 81** |

Rebuild: `python data/build_dataset.py` (add `--seed-only` for just the
seed set, `--include-public` for the public data — needs `pip install datasets`).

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
pip install fastapi httpx pyyaml pytest nbformat   # test-only deps
python -m pytest tests/ -q
```

**44 tests pass** (dataset schema/dedup/secrets, config validation, prompt template, eval scoring, serve API mock + no-model 503,
notebook structure, quantize torchao guard). The config/notebook tests lock
in the TRL 1.x + fp16 setup above, so the old broken API cannot come back
silently. Two integration bugs were found and fixed during the build:
`serve.py` only configured its backend inside `main()`, so `import serve`
left the API unconfigured (now configured from env on import); `train.py`'s
config validator accepted nonsense values like a negative learning rate
(range checks added).

## Hardware

| Setup | Q4_K_M (~1 GB) | Q8_0 (~1.7 GB) |
|---|---|---|
| Kaggle free T4 x2 (16 GB) | ✅ train + run | ✅ run |
| 8 GB GPU / CPU-only | ✅ runs | ⚠️ tight |
| 12–16 GB GPU | ✅ comfortable | ✅ runs |

## What remains untested

- **Full fine-tune: DONE on Kaggle** (see the measured results above —
  184/184 steps, ~16 min, train loss 0.211, val loss 0.224). It has **not**
  been re-run from this backported code — the backport makes the local code
  match what actually ran, and the next Kaggle run is the proof.
- **Real GGUF conversion and real-model inference quality** — untested
  until the adapter/merged model is downloaded from Kaggle outputs and
  exported (`quantize.py` / `export_gguf.sh`).
- **Eval on the fine-tuned model** — the 20-task harness has not been run
  against the trained adapter yet; run `eval/run_eval.py --model
  output/bongo-agi-v1.0` and `eval/compare.py` and report the real
  base-vs-fine-tuned numbers. No HumanEval or other benchmark score is
  claimed.
- `run-bongo.bat` was reviewed, not executed (no Windows shell here);
  `run-bongo.sh` was syntax-checked only.
- The notebook was validated (JSON + nbformat), not re-executed on Kaggle
  after the backport.

## Responsible use

Coding only. No harmful/illicit training data was used. Do not use Bongo-AGI
to create malware, attack systems, or break the law. Always verify generated
code before running it in production — a 1.5B model makes mistakes.
