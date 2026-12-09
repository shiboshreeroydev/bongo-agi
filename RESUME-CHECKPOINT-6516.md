# Bongo-AGI v1.0 — Resume from checkpoint-6516 (no retraining)

Chosen by the user on 2026-12-09 16:13 +06: **resume, merge + GGUF only, no retrain.**

## What already happened

- Powered-up training (Version 3, Kaggle, GPU T4 x2) **finished**: 6,516 steps / 3 epochs,
  train loss 0.4625, val loss 0.5601, mean token accuracy **85.30%**.
- It failed only at the merge step: `Can't find 'adapter_config.json' at
  '/kaggle/working/output/bongo-agi-v1.0'` — the adapter lives inside the
  checkpoint folders, not in the output root.
- Surviving outputs (38 files / 704.72 MB): checkpoint-6000, checkpoint-6500,
  **checkpoint-6516** (each with adapter_config.json + adapter_model.safetensors
  147.77 MB + tokenizer files), plus training_summary.json. No merged model, no GGUF yet.

## The fix (done 2026-12-09)

1. **New resume notebook** `bongo-agi-resume-merge-gguf.ipynb` (16 cells, nbformat-valid,
   all code cells compile): no training cell at all. It locates checkpoint-6516 under
   `/kaggle/input/`, merges it into Qwen/Qwen2.5-Coder-1.5B-Instruct, smoke-tests 3 prompts,
   exports GGUF Q4_K_M to `/kaggle/working/output/`, and writes `results_summary.json`.
   Expected run: ~20-40 min on T4 x2, Internet ON, committed run ("Save & Run All").
2. **Original training notebook patched** `bongo-agi-train.ipynb` cell 11 (merge):
   it now resolves the adapter from the **latest checkpoint-* folder first**,
   falling back to the output root only if that has adapter_config.json, and
   raises a clear error if neither exists. This is the bug that killed Version 3,
   so a future full re-run will not fail the same way.

## How the resume runs on Kaggle

1. Download checkpoint-6516 adapter files from the Version 3 outputs
   (device browser, signed in as shiboshreeroyrordev):
   `adapter_config.json`, `adapter_model.safetensors`,
   `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`.
   Skip `optimizer.pt`, `rng_state.pth`, `scheduler.pt`, `scaler.pt` — not needed for merge.
2. Upload those files as a private Kaggle dataset, e.g. `bongo-agi-checkpoint-6516`
   (or, in the new notebook editor, try Add Data → previous notebook output first).
3. Create a new notebook from `bongo-agi-resume-merge-gguf.ipynb`,
   attach the checkpoint dataset/input, set GPU T4 x2, Internet ON, **Save & Run All**.
4. When it finishes, **Save Version** so the GGUF persists, then download
   `bongo-agi-v1.0-q4_k_m.gguf` (~941 MB, check size + SHA-256 in results_summary.json).
5. Next (after GGUF exists): Gradio demo + Hugging Face upload to
   `shiboshreeroy/bongo-agi-v1.0`, as the user confirmed on 2026-12-06.

## Local PC fallback (if Kaggle resume stalls)

On the Windows PC, with the checkpoint-6516 folder downloaded next to the repo:

```bat
REM from the bongo-agi folder, with Python + torch/transformers/peft installed
python quantize.py --base Qwen/Qwen2.5-Coder-1.5B-Instruct --adapter checkpoint-6516 --out output\bongo-agi-v1.0-Q4_K_M.gguf --quant Q4_K_M --device cpu
```

`quantize.py` already loads the adapter from whatever folder you pass with
`--adapter`, so pointing it at `checkpoint-6516` is the correct resume.
Then: `ollama create bongo-agi -f Modelfile` with the .gguf next to Modelfile,
then `ollama run bongo-agi`.
