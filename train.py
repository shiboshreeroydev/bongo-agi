#!/usr/bin/env python3
"""Bongo-AGI v1.0 — QLoRA supervised fine-tuning (SFT) trainer.

Base model: Qwen/Qwen2.5-Coder-1.5B-Instruct (Apache 2.0, ~1.5B params).
Method: QLoRA (4-bit NF4 base + LoRA adapters) via TRL SFTTrainer,
PEFT, bitsandbytes, transformers and accelerate.

Usage:
    python train.py --config train_config.yaml
    python train.py --config train_config.yaml --dataset data/train.jsonl
    python train.py --config train_config.yaml --max-steps 5        # tiny test run
    python train.py --config train_config.yaml --resume              # resume from latest checkpoint
    python train.py --config train_config.yaml --output-dir output/my-run

    # Test the pipeline WITHOUT weights / GPU (validates config + dataset +
    # prompt building only):
    python train.py --config train_config.yaml --dataset /tmp/tiny.jsonl --dry-run

Dataset format (JSONL, one example per line):
    {"instruction": str, "input": str, "output": str, "category": str}
"input" may be "" when the instruction is self-contained.

Notes:
- The validation split is held out BEFORE training (see train_config.yaml:
  `val_file`, or a `val_split_ratio` hold-out of the training file).
- This script needs a CUDA GPU and the base-model weights. If either is
  missing it exits with a clear message instead of a bare traceback.
- No model weights are downloaded by --dry-run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

SYSTEM_PROMPT = (
    "You are Bongo-AGI, a coding assistant by Shiboshree Roy. "
    "Answer coding questions directly with complete working code."
)


# ---------------------------------------------------------------------------
# Config / dataset helpers (no heavy imports needed here)
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    """Load the YAML training config. Raises a readable error if unusable."""
    try:
        import yaml
    except ImportError:
        print("ERROR: PyYAML is not installed. Install it with: pip install pyyaml",
              file=sys.stderr)
        sys.exit(2)
    if not os.path.isfile(path):
        print(f"ERROR: config file not found: {path}", file=sys.stderr)
        sys.exit(2)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or not cfg:
        print(f"ERROR: config file is empty or invalid YAML: {path}", file=sys.stderr)
        sys.exit(2)
    return cfg


def resolve_base_model(cfg: dict) -> str | None:
    """Resolve the base-model id for a config.

    `base_model_id` is the single swappable setting and wins when present;
    `base_model` is the legacy key and is used only as a fallback.
    Returns None when neither key holds a string.
    """
    base = cfg.get("base_model_id")
    if isinstance(base, str) and base:
        return base
    legacy = cfg.get("base_model")
    if isinstance(legacy, str) and legacy:
        return legacy
    return None


def validate_config(cfg: dict) -> list[str]:
    """Check the required keys/types. Returns a list of problems (empty = OK)."""
    problems: list[str] = []
    required = {
        "base_model_id": str, "output_dir": str, "train_file": str,
        "learning_rate": (int, float), "num_train_epochs": (int, float),
        "per_device_train_batch_size": int, "gradient_accumulation_steps": int,
        "max_length": int, "seed": int,
    }
    for key, types in required.items():
        if key not in cfg:
            problems.append(f"missing required key: {key}")
        elif not isinstance(cfg[key], types):
            problems.append(f"key {key!r} must be {types}, got {type(cfg[key]).__name__}")
    # `base_model` is the legacy key: optional, but must be a string if present.
    if "base_model" in cfg and not isinstance(cfg["base_model"], str):
        problems.append(
            f"key 'base_model' must be str, got {type(cfg['base_model']).__name__}")
    lora = cfg.get("lora")
    if not isinstance(lora, dict):
        problems.append("missing or invalid 'lora' section")
    else:
        for key in ("r", "alpha", "dropout", "target_modules"):
            if key not in lora:
                problems.append(f"missing lora key: {key}")
        mods = lora.get("target_modules")
        if isinstance(mods, list):
            expected = {"q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"}
            if set(mods) != expected:
                problems.append(
                    f"lora.target_modules should be all projections {sorted(expected)}, "
                    f"got {mods}")
    if cfg.get("load_in_4bit") is not True:
        problems.append("load_in_4bit must be true for QLoRA")
    if str(cfg.get("bnb_4bit_quant_type", "")).lower() != "nf4":
        problems.append("bnb_4bit_quant_type must be 'nf4' for QLoRA")
    # Range checks — presence/type alone would accept nonsense values.
    lr = cfg.get("learning_rate")
    if isinstance(lr, (int, float)) and not (0 < lr <= 1):
        problems.append(f"learning_rate must be in (0, 1], got {lr}")
    epochs = cfg.get("num_train_epochs")
    if isinstance(epochs, (int, float)) and epochs < 1:
        problems.append(f"num_train_epochs must be >= 1, got {epochs}")
    seq = cfg.get("max_length")
    if isinstance(seq, int) and seq <= 0:
        problems.append(f"max_length must be > 0, got {seq}")
    if "max_seq_length" in cfg:
        problems.append(
            "config uses 'max_seq_length', which TRL 1.x removed — "
            "rename it to 'max_length'")
    if "warmup_ratio" in cfg:
        problems.append(
            "config uses 'warmup_ratio', which TRL 1.x SFTConfig rejects — "
            "use 'warmup_steps' instead")
    warmup_steps = cfg.get("warmup_steps")
    if warmup_steps is not None and (not isinstance(warmup_steps, int)
                                     or warmup_steps < 0):
        problems.append(f"warmup_steps must be an int >= 0, got {warmup_steps}")
    if cfg.get("bf16") is True and cfg.get("fp16") is True:
        problems.append("bf16 and fp16 must not both be true")
    for key in ("per_device_train_batch_size", "gradient_accumulation_steps"):
        value = cfg.get(key)
        if isinstance(value, int) and value < 1:
            problems.append(f"{key} must be >= 1, got {value}")
    return problems


def load_jsonl(path: str) -> list[dict]:
    """Load a JSONL dataset file, validating the expected schema."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"dataset file not found: {path}")
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{i}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{i}: each line must be a JSON object")
            for key in ("instruction", "output"):
                if key not in row or not isinstance(row[key], str) or not row[key].strip():
                    raise ValueError(
                        f"{path}:{i}: missing or empty required field {key!r}")
            row.setdefault("input", "")
            row.setdefault("category", "general")
            if not isinstance(row["input"], str):
                raise ValueError(f"{path}:{i}: 'input' must be a string")
            rows.append(row)
    if not rows:
        raise ValueError(f"dataset file is empty: {path}")
    return rows


def build_prompt(example: dict, system_prompt: str = SYSTEM_PROMPT) -> str:
    """Render one example with the Qwen chat template (tokenizer-free).

    Mirrors tokenizer.apply_chat_template() for the Qwen2.5 chat format, so
    --dry-run can validate prompt building without loading a tokenizer.
    The assistant reply is included as the training target, followed by
    the end-of-turn token.
    """
    user_text = example["instruction"].strip()
    if example.get("input"):
        user_text += "\n\n" + example["input"].strip()
    return (
        "<|im_start|>system\n" + system_prompt + "<|im_end|>\n"
        "<|im_start|>user\n" + user_text + "<|im_end|>\n"
        "<|im_start|>assistant\n" + example["output"].strip() + "<|im_end|>\n"
    )


def build_prompt_with_tokenizer(example: dict, tokenizer, system_prompt: str) -> str:
    """Same as build_prompt(), but via the model's own chat template when available."""
    user_text = example["instruction"].strip()
    if example.get("input"):
        user_text += "\n\n" + example["input"].strip()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": example["output"].strip()},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False)
    except Exception:
        return build_prompt(example, system_prompt)


# ---------------------------------------------------------------------------
# Dry run: validate config + dataset + prompt building, no weights, no GPU
# ---------------------------------------------------------------------------

def dry_run(cfg: dict, args: argparse.Namespace) -> int:
    print("=== Bongo-AGI dry run (no model, no GPU, no downloads) ===")
    problems = validate_config(cfg)
    if problems:
        print("ERROR: invalid config:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 2
    print(f"Config OK: {args.config}")
    print(f"  base_model : {resolve_base_model(cfg)}")
    print(f"  output_dir : {args.output_dir or cfg['output_dir']}")
    print(f"  LoRA       : r={cfg['lora']['r']} alpha={cfg['lora']['alpha']} "
          f"dropout={cfg['lora']['dropout']}")
    print(f"  4-bit      : NF4, compute dtype {cfg.get('bnb_4bit_compute_dtype')}")
    print(f"  epochs     : {cfg['num_train_epochs']}, lr {cfg['learning_rate']}, "
          f"batch {cfg['per_device_train_batch_size']} x "
          f"accum {cfg['gradient_accumulation_steps']}, "
          f"max_len {cfg['max_length']}")

    train_path = args.dataset or cfg.get("train_file", "data/train.jsonl")
    try:
        train_rows = load_jsonl(train_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"Train set OK: {len(train_rows)} examples from {train_path}")

    val_path = cfg.get("val_file")
    val_rows: list[dict] = []
    if val_path and os.path.isfile(val_path):
        try:
            val_rows = load_jsonl(val_path)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(f"Val set OK: {len(val_rows)} examples from {val_path} (held out before training)")
    else:
        ratio = float(cfg.get("val_split_ratio", 0.05))
        n_val = max(1, int(len(train_rows) * ratio))
        val_rows = train_rows[-n_val:]
        train_rows = train_rows[:-n_val]
        print(f"Val set: no val file found; held out last {n_val} examples "
              f"({ratio:.0%}) -> train {len(train_rows)}, val {len(val_rows)}")

    # Prompt building check (tokenizer-free).
    system_prompt = cfg.get("system_prompt", SYSTEM_PROMPT)
    sample = build_prompt(train_rows[0], system_prompt)
    assert "<|im_start|>system" in sample and system_prompt in sample
    assert train_rows[0]["instruction"] in sample
    assert train_rows[0]["output"] in sample
    assert sample.endswith("<|im_end|>\n")
    print("Prompt building OK (Qwen chat template, system + user + assistant turns)")
    print("--- sample rendered prompt (first example) ---")
    print(sample)
    print("--- end sample ---")
    if args.max_steps is not None:
        print(f"Note: --max-steps {args.max_steps} would cap the real run.")
    print("DRY RUN PASSED: config, dataset and prompts are valid. "
          "No model was loaded and nothing was downloaded.")
    return 0


# ---------------------------------------------------------------------------
# Real training
# ---------------------------------------------------------------------------

def check_environment() -> None:
    """Fail cleanly (no bare traceback) when GPU / weights can't be reached."""
    try:
        import torch
    except ImportError:
        print("ERROR: PyTorch is not installed. Install the training stack first:\n"
              "  pip install torch transformers trl peft bitsandbytes accelerate datasets",
              file=sys.stderr)
        sys.exit(2)
    if not torch.cuda.is_available():
        print("ERROR: No CUDA GPU detected (torch.cuda.is_available() is False).\n"
              "Bongo-AGI QLoRA training needs a GPU — a free Kaggle T4 works.\n"
              "Use --dry-run to validate the config and dataset without a GPU,\n"
              "or run the Kaggle notebook bongo-agi-train.ipynb instead.",
              file=sys.stderr)
        sys.exit(2)
    print(f"GPU detected: {torch.cuda.get_device_name(0)} "
          f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")


def train(cfg: dict, args: argparse.Namespace) -> int:
    check_environment()

    # Heavy imports only after the environment check, so a missing stack
    # still produces the clean message above.
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import (AutoModelForCausalLM, AutoTokenizer,
                                  BitsAndBytesConfig)
        # TRL 1.x API (verified on Kaggle: trl 1.19.0, transformers 5.20.2).
        # SFTConfig rejects 'warmup_ratio' and 'max_seq_length' — this
        # script uses warmup_steps / max_length instead.
        from trl import SFTTrainer, SFTConfig
    except ImportError as exc:
        print(f"ERROR: a training dependency is missing: {exc}\n"
              "Install the stack with:\n"
              "  pip install torch transformers trl peft bitsandbytes accelerate datasets\n"
              "and make sure trl>=1.0 and transformers>=5.0 are installed "
              "(older TRL/transformers use a different SFT API).",
              file=sys.stderr)
        return 2

    problems = validate_config(cfg)
    if problems:
        print("ERROR: invalid config:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 2

    output_dir = args.output_dir or cfg["output_dir"]
    system_prompt = cfg.get("system_prompt", SYSTEM_PROMPT)
    base_model = resolve_base_model(cfg)
    train_path = args.dataset or cfg.get("train_file", "data/train.jsonl")

    try:
        train_rows = load_jsonl(train_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    val_path = cfg.get("val_file")
    if val_path and os.path.isfile(val_path):
        try:
            val_rows = load_jsonl(val_path)
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
    else:
        ratio = float(cfg.get("val_split_ratio", 0.05))
        n_val = max(1, int(len(train_rows) * ratio))
        val_rows, train_rows = train_rows[-n_val:], train_rows[:-n_val]
        print(f"No val file found; held out last {n_val} examples as validation.")
    print(f"Train: {len(train_rows)} examples | Val: {len(val_rows)} examples "
          f"(held out before training)")

    # --- Tokenizer ---------------------------------------------------------
    print(f"Loading tokenizer: {base_model} ...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    except Exception as exc:
        print(f"ERROR: could not load the base model tokenizer "
              f"({base_model}). Check the model name and your network "
              f"access (Hugging Face). Details: {exc}", file=sys.stderr)
        return 2
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def to_text(example: dict) -> dict:
        return {"text": build_prompt_with_tokenizer(example, tokenizer, system_prompt)}

    train_ds = Dataset.from_list(train_rows).map(
        to_text, remove_columns=Dataset.from_list(train_rows).column_names,
        desc="Formatting train prompts")
    val_ds = Dataset.from_list(val_rows).map(
        to_text, remove_columns=Dataset.from_list(val_rows).column_names,
        desc="Formatting val prompts")

    # --- Model (4-bit NF4 QLoRA) -------------------------------------------
    # T4 (compute capability 7.5) has no bf16 GEMM/autocast: the compute
    # dtype must be fp16, and the model itself is loaded in fp16 — bf16
    # grads also cannot be unscaled by GradScaler (see the fp32 LoRA cast
    # before trainer.train() below).
    compute_dtype = (torch.bfloat16
                     if str(cfg.get("bnb_4bit_compute_dtype", "float16")).lower() == "bfloat16"
                     else torch.float16)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=cfg.get("bnb_4bit_use_double_quant", True),
    )
    print(f"Loading base model in 4-bit NF4: {base_model} ...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            base_model, quantization_config=bnb_config,
            dtype=torch.float16,
            device_map="auto", trust_remote_code=True)
    except Exception as exc:
        print(f"ERROR: could not load the base model weights "
              f"({base_model}). Check the model name, your network "
              f"access, and that the GPU has enough memory. Details: {exc}",
              file=sys.stderr)
        return 2
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=int(cfg["lora"]["r"]),
        lora_alpha=int(cfg["lora"]["alpha"]),
        lora_dropout=float(cfg["lora"]["dropout"]),
        target_modules=list(cfg["lora"]["target_modules"]),
        bias=cfg["lora"].get("bias", "none"),
        task_type=cfg["lora"].get("task_type", "CAUSAL_LM"),
    )

    # --- Training arguments (TRL 1.x SFTConfig) ------------------------------
    trainer_kwargs = dict(
        output_dir=output_dir,
        per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(cfg["gradient_accumulation_steps"]),
        num_train_epochs=float(cfg["num_train_epochs"]),
        learning_rate=float(cfg["learning_rate"]),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        logging_steps=int(cfg.get("logging_steps", 10)),
        save_steps=int(cfg.get("save_steps", 100)),
        eval_strategy=cfg.get("eval_strategy", "steps"),
        eval_steps=int(cfg.get("eval_steps", 100)),
        save_total_limit=int(cfg.get("save_total_limit", 3)),
        warmup_steps=int(cfg.get("warmup_steps", 5)),
        weight_decay=float(cfg.get("weight_decay", 0.0)),
        max_grad_norm=float(cfg.get("max_grad_norm", 0.3)),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        optim=cfg.get("optim", "paged_adamw_8bit"),
        bf16=bool(cfg.get("bf16", False)),
        fp16=bool(cfg.get("fp16", True)),
        report_to=cfg.get("report_to", "none"),
        dataloader_num_workers=int(cfg.get("dataloader_num_workers", 2)),
        group_by_length=bool(cfg.get("group_by_length", True)),
        seed=int(cfg.get("seed", 42)),
        max_length=int(cfg["max_length"]),
        packing=bool(cfg.get("packing", False)),
    )
    if args.max_steps is not None:
        trainer_kwargs["max_steps"] = args.max_steps
        print(f"Tiny run: capping training at {args.max_steps} steps.")

    training_args = SFTConfig(**trainer_kwargs)
    trainer = SFTTrainer(model=model, args=training_args,
                         train_dataset=train_ds, eval_dataset=val_ds,
                         peft_config=peft_config,
                         processing_class=tokenizer)

    # --- fp32 LoRA cast (required with fp16 + GradScaler) --------------------
    # GradScaler cannot unscale bf16/fp16 gradients: the trainable (LoRA)
    # weights must be float32 while the frozen 4-bit base stays fp16.
    # Standard QLoRA setup: fp32 LoRA + fp16 base + fp16 autocast + GradScaler.
    # Verified on the first real Kaggle run — without this, training fails
    # with "Attempting to unscale FP16 gradients".
    for _name, _param in trainer.model.named_parameters():
        if _param.requires_grad:
            _param.data = _param.data.to(torch.float32)
    print("LoRA weights cast to float32 (fp16 base + fp16 autocast + GradScaler).")

    # --- Train ---------------------------------------------------------------
    print("Starting QLoRA training ...")
    try:
        result = trainer.train(resume_from_checkpoint=args.resume or None)
    except Exception:
        print("ERROR: training failed. The traceback below is the underlying "
              "cause; common fixes: lower max_length, check GPU memory, "
              "and confirm the dataset files are valid.", file=sys.stderr)
        traceback.print_exc()
        return 1

    # --- Evaluate + save -----------------------------------------------------
    print("Evaluating on the held-out validation split ...")
    eval_metrics = trainer.evaluate()
    final_loss = None
    for key in ("eval_loss", "loss"):
        if key in eval_metrics:
            final_loss = eval_metrics[key]
            break
    train_loss = None
    if result is not None:
        train_loss = getattr(result, "training_loss", None)
        if train_loss is None and hasattr(result, "metrics"):
            train_loss = result.metrics.get("train_loss")

    print(f"Saving LoRA adapter + tokenizer to {output_dir} ...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("\n================ Bongo-AGI v1.0 training summary ================")
    print(f"Base model   : {base_model}")
    print(f"Output path  : {os.path.abspath(output_dir)}")
    print(f"Train steps  : {getattr(result, 'global_step', 'n/a')}")
    print(f"Train loss   : {train_loss if train_loss is not None else 'n/a'}")
    print(f"Val loss     : {final_loss if final_loss is not None else 'n/a'}")
    print(f"Eval metrics : {eval_metrics}")
    print("Next steps   : merge + quantize with")
    print(f"  python quantize.py --base {base_model} "
          f"--adapter {output_dir} --out output/bongo-agi-v1.0-Q4_K_M.gguf")
    print("================================================================")
    return 0


# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bongo-AGI v1.0 — QLoRA SFT trainer "
                    "(Qwen2.5-Coder-1.5B-Instruct).")
    parser.add_argument("--config", default="train_config.yaml",
                        help="Path to the YAML training config "
                             "(default: train_config.yaml)")
    parser.add_argument("--dataset", default=None,
                        help="Override the training JSONL file "
                             "(default: train_file from the config)")
    parser.add_argument("--output-dir", default=None,
                        help="Override output_dir from the config")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Cap training at N steps (tiny-run support)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from the latest checkpoint in output_dir")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate config + dataset + prompt building only; "
                             "loads no model and needs no GPU")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.dry_run:
        return dry_run(cfg, args)
    return train(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
