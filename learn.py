#!/usr/bin/env python3
"""Bongo-AGI v1.0 — top-up training on user-corrected (learned) pairs.

This is the *training* half of the self-learning loop. The *capture*
half is feedback.py: it saves the user's corrected code as instruction
pairs in data/learned/learned.jsonl. This script continues training the
existing LoRA adapter on those pairs ONLY — it never touches the full
731-example training set, so a top-up is small and fast (1 epoch,
--max-steps 50 by default, lr 1e-4).

THE PROMOTION RULE (headline rule — eval-gated, no exceptions)
------------------------------------------------------------
The new adapter replaces the old one ONLY if it scores at least as well
as the old one on the 20-task eval (eval/run_eval.py scoring):

    new_score >= old_score   ->  PROMOTE: new adapter replaces the old one
    new_score <  old_score   ->  REJECT: old adapter is kept, the new one
                                 is moved to a "-rejected" directory, and
                                 the reason (both scores) is reported.

Skipping the eval (--no-eval) NEVER auto-promotes: the new adapter just
stays in --out until you re-run with the eval or pass --force-promote
explicitly. A top-up that made the model worse must never silently
become the served model.

Usage:
    python learn.py --adapter output/bongo-agi-v1.0 \\
        --learned data/learned/learned.jsonl
    python learn.py --adapter output/bongo-agi-v1.0 --dry-run
    python learn.py --adapter output/bongo-agi-v1.0 --no-eval
    python learn.py --adapter output/bongo-agi-v1.0 --no-eval --force-promote
    python learn.py --adapter output/bongo-agi-v1.0 --max-steps 20 --lr 5e-5

Notes:
- Loads the SAME train_config.yaml and reuses train.py's config loading /
  validation (load_config, validate_config, load_jsonl) and its fp16 /
  T4-safe settings (fp16 compute, model dtype fp16, fp32 LoRA cast).
- Needs a CUDA GPU and the base-model weights, like train.py. --dry-run
  validates config + learned file and prints the plan with no model load.
- If learned.jsonl is missing or has fewer than 3 pairs, the script stops
  gracefully with a clear message (there is nothing worth training on yet).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import traceback
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import train  # noqa: E402  (reuses load_config / validate_config / load_jsonl)
import run_eval  # noqa: E402  (reuses load_tasks / extract_code / run_one_task)

from feedback import MIN_LEARNED_PAIRS  # noqa: E402

DEFAULT_ADAPTER = "output/bongo-agi-v1.0"
DEFAULT_LEARNED = ROOT / "data" / "learned" / "learned.jsonl"
DEFAULT_OUT = "output/bongo-agi-v1.0-learned"
TOP_UP_EPOCHS = 1
TOP_UP_MAX_STEPS = 50
TOP_UP_LR = 1e-4


# ---------------------------------------------------------------------------
# Eval scoring (reuses eval/run_eval.py)
# ---------------------------------------------------------------------------

def generate_with_adapter(adapter_path: str, base_model: str,
                          prompts: list[str], max_new_tokens: int = 256,
                          system_prompt: str | None = None) -> list[str]:
    """Generate raw outputs for each prompt using base model + LoRA adapter.

    Heavy: needs transformers + torch + peft and the model weights.
    Kept as its own function so tests can pass a fake generator instead.
    """
    try:
        import torch
        from peft import PeftModel
        from transformers import (AutoModelForCausalLM, AutoTokenizer,
                                  BitsAndBytesConfig)
    except ImportError as exc:
        print(f"ERROR: adapter eval needs transformers/torch/peft: {exc}",
              file=sys.stderr)
        sys.exit(2)
    system_prompt = system_prompt or train.SYSTEM_PROMPT
    compute_dtype = torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype, bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model, quantization_config=bnb_config, dtype=torch.float16,
        device_map="auto", trust_remote_code=True)
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    outputs: list[str] = []
    for prompt in prompts:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        text = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                 do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        outputs.append(tok.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
    return outputs


def score_adapter(adapter_path: str, base_model: str,
                  generate_fn: Callable[[list[str]], list[str]] | None = None,
                  timeout: int = 15,
                  system_prompt: str | None = None) -> dict:
    """Score one adapter on the 20-task eval. Returns pass counts + details.

    Reuses run_eval.load_tasks / extract_code / run_one_task, so the gate
    measures exactly what eval/run_eval.py measures. `generate_fn` (a
    callable taking the task prompts and returning raw outputs) exists so
    tests can score without loading weights; the default generates with
    the real base model + adapter.
    """
    tasks = run_eval.load_tasks()
    prompts = [t["prompt"] for t in tasks]
    if generate_fn is None:
        def generate_fn(prompts: list[str]) -> list[str]:  # noqa: F811
            return generate_with_adapter(adapter_path, base_model, prompts,
                                         system_prompt=system_prompt)
    raw_outputs = generate_fn(prompts)
    results = {"adapter": adapter_path, "pass_count": 0, "total": len(tasks),
               "tasks": []}
    for task, raw in zip(tasks, raw_outputs):
        code = run_eval.extract_code(raw, task["language"])
        passed, detail = run_eval.run_one_task(code, task["test"], timeout)
        results["tasks"].append({
            "id": task["id"], "language": task["language"],
            "passed": passed, "error": "" if passed else detail,
        })
        results["pass_count"] += int(passed)
    results["pass_at_1"] = results["pass_count"] / max(1, results["total"])
    return results


# ---------------------------------------------------------------------------
# Promotion / rejection
# ---------------------------------------------------------------------------

def promote_adapter(old_path: str | Path, new_path: str | Path) -> str:
    """Replace the old adapter with the new one.

    The previous adapter is kept at <old>-previous (not deleted), so a
    bad promotion can still be rolled back by hand. Returns the new
    adapter's final path (== old_path).
    """
    old_path, new_path = Path(old_path), Path(new_path)
    backup = Path(str(old_path) + "-previous")
    if backup.exists():
        shutil.rmtree(backup)
    if old_path.exists():
        shutil.move(str(old_path), str(backup))
    shutil.move(str(new_path), str(old_path))
    return str(old_path)


def reject_adapter(new_path: str | Path) -> str:
    """Move a rejected new adapter to <new>-rejected. Returns that path."""
    new_path = Path(new_path)
    rejected = Path(str(new_path) + "-rejected")
    if rejected.exists():
        shutil.rmtree(rejected)
    shutil.move(str(new_path), str(rejected))
    return str(rejected)


def evaluate_gate(old_adapter: str, new_adapter: str, base_model: str,
                  scorer: Callable[..., dict] | None = None) -> dict:
    """Run the eval gate: score old vs new adapter, promote or reject.

    THE RULE: promote only if new_score >= old_score. Otherwise keep the
    old adapter and move the new one to a "-rejected" directory.

    Returns {"promoted": bool, "old_score": int, "new_score": int,
             "total": int, "reason": str, "final_path": str}.
    `scorer` defaults to score_adapter; tests pass a fake scorer.
    """
    scorer = scorer or score_adapter
    old_results = scorer(old_adapter, base_model)
    new_results = scorer(new_adapter, base_model)
    old_score = old_results["pass_count"]
    new_score = new_results["pass_count"]
    total = old_results["total"]
    if new_score >= old_score:
        final = promote_adapter(old_adapter, new_adapter)
        return {
            "promoted": True,
            "old_score": old_score, "new_score": new_score, "total": total,
            "reason": (f"new adapter scored {new_score}/{total} vs old "
                       f"{old_score}/{total} — equal or better, promoted."),
            "final_path": final,
        }
    final = reject_adapter(new_adapter)
    return {
        "promoted": False,
        "old_score": old_score, "new_score": new_score, "total": total,
        "reason": (f"new adapter scored {new_score}/{total} vs old "
                   f"{old_score}/{total} — WORSE, rejected. Old adapter kept."),
        "final_path": final,
    }


# ---------------------------------------------------------------------------
# Top-up training (reuses train.py's config + fp16/T4-safe setup)
# ---------------------------------------------------------------------------

def run_top_up(cfg: dict, args: argparse.Namespace) -> int:
    """Continue training the existing adapter on the learned pairs only."""
    train.check_environment()

    try:
        import torch
        from datasets import Dataset
        from peft import PeftModel
        from transformers import (AutoModelForCausalLM, AutoTokenizer,
                                  BitsAndBytesConfig)
        from trl import SFTTrainer, SFTConfig
    except ImportError as exc:
        print(f"ERROR: a training dependency is missing: {exc}\n"
              "Install the stack with:\n"
              "  pip install torch transformers trl peft bitsandbytes accelerate datasets",
              file=sys.stderr)
        return 2

    problems = train.validate_config(cfg)
    if problems:
        print("ERROR: invalid config:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 2

    try:
        learned_rows = train.load_jsonl(args.learned)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    system_prompt = cfg.get("system_prompt", train.SYSTEM_PROMPT)
    print(f"Loading tokenizer: {cfg['base_model']} ...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"],
                                                  trust_remote_code=True)
    except Exception as exc:
        print(f"ERROR: could not load the base model tokenizer: {exc}",
              file=sys.stderr)
        return 2
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def to_text(example: dict) -> dict:
        return {"text": train.build_prompt_with_tokenizer(
            example, tokenizer, system_prompt)}

    learned_ds = Dataset.from_list(learned_rows).map(
        to_text, remove_columns=Dataset.from_list(learned_rows).column_names,
        desc="Formatting learned pairs")

    # --- Base model (4-bit NF4, fp16 compute — same T4-safe setup as train.py)
    compute_dtype = (torch.bfloat16
                     if str(cfg.get("bnb_4bit_compute_dtype", "float16")).lower()
                     == "bfloat16" else torch.float16)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=cfg.get("bnb_4bit_use_double_quant", True),
    )
    print(f"Loading base model in 4-bit NF4: {cfg['base_model']} ...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            cfg["base_model"], quantization_config=bnb_config,
            dtype=torch.float16, device_map="auto", trust_remote_code=True)
    except Exception as exc:
        print(f"ERROR: could not load the base model weights: {exc}",
              file=sys.stderr)
        return 2
    model.config.use_cache = False

    # --- Continue from the EXISTING adapter (this is what makes it a top-up)
    print(f"Loading existing adapter: {args.adapter} ...")
    try:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=True)
    except Exception as exc:
        print(f"ERROR: could not load the adapter at {args.adapter}: {exc}",
              file=sys.stderr)
        return 2

    trainer_kwargs = dict(
        output_dir=args.out,
        per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(cfg["gradient_accumulation_steps"]),
        num_train_epochs=TOP_UP_EPOCHS,
        learning_rate=args.lr,
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        logging_steps=int(cfg.get("logging_steps", 10)),
        save_steps=int(cfg.get("save_steps", 100)),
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
        max_steps=args.max_steps,
    )
    training_args = SFTConfig(**trainer_kwargs)
    trainer = SFTTrainer(model=model, args=training_args,
                         train_dataset=learned_ds, peft_config=None,
                         processing_class=tokenizer)

    # fp32 LoRA cast (required with fp16 + GradScaler) — same as train.py.
    for _name, _param in trainer.model.named_parameters():
        if _param.requires_grad:
            _param.data = _param.data.to(torch.float32)
    print("LoRA weights cast to float32 (fp16 base + fp16 autocast + GradScaler).")

    print(f"Starting top-up training on {len(learned_rows)} learned pairs "
          f"({TOP_UP_EPOCHS} epoch, max {args.max_steps} steps, lr {args.lr}) ...")
    try:
        result = trainer.train()
    except Exception:
        print("ERROR: top-up training failed.", file=sys.stderr)
        traceback.print_exc()
        return 1

    print(f"Saving top-up adapter + tokenizer to {args.out} ...")
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"Top-up done: {getattr(result, 'global_step', 'n/a')} steps, "
          f"train loss {getattr(result, 'training_loss', 'n/a')}")
    return 0


# ---------------------------------------------------------------------------
# Dry run / plan
# ---------------------------------------------------------------------------

def load_learned_or_report(learned_path: str) -> tuple[list[dict] | None, str]:
    """Load the learned pairs. Returns (rows, message).

    rows is None when there is nothing trainable (missing file or too few
    pairs); the message explains why, for a graceful stop.
    """
    if not os.path.isfile(learned_path):
        return None, (
            f"No learned pairs yet: {learned_path} does not exist.\n"
            "Collect user corrections first (serve.py /v1/feedback or "
            "chat.py [c]orrect), then re-run learn.py.")
    try:
        rows = train.load_jsonl(learned_path)
    except ValueError as exc:
        return None, f"Learned file is invalid: {exc}"
    if len(rows) < MIN_LEARNED_PAIRS:
        return None, (
            f"Only {len(rows)} learned pair(s) in {learned_path} — need at "
            f"least {MIN_LEARNED_PAIRS} to top-up train. Collect a few more "
            "corrections first.")
    return rows, f"{len(rows)} learned pair(s) in {learned_path}."


def dry_run(cfg: dict, args: argparse.Namespace) -> int:
    """Validate config + learned file and print the plan. No model load."""
    print("=== Bongo-AGI learn.py dry run (no model, no GPU, no downloads) ===")
    problems = train.validate_config(cfg)
    if problems:
        print("ERROR: invalid config:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 2
    print(f"Config OK: {args.config}")
    print(f"  base_model : {cfg['base_model']}")
    print(f"  LoRA       : r={cfg['lora']['r']} alpha={cfg['lora']['alpha']} "
          f"dropout={cfg['lora']['dropout']}")
    print(f"  4-bit      : NF4, compute dtype {cfg.get('bnb_4bit_compute_dtype')}")
    print(f"  fp16       : {cfg.get('fp16')} (T4-safe; LoRA cast to fp32)")

    rows, message = load_learned_or_report(args.learned)
    if rows is None:
        print(message)
        return 2
    print(f"Learned set OK: {message}")

    print("--- plan ---")
    print(f"  adapter (old) : {args.adapter}")
    print(f"  learned file  : {args.learned} ({len(rows)} pairs)")
    print(f"  output (new)  : {args.out}")
    print(f"  top-up        : {TOP_UP_EPOCHS} epoch, max {args.max_steps} steps, "
          f"lr {args.lr} — learned pairs ONLY, full training set untouched")
    if args.no_eval:
        print("  eval gate     : SKIPPED (--no-eval); "
              + ("new adapter WILL be force-promoted (--force-promote)."
                 if args.force_promote else
                 "new adapter will NOT be promoted without eval "
                 "(pass --force-promote to override)."))
    else:
        print("  eval gate     : 20-task eval, old vs new adapter; "
              "promote only if new_score >= old_score, else reject "
              "to <out>-rejected and keep the old adapter.")
    print("DRY RUN PASSED: config and learned file are valid. "
          "No model was loaded and nothing was downloaded.")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bongo-AGI v1.0 — top-up training on learned pairs "
                    "(eval-gated promotion).")
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER,
                        help="Path to the existing LoRA adapter to continue "
                             "from (default: output/bongo-agi-v1.0)")
    parser.add_argument("--learned", default=str(DEFAULT_LEARNED),
                        help="Learned-pairs JSONL file "
                             "(default: data/learned/learned.jsonl)")
    parser.add_argument("--out", default=DEFAULT_OUT,
                        help="Where the new adapter is written "
                             "(default: output/bongo-agi-v1.0-learned)")
    parser.add_argument("--config", default="train_config.yaml",
                        help="Path to the YAML training config "
                             "(default: train_config.yaml)")
    parser.add_argument("--max-steps", type=int, default=TOP_UP_MAX_STEPS,
                        help=f"Cap top-up training at N steps "
                             f"(default: {TOP_UP_MAX_STEPS})")
    parser.add_argument("--lr", type=float, default=TOP_UP_LR,
                        help=f"Top-up learning rate (default: {TOP_UP_LR})")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate config + learned file and print the "
                             "plan; loads no model and needs no GPU")
    parser.add_argument("--no-eval", action="store_true",
                        help="Skip the eval gate (new adapter is NOT "
                             "promoted unless --force-promote is passed)")
    parser.add_argument("--force-promote", action="store_true",
                        help="With --no-eval only: promote the new adapter "
                             "without an eval score. Use with care.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = train.load_config(args.config)

    if args.dry_run:
        return dry_run(cfg, args)

    problems = train.validate_config(cfg)
    if problems:
        print("ERROR: invalid config:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 2

    rows, message = load_learned_or_report(args.learned)
    if rows is None:
        print(message)
        return 2
    print(f"Learned set: {message}")

    if not os.path.isdir(args.adapter):
        print(f"ERROR: adapter not found: {args.adapter}", file=sys.stderr)
        return 2

    rc = run_top_up(cfg, args)
    if rc != 0:
        return rc

    # --- Eval gate ---------------------------------------------------------
    if args.no_eval:
        if args.force_promote:
            final = promote_adapter(args.adapter, args.out)
            print("WARNING: promoted WITHOUT eval (--no-eval --force-promote). "
                  f"New adapter is now at {final} "
                  f"(previous adapter kept at {final}-previous).")
        else:
            print("Eval skipped (--no-eval). New adapter NOT promoted — it "
                  f"stays at {args.out}. Re-run with the eval gate, or pass "
                  "--force-promote to promote it without a score.")
        return 0

    print("Running the eval gate: scoring old vs new adapter "
          "(20 tasks each) ...")
    gate = evaluate_gate(args.adapter, args.out, cfg["base_model"])
    print(f"Eval gate: old {gate['old_score']}/{gate['total']} vs "
          f"new {gate['new_score']}/{gate['total']}")
    print(gate["reason"])
    if gate["promoted"]:
        print(f"Promoted: new adapter is now at {gate['final_path']} "
              f"(previous adapter kept at {gate['final_path']}-previous).")
    else:
        print(f"Rejected: new adapter moved to {gate['final_path']}. "
              "Old adapter unchanged — nothing was deployed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
