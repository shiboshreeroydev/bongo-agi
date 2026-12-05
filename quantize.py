#!/usr/bin/env python3
"""Bongo-AGI v1.0 — merge the LoRA adapter into the base model and quantize
to GGUF (llama.cpp) for local / Ollama use.

Pipeline:
    1. Load the base model (Qwen/Qwen2.5-Coder-1.5B-Instruct) in fp16.
    2. Load the LoRA adapter trained by train.py and merge it into the base.
    3. Save the merged model, then convert it to GGUF with llama.cpp's
       convert_hf_to_gguf.py (if present). Otherwise this script prints the
       exact manual commands to run.

Usage:
    python quantize.py --base Qwen/Qwen2.5-Coder-1.5B-Instruct \
        --adapter output/bongo-agi-v1.0 --out output/bongo-agi-v1.0-Q4_K_M.gguf
    python quantize.py --base Qwen/Qwen2.5-Coder-1.5B-Instruct \
        --adapter output/bongo-agi-v1.0 --out output/bongo-agi-v1.0-Q8_0.gguf \
        --quant Q8_0
    python quantize.py --check-only --base ... --adapter ... --out ...

    # Or use the bash wrapper (same thing, one command):
    bash export_gguf.sh

VRAM / RAM guide — Bongo-AGI v1.0 is a ~1.5B-parameter model:

    +------------+---------------+---------------+---------------------------+
    | Hardware   | Q4_K_M (~1GB) | Q8_0 (~1.7GB) | Notes                     |
    +------------+---------------+---------------+---------------------------+
    | 8 GB GPU   | Yes, comfy    | Yes           | Q4_K_M leaves ~6 GB for |
    | (e.g. RTX  |               |               | context; Q8_0 fits but  |
    | 3060/4060) |               |               | leaves less KV headroom |
    +------------+---------------+---------------+---------------------------+
    | 12 GB GPU  | Yes           | Yes, comfy    | Either quant; 8k ctx OK |
    | (e.g. RTX  |               |               | on both                   |
    | 3060 12GB) |               |               |                           |
    +------------+---------------+---------------+---------------------------+
    | 16 GB GPU  | Yes           | Yes, comfy    | Either quant; 16k+ ctx  |
    | (e.g. RTX  |               |               | comfortable               |
    | 4060 Ti)   |               |               |                           |
    +------------+---------------+---------------+---------------------------+
    | CPU only   | Yes           | Yes           | Needs ~4 GB RAM (Q4) /  |
    | (8 GB RAM) |               | (tight)       | ~6 GB RAM (Q8); slower  |
    |            |               |               | but usable via llama.cpp|
    +------------+---------------+---------------+---------------------------+
    | CPU only   | Yes           | Yes           | Both fine; Q8_0 is the  |
    | (16 GB RAM)|               |               | quality pick on CPU     |
    +------------+---------------+---------------+---------------------------+

    Rule of thumb: Q4_K_M (~1 GB) is the default — near-full quality at
    1.5B scale and fast everywhere. Q8_0 (~1.7 GB) is slightly more
    accurate and still fits any 8 GB GPU or 16 GB RAM machine.
    Merging itself needs ~4-6 GB RAM (fp16 base) plus the adapter; run the
    merge on CPU if the GPU is small (use --device cpu).

No model weights are downloaded or loaded by --check-only.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

SUPPORTED_QUANTS = ("Q4_K_M", "Q8_0")
DEFAULT_QUANT = "Q4_K_M"


def fail(message: str, code: int = 2) -> int:
    print(f"ERROR: {message}", file=sys.stderr)
    return code


def check_paths(base: str, adapter: str, out: str) -> list[str]:
    """Validate the arguments/paths without loading any weights.

    Returns a list of problems (empty = OK). `base` may be a Hugging Face
    model id (e.g. Qwen/Qwen2.5-Coder-1.5B-Instruct) or a local directory.
    """
    problems: list[str] = []
    if not base:
        problems.append("--base is required (model id or local path)")
    is_local_path = base.startswith((".", "/", "~")) or os.path.exists(base)
    if is_local_path and not os.path.isdir(base):
        problems.append(f"base model directory not found: {base}")
    # Otherwise `base` is a Hugging Face model id (e.g.
    # "Qwen/Qwen2.5-Coder-1.5B-Instruct") — it cannot be validated offline,
    # so it is accepted here and resolved at load time.
    if not adapter:
        problems.append("--adapter is required (LoRA adapter directory)")
    elif not os.path.isdir(adapter):
        problems.append(f"adapter directory not found: {adapter}")
    else:
        adapter_cfg = os.path.join(adapter, "adapter_config.json")
        if not os.path.isfile(adapter_cfg):
            problems.append(
                f"adapter directory has no adapter_config.json: {adapter}\n"
                "  (did train.py finish and save the adapter there?)")
    if not out:
        problems.append("--out is required (output .gguf path)")
    elif not out.endswith(".gguf"):
        problems.append(f"--out should end in .gguf, got: {out}")
    # The output directory is created by the merge step if missing, so a
    # not-yet-existing output dir is fine; only a conflicting file is bad.
    out_dir = os.path.dirname(os.path.abspath(out))
    if os.path.exists(out_dir) and not os.path.isdir(out_dir):
        problems.append(f"output path is blocked by a file: {out_dir}")
    return problems


def find_converter() -> str | None:
    """Locate llama.cpp's convert_hf_to_gguf.py, if installed."""
    candidates = [
        shutil.which("convert_hf_to_gguf.py"),
        os.path.expanduser("~/llama.cpp/convert_hf_to_gguf.py"),
        os.path.expanduser("~/llama.cpp/convert-hf-to-gguf.py"),
        "/usr/local/bin/convert_hf_to_gguf.py",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    # Also honour an explicit env var.
    env_path = os.environ.get("LLAMA_CPP_CONVERT")
    if env_path and os.path.isfile(env_path):
        return env_path
    return None


def manual_commands(merged_dir: str, out: str, quant: str) -> str:
    """Exact commands to convert a merged model to GGUF by hand."""
    return (
        "# 1. Clone llama.cpp (once):\n"
        "git clone https://github.com/ggerganov/llama.cpp\n"
        "cd llama.cpp && cmake -B build && cmake --build build -j\n"
        "pip install -r requirements.txt\n\n"
        "# 2. Convert the merged model to GGUF and quantize:\n"
        f"python convert_hf_to_gguf.py {merged_dir} --outfile {out} --outtype {quant}\n\n"
        "#    (or, if convert wrote an f16 GGUF first, quantize it with:)\n"
        f"# ./build/bin/llama-quantize {out} {out} {quant}\n\n"
        "# 3. Test it:\n"
        f"./build/bin/llama-cli -m {out} -p \"Write a Python function to reverse a string.\"\n"
    )


def check_torchao() -> str | None:
    """Guard for the torchao / PEFT merge incompatibility.

    PEFT's merge dispatcher needs torchao > 0.16.0. The torchao shipped
    with some environments (e.g. Kaggle's preinstalled 0.10.0) is too old
    and makes merge_and_unload() fail with a cryptic dispatcher error.
    Returns an error message when the installed torchao is too old,
    otherwise None. torchao is not required at all for the merge, so
    removing it is also a valid fix.
    """
    try:
        from importlib.metadata import PackageNotFoundError, version
        installed = version("torchao")
    except Exception:
        return None  # torchao not installed — nothing to guard
    parts = [p for p in installed.split(".") if p.isdigit()]
    numbers = tuple(int(p) for p in parts[:3]) if parts else (0,)
    if numbers < (0, 16, 0):
        return (
            f"installed torchao {installed} is too old for PEFT's merge "
            "dispatcher (needs > 0.16.0) — the merge will fail. Fix it with "
            "one of:\n"
            "  pip uninstall -y torchao        # torchao is not needed for the merge\n"
            "  pip install -U \"torchao>=0.16.0\"\n"
            "or re-run with --allow-old-torchao to try anyway (not recommended).")
    return None


def merge_and_convert(base: str, adapter: str, out: str, quant: str,
                      device: str, allow_old_torchao: bool = False) -> int:
    if not allow_old_torchao:
        problem = check_torchao()
        if problem is not None:
            return fail(problem)
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        return fail(
            f"a dependency is missing: {exc}\n"
            "Install with: pip install torch transformers peft accelerate")

    print(f"Loading base model (fp16): {base} ...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            base, torch_dtype=torch.float16,
            device_map=device if device != "auto" else "auto",
            trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    except Exception as exc:
        return fail(
            f"could not load the base model ({base}). Check the model id/path "
            f"and your network access (Hugging Face). Details: {exc}")

    print(f"Loading LoRA adapter: {adapter} ...")
    try:
        model = PeftModel.from_pretrained(model, adapter)
    except Exception as exc:
        return fail(f"could not load the adapter ({adapter}). Details: {exc}")

    print("Merging adapter into the base model ...")
    try:
        model = model.merge_and_unload()
    except Exception as exc:
        return fail(f"merge failed. Details: {exc}")

    merged_dir = os.path.splitext(out)[0] + "-merged"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    print(f"Saving merged model to {merged_dir} ...")
    model.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    converter = find_converter()
    if converter is None:
        print("\nllama.cpp converter not found (convert_hf_to_gguf.py).")
        print("The merged model is saved and ready. Convert it with these "
              "exact commands:\n")
        print(manual_commands(merged_dir, out, quant))
        print(f"Merged model saved at: {os.path.abspath(merged_dir)}")
        return 0

    print(f"Converting to GGUF ({quant}) with {converter} ...")
    cmd = [sys.executable, converter, merged_dir,
           "--outfile", out, "--outtype", quant]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        return fail(
            f"GGUF conversion failed (exit {result.returncode}).\n"
            "The merged model is still saved — convert it manually:\n\n"
            + manual_commands(merged_dir, out, quant))
    print(f"\nDone. GGUF model: {os.path.abspath(out)} "
          f"({os.path.getsize(out) / 1e9:.2f} GB)")
    return 0


def check_only(base: str, adapter: str, out: str, quant: str) -> int:
    print("=== quantize.py --check-only (no weights loaded) ===")
    if quant not in SUPPORTED_QUANTS:
        return fail(f"--quant must be one of {SUPPORTED_QUANTS}, got: {quant}")
    problems = check_paths(base, adapter, out)
    if problems:
        print("Problems found:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 2
    converter = find_converter()
    print(f"base    : {base}")
    print(f"adapter : {adapter} (adapter_config.json present)")
    print(f"out     : {out}")
    if not os.path.isdir(os.path.dirname(os.path.abspath(out))):
        print("out dir : will be created by the merge step")
    print(f"quant   : {quant}")
    if converter:
        print(f"converter: {converter}")
    else:
        print("converter: llama.cpp convert_hf_to_gguf.py NOT found — "
              "merge would still run, then manual commands would be printed "
              "(see manual_commands() in this file).")
    print("CHECK-ONLY PASSED: arguments and paths are valid.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bongo-AGI v1.0 — merge LoRA adapter and quantize to GGUF.")
    parser.add_argument("--base", default="Qwen/Qwen2.5-Coder-1.5B-Instruct",
                        help="Base model id or local path "
                             "(default: Qwen/Qwen2.5-Coder-1.5B-Instruct)")
    parser.add_argument("--adapter", default="output/bongo-agi-v1.0",
                        help="LoRA adapter directory from train.py "
                             "(default: output/bongo-agi-v1.0)")
    parser.add_argument("--out", default="output/bongo-agi-v1.0-Q4_K_M.gguf",
                        help="Output .gguf path "
                             "(default: output/bongo-agi-v1.0-Q4_K_M.gguf)")
    parser.add_argument("--quant", default=DEFAULT_QUANT,
                        choices=SUPPORTED_QUANTS,
                        help="GGUF quantization (default: Q4_K_M)")
    parser.add_argument("--device", default="auto",
                        help="Device for the merge: auto, cpu or cuda "
                             "(default: auto; use cpu on small GPUs)")
    parser.add_argument("--allow-old-torchao", action="store_true",
                        help="Skip the torchao version guard (torchao < 0.16.0 "
                             "breaks PEFT's merge dispatcher; not recommended)")
    parser.add_argument("--check-only", action="store_true",
                        help="Validate paths/args only; load no weights")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.check_only:
        return check_only(args.base, args.adapter, args.out, args.quant)
    if args.quant not in SUPPORTED_QUANTS:
        return fail(f"--quant must be one of {SUPPORTED_QUANTS}, got: {args.quant}")
    problems = check_paths(args.base, args.adapter, args.out)
    if problems:
        print("Problems found:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 2
    return merge_and_convert(args.base, args.adapter, args.out,
                             args.quant, args.device,
                             allow_old_torchao=args.allow_old_torchao)


if __name__ == "__main__":
    sys.exit(main())
