#!/usr/bin/env bash
# Bongo-AGI v1.0 — merge the LoRA adapter and export a GGUF model.
#
# Usage:
#   bash export_gguf.sh                       # default: Q4_K_M
#   bash export_gguf.sh Q8_0                  # Q8_0 instead
#   BASE=... ADAPTER=... OUT=... bash export_gguf.sh
#
# Steps: 1) merge LoRA adapter into the base model (quantize.py)
#        2) convert the merged model to GGUF (llama.cpp, via quantize.py)
#        3) copy the finished .gguf into output/ (Modelfile-ready)
#
# Requirements: python3, pip packages torch/transformers/peft/accelerate,
# and llama.cpp's convert_hf_to_gguf.py for the conversion step. If the
# converter is missing, quantize.py still merges the model and prints the
# exact manual commands to finish the conversion.
set -e

QUANT="${1:-Q4_K_M}"
BASE="${BASE:-Qwen/Qwen2.5-Coder-1.5B-Instruct}"
ADAPTER="${ADAPTER:-output/bongo-agi-v1.0}"
OUT="${OUT:-output/bongo-agi-v1.0-${QUANT}.gguf}"

echo "=== Bongo-AGI v1.0 — GGUF export ==="
echo "Base model : $BASE"
echo "Adapter    : $ADAPTER"
echo "Quant      : $QUANT"
echo "Output     : $OUT"
echo

echo "[1/3] Checking inputs ..."
python3 quantize.py --base "$BASE" --adapter "$ADAPTER" --out "$OUT" \
    --quant "$QUANT" --check-only

echo
echo "[2/3] Merging adapter + converting to GGUF ($QUANT) ..."
python3 quantize.py --base "$BASE" --adapter "$ADAPTER" --out "$OUT" \
    --quant "$QUANT"

echo
echo "[3/3] Copying finished GGUF into output/ ..."
mkdir -p output
cp -v "$OUT" "output/$(basename "$OUT")"
ls -lh "output/$(basename "$OUT")"

echo
echo "Done! GGUF model ready at: $OUT"
echo "Next: create an Ollama Modelfile (see README) or run it with llama.cpp:"
echo "  llama-cli -m $OUT -p \"Write a Python function to reverse a string.\""
