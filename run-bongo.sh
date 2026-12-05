#!/usr/bin/env bash
# Bongo-AGI v1.0 — one-click launcher (Linux)
# Starts the local server on http://127.0.0.1:8002
# If no model is present it prints the exact export/quantize command and exits.
set -euo pipefail
cd "$(dirname "$0")"

echo "============================================"
echo " Bongo-AGI v1.0 — starting server"
echo "============================================"

# --- 1. Python check ---
if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] python3 was not found on PATH."
  echo "Install Python 3.10+ (e.g. sudo apt install python3 python3-pip) and retry."
  exit 1
fi

# --- 2. Model check ---
if [[ ! -f "bongo-agi-v1.0-q4_k_m.gguf" && ! -f "bongo-agi-v1.0/config.json" ]]; then
  echo "[ERROR] No Bongo-AGI model found."
  echo
  echo "Expected one of:"
  echo "  bongo-agi-v1.0-q4_k_m.gguf   (quantized GGUF, preferred)"
  echo "  bongo-agi-v1.0/             (merged HF model directory)"
  echo
  echo "To build it, run the training/export step first:"
  echo "  python3 train.py"
  echo "  python3 quantize.py"
  echo
  echo "Or, to test the API/UI without any weights, run:"
  echo "  BONGO_MOCK=1 python3 serve.py"
  echo
  exit 1
fi

# --- 3. Dependencies check ---
if ! python3 -c "import fastapi, uvicorn" 2>/dev/null; then
  echo "[INFO] Installing server dependencies..."
  python3 -m pip install -r requirements.txt
fi

# --- 4. Ollama (optional, informational) ---
if ! command -v ollama >/dev/null 2>&1; then
  echo "[INFO] Ollama not found — using the built-in server (llama-cpp / transformers)."
  echo "       Ollama is optional. To use it instead: install from https://ollama.com"
  echo "       then run:  ollama create bongo-agi -f Modelfile && ollama run bongo-agi"
else
  echo "[INFO] Ollama found. This launcher uses the built-in server on port 8002."
  echo "       To use Ollama instead:  ollama create bongo-agi -f Modelfile && ollama run bongo-agi"
  # Make sure the Ollama daemon is up in case the user switches to it later.
  if ! ollama list >/dev/null 2>&1; then
    echo "[INFO] Ollama daemon is not responding; starting it in the background..."
    nohup ollama serve >/dev/null 2>&1 &
    sleep 2
  fi
fi

# --- 5. Start server ---
echo "[INFO] Starting Bongo-AGI server on http://127.0.0.1:8002"
echo "       Web UI: http://127.0.0.1:8002/   (or open web/index.html)"
echo "       Press Ctrl+C to stop."
echo
exec python3 serve.py --host 127.0.0.1 --port 8002
