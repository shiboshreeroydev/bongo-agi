@echo off
REM Bongo-AGI v1.0 — one-click launcher (Windows)
REM Starts the local server on http://127.0.0.1:8002
REM If no model is present it prints the exact export/quantize command and exits.
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ============================================
echo  Bongo-AGI v1.0 — starting server
echo ============================================

REM --- 1. Python check ---
python --version >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Python was not found on PATH.
  echo Install Python 3.10+ from https://www.python.org/downloads/ and retry.
  pause
  exit /b 1
)

REM --- 2. Model check ---
if not exist "bongo-agi-v1.0-q4_k_m.gguf" (
  if not exist "bongo-agi-v1.0\config.json" (
    echo [ERROR] No Bongo-AGI model found.
    echo.
    echo Expected one of:
    echo   bongo-agi-v1.0-q4_k_m.gguf   (quantized GGUF, preferred)
    echo   bongo-agi-v1.0\             (merged HF model directory)
    echo.
    echo To build it, run the training/export step first:
    echo   python train.py
    echo   python quantize.py
    echo.
    echo Or, to test the API/UI without any weights, run:
    echo   set BONGO_MOCK=1 ^&^& python serve.py
    echo.
    pause
    exit /b 1
  )
)

REM --- 3. Dependencies check ---
python -c "import fastapi, uvicorn" >nul 2>&1
if errorlevel 1 (
  echo [INFO] Installing server dependencies...
  pip install -r requirements.txt
  if errorlevel 1 (
    echo [ERROR] pip install failed. Check the output above and retry.
    pause
    exit /b 1
  )
)

REM --- 4. Ollama (optional, informational) ---
where ollama >nul 2>&1
if errorlevel 1 (
  echo [INFO] Ollama not found — using the built-in server (llama-cpp / transformers).
  echo        Ollama is optional. To use it instead: install from https://ollama.com
  echo        then run:  ollama create bongo-agi -f Modelfile ^&^& ollama run bongo-agi
) else (
  echo [INFO] Ollama found. This launcher uses the built-in server on port 8002.
  echo        To use Ollama instead:  ollama create bongo-agi -f Modelfile ^&^& ollama run bongo-agi
)

REM --- 5. Start server ---
echo [INFO] Starting Bongo-AGI server on http://127.0.0.1:8002
echo        Web UI: http://127.0.0.1:8002/   (or open web\index.html)
echo        Press Ctrl+C to stop.
echo.
python serve.py --host 127.0.0.1 --port 8002
pause
