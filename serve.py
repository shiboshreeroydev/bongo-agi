#!/usr/bin/env python3
"""Bongo-AGI v1.0 — local inference server.

OpenAI-compatible FastAPI server for the Bongo-AGI coding model
(base: Qwen/Qwen2.5-Coder-1.5B-Instruct, fine-tuned by Shiboshree Roy).

Endpoints
---------
GET  /health                    liveness + model availability
GET  /v1/models                 list the loaded model
POST /v1/chat/completions       OpenAI chat completions
POST /v1/completions            legacy text completions

Model loading (lazy, on first request that needs it)
----------------------------------------------------
Env vars:
  BONGO_MODEL    path to a .gguf file, or a Hugging Face model directory.
                 Default: ./bongo-agi-v1.0-q4_k_m.gguf (GGUF) if it exists,
                 else ./bongo-agi-v1.0 (merged HF model).
  BONGO_BACKEND  auto | llama-cpp | transformers | mock
                 auto: .gguf -> llama-cpp, anything else -> transformers.
  BONGO_MOCK     1 = mock mode: no weights needed, returns a canned coding
                 answer so the API, web UI and CLI can be tested.
  BONGO_PORT     port to listen on (default 8002)
  BONGO_HOST     bind address (default 127.0.0.1)

If no model file is present and mock mode is off, the chat/completions
endpoints return HTTP 503 with a JSON message telling the user to run the
training/export step. They NEVER return a fake answer.

Run:
  python serve.py                    # real model (or 503 if none present)
  BONGO_MOCK=1 python serve.py       # mock mode, testable without weights
  python serve.py --mock             # same as above
  python serve.py --port 8002 --host 127.0.0.1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import feedback as _feedback

# Self-learning loop (feedback.py): every chat exchange is logged here,
# and user ratings / corrections are recorded here. Logging is best-effort
# and never fails a request — see _log_exchange_best_effort().
LOG_PATH = Path(__file__).resolve().parent / "data" / "logs" / "exchanges.jsonl"
LEARNED_PATH = Path(__file__).resolve().parent / "data" / "learned" / "learned.jsonl"

SYSTEM_PROMPT = (
    "You are Bongo-AGI, a coding assistant by Shiboshree Roy. "
    "Answer coding questions directly with complete working code."
)

DEFAULT_GGUF = Path(__file__).resolve().parent / "bongo-agi-v1.0-q4_k_m.gguf"
DEFAULT_HF = Path(__file__).resolve().parent / "bongo-agi-v1.0"

MOCK_ANSWER = (
    "Here is a complete working example (mock answer — no model loaded):\n\n"
    "```python\n"
    "def greet(name: str) -> str:\n"
    "    return f\"Hello, {name}!\"\n\n\n"
    "if __name__ == \"__main__\":\n"
    "    print(greet(\"Bongo\"))\n"
    "```\n\n"
    "Run this with `python greet.py`. This is a canned mock response: "
    "start the server with a real model (see README) for real answers."
)

NO_MODEL_MESSAGE = (
    "No Bongo-AGI model is loaded. Place the exported model next to serve.py "
    "(bongo-agi-v1.0-q4_k_m.gguf for GGUF, or the bongo-agi-v1.0/ directory "
    "for a merged HF model) or set BONGO_MODEL to its path, then restart "
    "the server. To run the training/export step, see train.py and "
    "quantize.py. For a testable API without weights, restart with "
    "BONGO_MOCK=1."
)

# ---------------------------------------------------------------------------
# Request / response models (OpenAI-compatible subset)
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "bongo-agi-v1.0"
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    stream: bool = False


class CompletionRequest(BaseModel):
    model: str = "bongo-agi-v1.0"
    prompt: str = Field(..., min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    stream: bool = False


class FeedbackRequest(BaseModel):
    exchange_id: str = Field(..., min_length=1)
    rating: Optional[str] = None          # "up" | "down"
    corrected_code: Optional[str] = None  # user-corrected code to learn from


def _log_exchange_best_effort(prompt: str, response: str, model: str) -> str:
    """Log one exchange for the learning loop. Never raises: a logging
    failure must not fail the request that produced the exchange."""
    try:
        return _feedback.log_exchange(LOG_PATH, prompt, response, model=model)
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


class Backend:
    """Lazy model backend: mock | llama-cpp (GGUF) | transformers (HF)."""

    def __init__(self) -> None:
        self.mode: str = "unavailable"  # mock | llama-cpp | transformers | unavailable
        self.model_path: Optional[str] = None
        self.error: Optional[str] = None
        self._llm: Any = None          # llama_cpp.Llama
        self._tok: Any = None          # transformers tokenizer
        self._model: Any = None        # transformers model
        self._started_at = time.time()

    # -- setup -------------------------------------------------------------
    def configure(self, model: Optional[str], backend: str, mock: bool) -> None:
        if mock or backend == "mock":
            self.mode = "mock"
            self.model_path = "mock (no weights)"
            return

        path = Path(model) if model else None
        if path is None:
            if DEFAULT_GGUF.exists():
                path = DEFAULT_GGUF
            elif DEFAULT_HF.exists():
                path = DEFAULT_HF

        if path is None or not path.exists():
            self.mode = "unavailable"
            self.error = NO_MODEL_MESSAGE
            return

        self.model_path = str(path)
        if backend == "auto":
            backend = "llama-cpp" if path.suffix.lower() == ".gguf" else "transformers"
        self.mode = backend

    # -- lazy load ---------------------------------------------------------
    def ensure_loaded(self) -> None:
        if self.mode in ("mock", "unavailable"):
            return
        if self._llm is not None or self._model is not None:
            return
        if self.mode == "llama-cpp":
            try:
                from llama_cpp import Llama
            except ImportError as exc:
                self.mode = "unavailable"
                self.error = (
                    "llama-cpp-python is not installed. Install it with "
                    "`pip install llama-cpp-python` (see requirements.txt) "
                    f"or use the transformers backend. ({exc})"
                )
                return
            self._llm = Llama(
                model_path=self.model_path,
                n_ctx=4096,
                n_threads=os.cpu_count() or 4,
                verbose=False,
            )
        elif self.mode == "transformers":
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                self.mode = "unavailable"
                self.error = f"transformers/torch is not installed: {exc}"
                return
            self._tok = AutoTokenizer.from_pretrained(self.model_path)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
            )
        else:  # pragma: no cover - defensive
            self.mode = "unavailable"
            self.error = NO_MODEL_MESSAGE

    # -- generation --------------------------------------------------------
    def chat(self, messages: list[dict], temperature: float, max_tokens: int) -> str:
        if self.mode == "mock":
            return MOCK_ANSWER
        self.ensure_loaded()
        if self.mode == "unavailable":
            raise RuntimeError(self.error or NO_MODEL_MESSAGE)

        if self.mode == "llama-cpp":
            out = self._llm.create_chat_completion(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return out["choices"][0]["message"]["content"]

        # transformers path: apply the chat template, generate, decode.
        prompt = self._tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tok(prompt, return_tensors="pt").to(self._model.device)
        out_ids = self._model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature if temperature > 0 else None,
            do_sample=temperature > 0,
            pad_token_id=self._tok.eos_token_id,
        )
        gen = out_ids[0][inputs["input_ids"].shape[1]:]
        return self._tok.decode(gen, skip_special_tokens=True)

    def complete(self, prompt: str, temperature: float, max_tokens: int) -> str:
        return self.chat(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature,
            max_tokens,
        )


backend = Backend()

# Configure from the environment on import, so `import serve` (tests,
# `uvicorn serve:app`) behaves the same as `python serve.py`. main()
# re-configures from CLI args afterwards.
backend.configure(
    os.environ.get("BONGO_MODEL"),
    os.environ.get("BONGO_BACKEND", "auto"),
    os.environ.get("BONGO_MOCK") == "1",
)


def model_unavailable() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "error": {
                "message": backend.error or NO_MODEL_MESSAGE,
                "type": "model_unavailable",
                "code": "model_not_loaded",
            }
        },
    )


def _openai_response(model: str, content: str, kind: str) -> dict:
    now = int(time.time())
    if kind == "chat":
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": now,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }
    return {
        "id": f"cmpl-{uuid.uuid4().hex[:24]}",
        "object": "text_completion",
        "created": now,
        "model": model,
        "choices": [{"index": 0, "text": content, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="Bongo-AGI", version="1.0.0", description=__doc__)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8002", "http://localhost:8002", "null"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# NOTE: the static mount for the web UI is added AFTER all API routes
# (see bottom of this file). A Mount at "/" added earlier would shadow
# /health and /v1/*, because Starlette matches routes in definition order.


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if backend.mode != "unavailable" else "model_unavailable",
        "model": "bongo-agi-v1.0",
        "backend": backend.mode,
        "model_path": backend.model_path,
        "mock": backend.mode == "mock",
        "uptime_seconds": round(time.time() - backend._started_at, 1),
        "detail": backend.error if backend.mode == "unavailable" else None,
    }


@app.get("/v1/models")
def list_models() -> dict:
    return {
        "object": "list",
        "data": [
            {
                "id": "bongo-agi-v1.0",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "shiboshreeroy",
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest, request: Request):
    if req.stream:
        raise HTTPException(
            status_code=400,
            detail="Streaming is not supported by this server yet; send stream=false.",
        )
    if backend.mode == "unavailable":
        return model_unavailable()
    messages = [{"role": m.role, "content": m.content} for m in req.messages]
    if not any(m["role"] == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    try:
        content = backend.chat(messages, req.temperature, req.max_tokens)
    except RuntimeError as exc:
        return JSONResponse(
            status_code=503,
            content={"error": {"message": str(exc), "type": "model_unavailable", "code": "model_not_loaded"}},
        )
    # Learning loop: log the exchange (best-effort) and hand the caller the
    # exchange id so it can send feedback / corrections to /v1/feedback.
    last_user = next((m["content"] for m in reversed(messages)
                      if m["role"] == "user"), "")
    exchange_id = _log_exchange_best_effort(last_user, content, req.model)
    resp = _openai_response(req.model, content, "chat")
    if exchange_id:
        resp["bongo_exchange_id"] = exchange_id
    return resp


@app.post("/v1/completions")
def completions(req: CompletionRequest):
    if req.stream:
        raise HTTPException(
            status_code=400,
            detail="Streaming is not supported by this server yet; send stream=false.",
        )
    if backend.mode == "unavailable":
        return model_unavailable()
    try:
        content = backend.complete(req.prompt, req.temperature, req.max_tokens)
    except RuntimeError as exc:
        return JSONResponse(
            status_code=503,
            content={"error": {"message": str(exc), "type": "model_unavailable", "code": "model_not_loaded"}},
        )
    exchange_id = _log_exchange_best_effort(req.prompt, content, req.model)
    resp = _openai_response(req.model, content, "text")
    if exchange_id:
        resp["bongo_exchange_id"] = exchange_id
    return resp


@app.post("/v1/feedback")
def submit_feedback(req: FeedbackRequest):
    """Learning-loop feedback for one logged exchange.

    Body: {"exchange_id": ..., "rating": "up"|"down"} and/or
          {"exchange_id": ..., "corrected_code": "..."}.

    A rating is recorded in the exchange log. A correction is saved as a
    learned pair in data/learned/learned.jsonl (deduped, secret-blocked —
    see feedback.py). learn.py later top-up trains on those pairs.
    """
    if req.rating is None and req.corrected_code is None:
        raise HTTPException(
            status_code=400,
            detail="Send at least one of rating (\"up\"/\"down\") or corrected_code.",
        )
    results: dict = {"exchange_id": req.exchange_id}
    if req.rating is not None:
        try:
            results["rating"] = _feedback.record_feedback(
                LOG_PATH, req.exchange_id, req.rating)
        except Exception as exc:  # logging must not break the endpoint
            results["rating"] = {"status": "error", "error": str(exc)}
        if results["rating"].get("status") == "error":
            raise HTTPException(status_code=400,
                                detail=results["rating"]["error"])
    if req.corrected_code is not None:
        try:
            results["correction"] = _feedback.record_correction(
                LOG_PATH, LEARNED_PATH, req.exchange_id, req.corrected_code)
        except Exception as exc:
            results["correction"] = {"status": "error", "error": str(exc)}
        if results["correction"].get("status") == "error":
            raise HTTPException(status_code=400,
                                detail=results["correction"]["error"])
    return results


# Serve the local web UI at / (web/index.html) if present.
# Mounted LAST so it cannot shadow the API routes above.
WEB_DIR = Path(__file__).resolve().parent / "web"
if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Bongo-AGI inference server")
    parser.add_argument("--host", default=os.environ.get("BONGO_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("BONGO_PORT", "8002")))
    parser.add_argument("--model", default=os.environ.get("BONGO_MODEL"))
    parser.add_argument(
        "--backend",
        default=os.environ.get("BONGO_BACKEND", "auto"),
        choices=["auto", "llama-cpp", "transformers", "mock"],
    )
    parser.add_argument("--mock", action="store_true",
                        help="mock mode: canned answers, no weights needed")
    args = parser.parse_args(argv)

    mock = args.mock or os.environ.get("BONGO_MOCK") == "1"
    backend.configure(args.model, args.backend, mock)

    print(f"Bongo-AGI v1.0 — server on http://{args.host}:{args.port}", flush=True)
    print(f"  backend : {backend.mode}", flush=True)
    print(f"  model   : {backend.model_path or '(none found)'}", flush=True)
    if backend.mode == "unavailable":
        print("  WARNING : no model found — chat endpoints will return HTTP 503.", flush=True)
        print(f"            {NO_MODEL_MESSAGE}", flush=True)
    elif backend.mode == "mock":
        print("  mock mode: returning canned answers (no weights needed).", flush=True)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
