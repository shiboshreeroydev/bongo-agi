#!/usr/bin/env python3
"""Bongo-AGI v1.0 — Gradio demo app.

A shareable chat UI for the Bongo-AGI coding model (base:
Qwen/Qwen2.5-Coder-1.5B-Instruct, fine-tuned by Shiboshree Roy).

Backends (pick one with --backend; default hf):
  hf      load the merged Hugging Face model with transformers
          (fp16 on CUDA, fp32 on CPU) from --model
          (default ./bongo-agi-v1.0-merged, fallback
          ./output/bongo-agi-v1.0-merged).
  ollama  talk to a local Ollama server (model `bongo-agi`) at
          --ollama-host (default http://127.0.0.1:11434).
  gguf    load a .gguf file with llama-cpp-python from --model
          (default ./bongo-agi-v1.0-q4_k_m.gguf).

Learning loop (feedback.py): every exchange is logged, and under each
answer there are thumbs-up / thumbs-down buttons plus a "correct this
answer" box. Ratings are recorded with feedback.record_feedback();
corrections are saved as learned pairs with
feedback.record_correction() — deduped and secret-scanned by
feedback.py, never re-implemented here. learn.py later top-up trains
on those pairs.

A missing model, a stopped Ollama server, or a missing
llama-cpp-python install is NEVER a fake answer and NEVER a bare
traceback: the error is printed to stderr at startup and shown in the
UI (banner + the chat reply), and the app keeps running so the user
can see what is wrong and fix it.

Run:
  python app.py                              # local, http://127.0.0.1:7860
  python app.py --share                      # public gradio.live link
  python app.py --backend ollama             # via Ollama (needs `ollama serve`)
  python app.py --backend gguf --model model.gguf
  python app.py --backend hf --model ./bongo-agi-v1.0-merged --port 7861
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# httpx (used by gradio at import time) chokes on bracketed IPv6 entries
# such as "[::1]" in NO_PROXY (httpx InvalidURL: Invalid port: ':1]').
# Some sandboxes / proxies export exactly that. Strip only the bracketed
# entries before importing gradio; everything else is left untouched.
# ---------------------------------------------------------------------------


def _sanitize_no_proxy() -> None:
    for key in ("NO_PROXY", "no_proxy"):
        value = os.environ.get(key)
        if value and "[" in value:
            kept = [p.strip() for p in value.split(",")
                    if not (p.strip().startswith("[")
                            and p.strip().endswith("]"))]
            os.environ[key] = ",".join(kept)


_sanitize_no_proxy()

import gradio as gr  # noqa: E402  (after the NO_PROXY fix above)

import feedback as _feedback  # noqa: E402

ROOT = Path(__file__).resolve().parent
LOG_PATH = ROOT / "data" / "logs" / "exchanges.jsonl"
LEARNED_PATH = ROOT / "data" / "learned" / "learned.jsonl"

SYSTEM_PROMPT = (
    "You are Bongo-AGI, a coding assistant by Shiboshree Roy. "
    "Answer coding questions directly with complete working code."
)

DEFAULT_HF_MODEL = ROOT / "bongo-agi-v1.0-merged"
DEFAULT_HF_MODEL_FALLBACK = ROOT / "output" / "bongo-agi-v1.0-merged"
DEFAULT_GGUF_MODEL = ROOT / "bongo-agi-v1.0-q4_k_m.gguf"
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "bongo-agi"

APP_TITLE = "Bongo-AGI v1.0 — coding assistant by Shiboshree Roy"


class BackendError(RuntimeError):
    """A clean, user-facing backend failure (missing model, Ollama down,
    missing dependency). Shown in the UI, never a traceback."""


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


class BaseBackend:
    """One chat method: messages (OpenAI-style list of dicts) in,
    assistant text out. Raises BackendError on any failure."""

    name: str = "base"
    model_path: Optional[str] = None

    def chat(self, messages: list[dict], temperature: float,
             max_tokens: int) -> str:
        raise NotImplementedError


class FailedBackend(BaseBackend):
    """Placeholder used when the real backend could not be set up at
    startup: the UI still launches, but every reply is the error."""

    def __init__(self, error: str) -> None:
        self.name = "unavailable"
        self.error = error

    def chat(self, messages: list[dict], temperature: float,
             max_tokens: int) -> str:
        raise BackendError(self.error)


class HFBackend(BaseBackend):
    """Merged Hugging Face model via transformers (lazy load)."""

    def __init__(self, model_path: str | Path) -> None:
        self.name = "hf"
        self.model_path = str(model_path)
        self._tok: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise BackendError(
                "transformers/torch is not installed, so the Hugging Face "
                f"backend cannot load the model. Install it with "
                f"`pip install -r requirements.txt`. ({exc})"
            ) from exc
        try:
            self._tok = AutoTokenizer.from_pretrained(self.model_path)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=(torch.float16 if torch.cuda.is_available()
                             else torch.float32),
                device_map="auto",
            )
        except Exception as exc:  # bad path, corrupt weights, no memory...
            raise BackendError(
                f"Could not load the model from {self.model_path}: {exc}"
            ) from exc

    def chat(self, messages: list[dict], temperature: float,
             max_tokens: int) -> str:
        self._ensure_loaded()
        prompt = self._tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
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


class OllamaBackend(BaseBackend):
    """Local Ollama server (POST /api/chat, stream=False)."""

    def __init__(self, host: str, model: str) -> None:
        self.name = "ollama"
        self.host = host.rstrip("/")
        self.model = model
        self.model_path = f"{self.host} (model {model})"

    def chat(self, messages: list[dict], temperature: float,
             max_tokens: int) -> str:
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature,
                        "num_predict": max_tokens},
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            try:
                detail = json.loads(detail).get("error", detail)
            except ValueError:
                pass
            raise BackendError(
                f"Ollama returned HTTP {exc.code}: {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise BackendError(
                f"Could not reach Ollama at {self.host}: {exc.reason}. "
                "Is Ollama running? Start it with `ollama serve` (and "
                "make sure the model exists: "
                "`ollama create bongo-agi -f Modelfile`)."
            ) from exc
        try:
            return payload["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise BackendError(
                f"Unexpected response from Ollama: {payload!r}"
            ) from exc


class GGUFBackend(BaseBackend):
    """A .gguf file via llama-cpp-python (lazy load)."""

    def __init__(self, model_path: str | Path) -> None:
        self.name = "gguf"
        self.model_path = str(model_path)
        self._llm: Any = None

    def _ensure_loaded(self) -> None:
        if self._llm is not None:
            return
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise BackendError(
                "llama-cpp-python is not installed, so the GGUF backend "
                "cannot load the model. Install it with "
                "`pip install llama-cpp-python` (see requirements.txt) "
                f"or use --backend hf / --backend ollama. ({exc})"
            ) from exc
        try:
            self._llm = Llama(
                model_path=self.model_path,
                n_ctx=4096,
                n_threads=os.cpu_count() or 4,
                verbose=False,
            )
        except Exception as exc:
            raise BackendError(
                f"Could not load the GGUF model from {self.model_path}: {exc}"
            ) from exc

    def chat(self, messages: list[dict], temperature: float,
             max_tokens: int) -> str:
        self._ensure_loaded()
        out = self._llm.create_chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return out["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# Backend setup (path checks happen here, eagerly, so a missing model is
# reported at startup instead of on the first question)
# ---------------------------------------------------------------------------


def resolve_hf_model_path(model: Optional[str]) -> Path:
    if model:
        path = Path(model)
        if not path.exists():
            raise BackendError(
                f"Model directory not found: {path}\n"
                "Place the merged model next to app.py "
                "(bongo-agi-v1.0-merged/ or output/bongo-agi-v1.0-merged/) "
                "or pass --model <path>. On Kaggle the merged model is at "
                "/kaggle/working/bongo-agi-v1.0-merged."
            )
        return path
    for candidate in (DEFAULT_HF_MODEL, DEFAULT_HF_MODEL_FALLBACK):
        if candidate.exists():
            return candidate
    raise BackendError(
        "No merged model found. Looked for:\n"
        f"  - {DEFAULT_HF_MODEL}\n"
        f"  - {DEFAULT_HF_MODEL_FALLBACK}\n"
        "Place the merged model next to app.py or pass --model <path>. "
        "On Kaggle the merged model is at "
        "/kaggle/working/bongo-agi-v1.0-merged."
    )


def resolve_gguf_model_path(model: Optional[str]) -> Path:
    path = Path(model) if model else DEFAULT_GGUF_MODEL
    if not path.exists():
        raise BackendError(
            f"GGUF file not found: {path}\n"
            "Place the quantized model next to app.py "
            "(bongo-agi-v1.0-q4_k_m.gguf) or pass --model <path>. "
            "Produce it with `python quantize.py`."
        )
    return path


def create_backend(args: argparse.Namespace) -> BaseBackend:
    """Build the backend selected by --backend. Raises BackendError with
    a clean message if the model path does not exist."""
    if args.backend == "hf":
        return HFBackend(resolve_hf_model_path(args.model))
    if args.backend == "ollama":
        return OllamaBackend(args.ollama_host,
                             args.model or DEFAULT_OLLAMA_MODEL)
    if args.backend == "gguf":
        return GGUFBackend(resolve_gguf_model_path(args.model))
    raise BackendError(f"Unknown backend: {args.backend!r}")  # pragma: no cover


# ---------------------------------------------------------------------------
# Chat + feedback handlers (plain functions so tests can call them without
# launching Gradio; build_demo() wires them to the UI)
# ---------------------------------------------------------------------------


def _log_exchange_best_effort(prompt: str, response: str) -> str:
    """Log one exchange for the learning loop. Never raises."""
    try:
        return _feedback.log_exchange(LOG_PATH, prompt, response,
                                      model="bongo-agi-v1.0")
    except Exception:
        return ""


def handle_message(message: str, history: list[dict], state: dict,
                   backend: BaseBackend, temperature: float,
                   max_tokens: int,
                   log_path: str | Path | None = None) -> tuple:
    """One chat turn. Returns (history, state, "") — the third value
    clears the input box. The system prompt is always the first message
    sent to the model. On a backend failure the reply IS the error
    message, never a fake answer."""
    message = (message or "").strip()
    if not message:
        return history, state, ""
    history = list(history or []) + [{"role": "user", "content": message}]
    messages = ([{"role": "system", "content": SYSTEM_PROMPT}]
                + history)
    try:
        answer = backend.chat(messages, temperature, max_tokens)
    except BackendError as exc:
        answer = f"⚠️ {exc}"
    except Exception as exc:  # never let a traceback be the whole UI
        answer = (f"⚠️ The model failed to answer: {exc}\n\n"
                  "Check the backend (model path / Ollama server) and "
                  "try again.")
    log = log_path or LOG_PATH
    try:
        exchange_id = _feedback.log_exchange(
            log, message, answer, model="bongo-agi-v1.0")
    except Exception:
        exchange_id = ""
    history = history + [{"role": "assistant", "content": answer}]
    new_state = {"exchange_id": exchange_id, "prompt": message}
    return history, new_state, ""


def handle_rating(rating: str, state: dict,
                  log_path: str | Path | None = None) -> str:
    """Thumbs-up / thumbs-down for the last answer."""
    exchange_id = (state or {}).get("exchange_id")
    if not exchange_id:
        return "No answer to rate yet — ask a question first."
    try:
        result = _feedback.record_feedback(
            log_path or LOG_PATH, exchange_id, rating)
    except Exception as exc:
        return f"Could not save the rating: {exc}"
    if result.get("status") == "ok":
        word = "👍 Thanks" if rating == "up" else "👎 Thanks"
        return f"{word} — rating saved."
    return f"Could not save the rating: {result.get('error', result)}"


def handle_correction(corrected: str, state: dict,
                      log_path: str | Path | None = None,
                      learned_path: str | Path | None = None) -> tuple:
    """Save the user's corrected code as a learned pair (via
    feedback.py: dedup + secret scan). Returns (status text, "") — the
    second value clears the correction box."""
    exchange_id = (state or {}).get("exchange_id")
    if not exchange_id:
        return ("No answer to correct yet — ask a question first.", "")
    if not corrected or not corrected.strip():
        return ("Paste the corrected code first, then press Save.", corrected)
    try:
        result = _feedback.record_correction(
            log_path or LOG_PATH, learned_path or LEARNED_PATH,
            exchange_id, corrected)
    except Exception as exc:
        return (f"Could not save the correction: {exc}", corrected)
    status = result.get("status")
    if status == "saved":
        total = result.get("learned_total", "?")
        return (f"✅ Saved as a learning pair "
                f"({total} learned pair(s) so far — they will be used in "
                f"the next top-up training run).", "")
    if status == "duplicate":
        return ("ℹ️ Duplicate — already saved.", "")
    if status == "blocked-secret":
        return ("⛔ Blocked: looks like a secret — not saved.", "")
    return (f"⚠️ Not saved: {result.get('error', result)}", corrected)


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------


def build_demo(backend: BaseBackend, temperature: float = 0.2,
               max_tokens: int = 512,
               error: Optional[str] = None) -> gr.Blocks:
    """Build (but do not launch) the chat UI for `backend`.

    `error` is a startup problem (e.g. missing model): it is shown as a
    banner and the chat keeps working, replying with the error instead
    of a fake answer.
    """
    with gr.Blocks(title=APP_TITLE) as demo:
        gr.Markdown(f"# {APP_TITLE}\n\n"
                    "Ask a coding question — Bongo-AGI answers with "
                    "complete working code. Rate each answer or correct "
                    "it, and your corrections teach the model "
                    "(see `learn.py`).")
        if error:
            gr.Markdown(
                "## ⚠️ Model unavailable\n\n"
                f"```\n{error}\n```\n\n"
                "Fix the problem above and restart the app. "
                "Nothing here is a model answer.")
        else:
            gr.Markdown(
                f"Backend: **{backend.name}** — model: "
                f"`{backend.model_path}`")
        chatbot = gr.Chatbot(type="messages", label="Chat", height=480,
                             allow_tags=False)
        state = gr.State({"exchange_id": None, "prompt": None})
        with gr.Row():
            msg = gr.Textbox(
                label="Your coding question",
                placeholder="e.g. Write a Python function that debounces "
                            "a search input by 300ms",
                lines=2, scale=4)
            send_btn = gr.Button("Send", variant="primary")
        with gr.Row():
            up_btn = gr.Button("👍 Good answer")
            down_btn = gr.Button("👎 Bad answer")
        with gr.Row():
            correction_box = gr.Textbox(
                label="Correct this answer",
                placeholder="Paste the better / corrected code here, "
                            "then press Save correction",
                lines=4)
            save_btn = gr.Button("Save correction", variant="secondary")
        feedback_status = gr.Markdown("")

        submit = lambda m, h, s: handle_message(  # noqa: E731
            m, h, s, backend, temperature, max_tokens)
        msg.submit(submit, inputs=[msg, chatbot, state],
                   outputs=[chatbot, state, msg])
        send_btn.click(submit, inputs=[msg, chatbot, state],
                       outputs=[chatbot, state, msg])
        up_btn.click(lambda s: handle_rating("up", s),
                     inputs=[state], outputs=[feedback_status])
        down_btn.click(lambda s: handle_rating("down", s),
                       inputs=[state], outputs=[feedback_status])
        save_btn.click(handle_correction,
                       inputs=[correction_box, state],
                       outputs=[feedback_status, correction_box])
    return demo


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bongo-AGI v1.0 — Gradio demo app")
    parser.add_argument(
        "--backend", default="hf", choices=["hf", "ollama", "gguf"],
        help="model backend (default: hf)")
    parser.add_argument(
        "--model", default=None,
        help="HF: model directory (default: ./bongo-agi-v1.0-merged, "
             "fallback ./output/bongo-agi-v1.0-merged). "
             "Ollama: model name (default: bongo-agi). "
             "GGUF: .gguf file (default: ./bongo-agi-v1.0-q4_k_m.gguf).")
    parser.add_argument(
        "--ollama-host", default=DEFAULT_OLLAMA_HOST,
        help=f"Ollama server URL (default: {DEFAULT_OLLAMA_HOST})")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--host", default="127.0.0.1",
                        help="interface to listen on (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860,
                        help="port to listen on (default: 7860)")
    parser.add_argument("--share", action="store_true",
                        help="create a public gradio.live share link")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    error: Optional[str] = None
    try:
        backend = create_backend(args)
    except BackendError as exc:
        error = str(exc)
        print(f"Bongo-AGI demo: {error}", file=sys.stderr)
        backend = FailedBackend(error)

    print(f"Bongo-AGI v1.0 — Gradio demo on http://{args.host}:{args.port}",
          flush=True)
    print(f"  backend : {backend.name}", flush=True)
    print(f"  model   : {backend.model_path or '(none)'}", flush=True)
    if error:
        print("  WARNING : model unavailable — the UI will show the error "
              "instead of answering.", flush=True)
    elif args.share:
        print("  share   : public gradio.live link will be printed below",
              flush=True)

    demo = build_demo(backend, args.temperature, args.max_tokens,
                      error=error)
    demo.launch(server_name=args.host, server_port=args.port,
                share=args.share)
    return 0


if __name__ == "__main__":
    sys.exit(main())
