#!/usr/bin/env python3
"""Bongo-AGI v1.0 — terminal chat client.

Talks to the local Bongo-AGI server (serve.py) over its OpenAI-compatible
API, or answers locally in --mock mode (no server, no weights needed).

Usage:
  python chat.py                                  # server at 127.0.0.1:8002
  python chat.py --api-url http://127.0.0.1:8002
  python chat.py --model bongo-agi-v1.0 --temperature 0.2
  python chat.py --mock                           # canned answers, offline

Commands (type at the prompt):
  /exit, /quit   leave
  /clear         clear the conversation history
  /help          show commands
  Multi-line input: type a line ending with \\ and keep typing; the message
  is sent when a line does NOT end with \\.
  Ctrl-C / Ctrl-D also exits.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

# Self-learning loop (feedback.py): in --mock mode there is no server, so
# exchanges + feedback are recorded locally; in server mode the server
# logs the exchange and feedback goes to its /v1/feedback endpoint.
try:
    import feedback as _feedback
except ImportError:  # feedback.py missing — chat still works, no learning
    _feedback = None

LOG_PATH = Path(__file__).resolve().parent / "data" / "logs" / "exchanges.jsonl"
LEARNED_PATH = Path(__file__).resolve().parent / "data" / "learned" / "learned.jsonl"

DEFAULT_API_URL = "http://127.0.0.1:8002"
SYSTEM_PROMPT = (
    "You are Bongo-AGI, a coding assistant by Shiboshree Roy. "
    "Answer coding questions directly with complete working code."
)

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

HELP = """Commands:
  /exit, /quit   leave the chat
  /clear         clear conversation history
  /help          show this help
  Multi-line: end a line with \\ to continue on the next line.
"""


def post_chat(api_url: str, model: str, messages: list[dict],
              temperature: float) -> tuple[str, str | None]:
    """POST /v1/chat/completions.

    Returns (assistant text, exchange_id). exchange_id is the id the
    server logged this exchange under (for /v1/feedback), or None if the
    server did not return one.
    """
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 2048,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{api_url.rstrip('/')}/v1/chat/completions",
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
            detail = json.loads(detail)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            pass
        raise RuntimeError(f"server returned HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"could not reach the server at {api_url}: {exc.reason}. "
            "Is serve.py running? Start it with `python serve.py` "
            "or use --mock for offline canned answers."
        ) from exc
    try:
        return payload["choices"][0]["message"]["content"], payload.get(
            "bongo_exchange_id")
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"unexpected server response: {payload!r}") from exc


def post_feedback(api_url: str, exchange_id: str, rating: str | None = None,
                  corrected_code: str | None = None) -> dict:
    """POST /v1/feedback; returns the server's result dict or raises."""
    body: dict = {"exchange_id": exchange_id}
    if rating is not None:
        body["rating"] = rating
    if corrected_code is not None:
        body["corrected_code"] = corrected_code
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{api_url.rstrip('/')}/v1/feedback",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"feedback failed (HTTP {exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"could not reach the server: {exc.reason}") from exc


def read_corrected_code() -> str | None:
    """Read multi-line corrected code; end with a line containing only END.

    Returns the code, or None if the user aborts with Ctrl-C / Ctrl-D.
    """
    print("Paste the corrected code, then type END on its own line:")
    lines: list[str] = []
    while True:
        try:
            line = input()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines)


def ask_feedback(api_url: str | None, exchange_id: str | None,
                 prompt: str, answer: str) -> None:
    """After each reply, offer [u]p / [d]own / [c]orrect.

    Server mode (api_url given): feedback goes to POST /v1/feedback.
    Mock mode (api_url None): recorded locally via feedback.py.
    Never raises — a feedback failure must not break the chat.
    """
    if _feedback is None and api_url is None:
        return  # no learning backend available
    if exchange_id is None:
        return  # nothing to attach the feedback to
    try:
        choice = input(
            "Rate this answer — [u]p / [d]own / [c]orrect (Enter to skip): "
        ).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return
    if choice not in ("u", "d", "c"):
        return
    try:
        if choice in ("u", "d"):
            rating = "up" if choice == "u" else "down"
            if api_url is not None:
                result = post_feedback(api_url, exchange_id, rating=rating)
                print(f"(feedback recorded: {rating})")
            else:
                result = _feedback.record_feedback(LOG_PATH, exchange_id, rating)
                print(f"(feedback recorded locally: {rating})")
            return
        # choice == "c": correction
        corrected = read_corrected_code()
        if corrected is None or not corrected.strip():
            print("(no correction saved)")
            return
        if api_url is not None:
            result = post_feedback(api_url, exchange_id,
                                   corrected_code=corrected)
            status = result.get("correction", {}).get("status", "?")
        else:
            result = _feedback.record_correction(LOG_PATH, LEARNED_PATH,
                                                 exchange_id, corrected)
            status = result.get("status", "?")
        if status == "saved":
            print("(correction saved — it will be used in the next "
                  "top-up training run; see learn.py)")
        elif status == "duplicate":
            print("(that correction was already saved — skipped as duplicate)")
        elif status == "blocked-secret":
            print("(correction NOT saved: it looks like it contains a "
                  "password / API key / secret)")
        else:
            print(f"(correction not saved: {result})")
    except Exception as exc:  # feedback must never break the chat
        print(f"(feedback failed: {exc})")


def read_message(prompt: str = "you> ") -> str | None:
    """Read one message; supports multi-line input (trailing backslash)."""
    lines: list[str] = []
    while True:
        try:
            line = input(prompt if not lines else "...> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if line.endswith("\\"):
            lines.append(line[:-1])
            continue
        lines.append(line)
        break
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bongo-AGI terminal chat")
    parser.add_argument("--api-url", default=os.environ.get(
        "BONGO_API_URL", DEFAULT_API_URL))
    parser.add_argument("--model", default="bongo-agi-v1.0")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--mock", action="store_true",
                        help="answer locally with canned replies (no server)")
    args = parser.parse_args(argv)

    print("Bongo-AGI v1.0 — coding assistant by Shiboshree Roy")
    if args.mock:
        print("mock mode: canned answers, no server needed.")
    else:
        print(f"server: {args.api_url}  (use --mock for offline mode)")
    print("Type /help for commands, /exit to quit.\n")

    history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        text = read_message()
        if text is None:
            print("Bye!")
            return 0
        text = text.strip()
        if not text:
            continue
        if text in ("/exit", "/quit"):
            print("Bye!")
            return 0
        if text == "/clear":
            history = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("(history cleared)")
            continue
        if text == "/help":
            print(HELP, end="")
            continue

        history.append({"role": "user", "content": text})
        exchange_id: str | None = None
        try:
            if args.mock:
                answer = MOCK_ANSWER
                # No server to log this exchange: log it locally so the
                # feedback below has an exchange id to attach to.
                if _feedback is not None:
                    try:
                        exchange_id = _feedback.log_exchange(
                            LOG_PATH, text, answer)
                    except Exception:
                        exchange_id = None
            else:
                answer, exchange_id = post_chat(args.api_url, args.model,
                                                history, args.temperature)
        except RuntimeError as exc:
            print(f"\n[error] {exc}\n", file=sys.stderr)
            history.pop()  # drop the failed user turn so it can be retried
            continue

        history.append({"role": "assistant", "content": answer})
        print(f"\nBongo-AGI:\n{answer}\n")
        # Learning loop: rate the answer or correct it — the correction is
        # what teaches the model (learn.py top-up trains on it later).
        ask_feedback(None if args.mock else args.api_url, exchange_id,
                     text, answer)


if __name__ == "__main__":
    sys.exit(main())
