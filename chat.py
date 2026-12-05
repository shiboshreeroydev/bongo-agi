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
              temperature: float) -> str:
    """POST /v1/chat/completions; returns the assistant text or raises."""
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
        return payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"unexpected server response: {payload!r}") from exc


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
        try:
            if args.mock:
                answer = MOCK_ANSWER
            else:
                answer = post_chat(args.api_url, args.model, history,
                                   args.temperature)
        except RuntimeError as exc:
            print(f"\n[error] {exc}\n", file=sys.stderr)
            history.pop()  # drop the failed user turn so it can be retried
            continue

        history.append({"role": "assistant", "content": answer})
        print(f"\nBongo-AGI:\n{answer}\n")


if __name__ == "__main__":
    sys.exit(main())
