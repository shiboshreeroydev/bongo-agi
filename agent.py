#!/usr/bin/env python3
"""Bongo-AGI v1.0 — agentic coding loop + multi-file generation.

The agent drives the local Bongo-AGI model through a small, injectable
``ModelBackend`` (``ServeBackend`` talks to ``serve.py``'s OpenAI-compatible
``/v1/chat/completions`` endpoint on :8002) and closes the loop itself:

    plan -> write code -> RUN it in a sandboxed subprocess -> read the
    error/output -> fix -> re-run, up to ``max_iterations`` times.

Safety model (kept deliberately small and auditable)
----------------------------------------------------
* Everything the agent touches lives under one working directory.
  ``write_file``/``read_file`` refuse any path that escapes it.
* ``run_command`` only allows a fixed allow-list of commands
  (``python3``, ``php``, ``node``, ``pytest``, ``ls``, ``cat``) and rejects
  shell metacharacters, absolute-path arguments and ``..`` components, so
  there is no shell injection, no ``rm``/``sudo`` and no network tools
  (``curl``/``wget``).
* Subprocesses run with ``shell=False``, ``cwd=working_dir``, a minimal
  environment and a timeout; stdout/stderr are captured, never streamed
  to the terminal.

Multi-file generation
---------------------
``run_multi_file`` first asks the model for a FILE PLAN, parses it
(fenced `````plan`` block with one ``path: description`` line each, or a
JSON list of ``{"path": ..., "purpose": ...}``), then generates and writes
each file in turn — one model call per file, with the plan and the
already-written files as context. After all files are written it runs the
same fix loop against a verification command; a fix reply names the file
to rewrite with a leading ``FILE: <path>`` line.

Usage (library)::

    from agent import Agent, ServeBackend
    agent = Agent(ServeBackend(), working_dir="/path/to/project")
    result = agent.run("Write a Python function that reverses a string",
                       entry_file="main.py")

    result = agent.run_multi_file(
        "Build a tiny CLI todo app",
        entry_file="main.py",
        run_command="python3 main.py --help",
    )

The model backend is injectable, so tests use a fake backend and never
need a running server or weights.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence

# ---------------------------------------------------------------------------
# Model backends
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are Bongo-AGI, a coding assistant by Shiboshree Roy. "
    "Answer coding questions directly with complete working code. "
    "When asked for code, put the code in a fenced code block."
)


class ModelBackend(Protocol):
    """Anything that turns a prompt into model text."""

    def generate(self, prompt: str) -> str:
        ...


class ServeBackend:
    """Talk to the local serve.py server (OpenAI-compatible API).

    Uses only ``urllib`` from the standard library — no extra deps.
    Mirrors serve.py: POST /v1/chat/completions with
    ``{"model": "bongo-agi-v1.0", "messages": [...], "temperature": ...,
    "max_tokens": ..., "stream": false}`` and reads
    ``choices[0].message.content`` back. A 503 (no model loaded) or any
    other HTTP/connection failure becomes a ``RuntimeError`` with the
    server's message, so the agent never mistakes "no model" for an
    answer.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8002",
        model: str = "bongo-agi-v1.0",
        temperature: float = 0.2,
        max_tokens: int = 2048,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def generate(self, prompt: str) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "stream": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            raise RuntimeError(
                f"Bongo-AGI server returned HTTP {exc.code}: {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach Bongo-AGI server at {self.base_url} "
                f"(is serve.py running? {exc.reason})"
            ) from exc
        try:
            return body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                f"Unexpected response from Bongo-AGI server: {body!r}"
            ) from exc


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class AgentError(Exception):
    """Base error for agent/tool failures (clear message for the user)."""


class PathEscapeError(AgentError):
    """A path tried to escape the agent's working directory."""


class CommandRejectedError(AgentError):
    """A command was not on the allow-list or contained banned syntax."""


class PlanError(AgentError):
    """The model's file plan could not be parsed."""


# ---------------------------------------------------------------------------
# Tools (all restricted to one working directory)
# ---------------------------------------------------------------------------

ALLOWED_COMMANDS = ("python3", "php", "node", "pytest", "ls", "cat")

# Shell metacharacters / operators: no chaining, redirection, substitution,
# globbing or quoting tricks — commands are split with shlex and run with
# shell=False, but we reject these outright so a model reply can never
# smuggle a second command in. "!" is kept banned to stay conservative
# (harmless in practice; commands with "!" in an argument are rejected).
_BANNED_CHARS = set(";&|<>\n\r`$(){}*?~\\\"'!#")


def _validate_command(cmd: str) -> list[str]:
    """Validate a command string; return its argv or raise CommandRejectedError."""
    if not cmd or not cmd.strip():
        raise CommandRejectedError("Empty command.")
    if any(ch in _BANNED_CHARS for ch in cmd):
        raise CommandRejectedError(
            "Command contains banned shell metacharacters "
            "(no ; & | < > $ ( ) ` quotes, globs or newlines allowed): "
            f"{cmd!r}"
        )
    try:
        argv = shlex.split(cmd)
    except ValueError as exc:
        raise CommandRejectedError(f"Could not parse command {cmd!r}: {exc}") from exc
    if not argv:
        raise CommandRejectedError("Empty command.")
    if argv[0] not in ALLOWED_COMMANDS:
        raise CommandRejectedError(
            f"Command {argv[0]!r} is not on the allow-list "
            f"({', '.join(ALLOWED_COMMANDS)}). "
            "No rm/sudo/network tools (curl/wget) are allowed."
        )
    for arg in argv[1:]:
        if arg.startswith("-") and arg not in ("-", "--"):
            # Flags are fine (e.g. -m, --help); only long-option values
            # that look like paths are checked below.
            continue
        if arg.startswith("/") or ".." in Path(arg).parts:
            raise CommandRejectedError(
                f"Argument {arg!r} escapes the working directory "
                "(no absolute paths or '..')."
            )
    return argv


class AgentTools:
    """File + command tools, sandboxed to ``working_dir``."""

    def __init__(self, working_dir: str | Path, timeout: float = 30.0) -> None:
        self.working_dir = Path(working_dir).resolve()
        self.working_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout

    # -- paths -------------------------------------------------------------
    def resolve(self, path: str | Path) -> Path:
        """Resolve ``path`` inside the working dir or raise PathEscapeError."""
        candidate = (self.working_dir / str(path)).resolve()
        if candidate != self.working_dir and self.working_dir not in candidate.parents:
            raise PathEscapeError(
                f"Path {str(path)!r} escapes the working directory "
                f"{self.working_dir}."
            )
        return candidate

    # -- files -------------------------------------------------------------
    def write_file(self, path: str | Path, content: str) -> Path:
        target = self.resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def read_file(self, path: str | Path) -> str:
        return self.resolve(path).read_text(encoding="utf-8")

    def file_exists(self, path: str | Path) -> bool:
        try:
            return self.resolve(path).is_file()
        except PathEscapeError:
            return False

    # -- commands ----------------------------------------------------------
    def run_command(self, cmd: str, timeout: Optional[float] = None) -> dict:
        """Run an allow-listed command; return a run-result dict.

        Keys: ``command``, ``returncode`` (None on timeout), ``stdout``,
        ``stderr``, ``timed_out`` (bool). Never raises for a non-zero
        exit code — that is normal loop input. Raises
        ``CommandRejectedError`` for disallowed commands.
        """
        argv = _validate_command(cmd)
        timeout = self.timeout if timeout is None else timeout
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", ""),
            "LC_ALL": "C.UTF-8",
            "PYTHONUNBUFFERED": "1",
        }
        try:
            proc = subprocess.run(
                argv,
                cwd=str(self.working_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
                shell=False,
            )
            return {
                "command": cmd,
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "timed_out": False,
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "command": cmd,
                "returncode": None,
                "stdout": exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
                "stderr": exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""),
                "timed_out": True,
            }
        except FileNotFoundError as exc:
            return {
                "command": cmd,
                "returncode": 127,
                "stdout": "",
                "stderr": f"Command not found: {argv[0]} ({exc})",
                "timed_out": False,
            }


# ---------------------------------------------------------------------------
# Model-output parsing
# ---------------------------------------------------------------------------

_CODE_FENCE_RE = re.compile(r"```(?:\w+)?\s*\n(.*?)\n?```", re.DOTALL)
_PLAN_FENCE_RE = re.compile(r"```plan\s*\n(.*?)\n?```", re.DOTALL | re.IGNORECASE)


def extract_code(text: str) -> str:
    """Pull the first fenced code block out of model output.

    If there is no fenced block, the whole reply is treated as the code
    (models sometimes answer with bare code). Raises AgentError on empty.
    """
    match = _CODE_FENCE_RE.search(text or "")
    code = match.group(1) if match else (text or "")
    code = code.strip("\n")
    if not code.strip():
        raise AgentError("Model returned no code to write.")
    return code


def parse_file_plan(text: str) -> list[dict[str, str]]:
    """Parse a model's FILE PLAN into [{"path": ..., "purpose": ...}].

    Accepts, in order:
    1. A fenced `````plan`` block with one ``path: description`` line each.
    2. A JSON list of ``{"path": ..., "purpose": ...}`` objects
       (fenced as ```json or bare).
    3. A fenced `````plan`` block is required to be non-empty; anything
       else raises ``PlanError`` with a clear message.
    """
    text = (text or "").strip()
    if not text:
        raise PlanError("Model returned an empty file plan.")

    # 1. Fenced ```plan block.
    fence = _PLAN_FENCE_RE.search(text)
    if fence:
        entries: list[dict[str, str]] = []
        for raw_line in fence.group(1).strip().splitlines():
            line = raw_line.strip().lstrip("-*• ").strip()
            if not line:
                continue
            if ":" not in line:
                raise PlanError(
                    "Malformed plan line (expected 'path: description'): "
                    f"{raw_line!r}"
                )
            path, _, purpose = line.partition(":")
            path, purpose = path.strip(), purpose.strip()
            if not path or not purpose:
                raise PlanError(
                    "Malformed plan line (empty path or description): "
                    f"{raw_line!r}"
                )
            entries.append({"path": path, "purpose": purpose})
        if not entries:
            raise PlanError("File plan is empty (no 'path: description' lines).")
        return entries

    # 2. JSON list (bare or in a ```json fence).
    json_text = text
    json_fence = re.search(r"```json\s*\n(.*?)\n?```", text, re.DOTALL | re.IGNORECASE)
    if json_fence:
        json_text = json_fence.group(1)
    try:
        data = json.loads(json_text)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, list):
        if not data:
            raise PlanError("File plan is empty (empty JSON list).")
        entries = []
        for item in data:
            if not isinstance(item, dict) or not item.get("path"):
                raise PlanError(
                    "Malformed plan entry (expected "
                    '{"path": ..., "purpose": ...}): ' + repr(item)
                )
            entries.append(
                {"path": str(item["path"]).strip(),
                 "purpose": str(item.get("purpose", "")).strip()}
            )
        return entries

    raise PlanError(
        "Could not parse the file plan. Expected either a fenced "
        "```plan block with one 'path: description' line per file, or a "
        "JSON list of {\"path\": ..., \"purpose\": ...} objects. Got: "
        f"{text[:200]!r}"
    )


def _parse_fix_reply(text: str, default_path: str) -> tuple[str, str]:
    """Parse a fix reply: optional leading ``FILE: <path>`` line + code.

    Returns (path, code). Without a FILE: line the fix targets
    ``default_path``.
    """
    path = default_path
    match = re.search(r"^FILE:\s*(\S+)\s*$", text or "", re.MULTILINE)
    if match:
        path = match.group(1).strip()
    return path, extract_code(text)


# ---------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------

DEFAULT_MAX_ITERATIONS = 5


class Agent:
    """Plan -> write -> run -> fix loop over a ModelBackend."""

    def __init__(
        self,
        backend: ModelBackend,
        working_dir: str | Path,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        timeout: float = 30.0,
    ) -> None:
        self.backend = backend
        self.tools = AgentTools(working_dir, timeout=timeout)
        self.max_iterations = max_iterations
        self.timeout = timeout

    # -- prompts -----------------------------------------------------------
    @staticmethod
    def _plan_prompt(task: str, context: str = "") -> str:
        ctx = f"\n\nProject context:\n{context}" if context else ""
        return (
            "You are a coding agent. Plan how to solve this task, then "
            "write the code.\n\n"
            f"Task: {task}{ctx}\n\n"
            "First, give a short numbered plan (3-6 steps), then give the "
            "complete working code in one fenced code block."
        )

    @staticmethod
    def _fix_prompt(task: str, code: str, run: dict, context: str = "") -> str:
        ctx = f"\n\nProject context:\n{context}" if context else ""
        return (
            "You are a coding agent. The code below was run and FAILED. "
            "Fix it and return the complete corrected code in one fenced "
            "code block.\n\n"
            f"Task: {task}{ctx}\n\n"
            f"Current code:\n```\n{code}\n```\n\n"
            f"Run command: {run['command']}\n"
            f"Exit code: {run['returncode']}\n"
            f"Stdout:\n{run['stdout']}\n"
            f"Stderr:\n{run['stderr']}\n"
        )

    # -- single-file loop --------------------------------------------------
    def run(
        self,
        task: str,
        entry_file: str = "main.py",
        run_command: Optional[str] = None,
        context: str = "",
    ) -> dict[str, Any]:
        """Run the plan -> write -> run -> fix loop for one file.

        Returns ``{"success", "iterations", "final_code", "last_run",
        "entry_file", "files"}``. ``run_command`` defaults to
        ``python3 <entry_file>``.
        """
        run_command = run_command or f"python3 {entry_file}"
        prompt = self._plan_prompt(task, context)
        code = ""
        last_run: dict[str, Any] = {
            "command": run_command,
            "returncode": None,
            "stdout": "",
            "stderr": "Code was never run.",
            "timed_out": False,
        }
        iterations = 0
        for iteration in range(1, self.max_iterations + 1):
            iterations = iteration
            reply = self.backend.generate(prompt)
            code = extract_code(reply)
            self.tools.write_file(entry_file, code)
            last_run = self.tools.run_command(run_command, timeout=self.timeout)
            if last_run["returncode"] == 0:
                return {
                    "success": True,
                    "iterations": iterations,
                    "final_code": code,
                    "last_run": last_run,
                    "entry_file": entry_file,
                    "files": {entry_file: code},
                }
            # Next round: fix using the failure output.
            prompt = self._fix_prompt(task, code, last_run, context)
        return {
            "success": False,
            "iterations": iterations,
            "final_code": code,
            "last_run": last_run,
            "entry_file": entry_file,
            "files": {entry_file: code} if code else {},
        }

    # -- multi-file generation ---------------------------------------------
    def plan_files(self, task: str, context: str = "") -> list[dict[str, str]]:
        """Ask the model for a file plan and parse it (raises PlanError)."""
        prompt = (
            "You are a coding agent. Break this task into the files to "
            "create. Reply with ONLY a fenced ```plan block, one "
            "'path: description' line per file, e.g.:\n\n"
            "```plan\n"
            "main.py: entry point, parses args and prints the result\n"
            "utils.py: helper functions used by main.py\n"
            "```\n\n"
            f"Task: {task}"
        )
        if context:
            prompt += f"\n\nProject context:\n{context}"
        return parse_file_plan(self.backend.generate(prompt))

    def run_multi_file(
        self,
        task: str,
        entry_file: str = "main.py",
        run_command: Optional[str] = None,
        context: str = "",
    ) -> dict[str, Any]:
        """Plan files -> generate each -> verify with a fix loop.

        Returns ``{"success", "iterations", "plan", "files", "last_run"}``.
        ``iterations`` counts the verification/fix rounds (0 when the
        first verification run already passes).
        """
        run_command = run_command or f"python3 {entry_file}"
        plan = self.plan_files(task, context)
        written: dict[str, str] = {}
        for entry in plan:
            path = entry["path"]
            already = "\n\n".join(
                f"--- {p} ---\n{c}" for p, c in written.items()
            )
            prompt = (
                "You are a coding agent. Write the complete code for ONE "
                f"file of this project, in a single fenced code block.\n\n"
                f"Task: {task}\n\n"
                "File plan:\n"
                + "\n".join(f"- {e['path']}: {e['purpose']}" for e in plan)
                + f"\n\nNow write this file: {path} — {entry['purpose']}\n"
            )
            if already:
                prompt += f"\nAlready-written files (for context):\n{already}\n"
            if context:
                prompt += f"\nProject context:\n{context}\n"
            code = extract_code(self.backend.generate(prompt))
            self.tools.write_file(path, code)
            written[path] = code

        # Verification + fix loop (same shape as run(), but a fix reply
        # may target any file via a leading "FILE: <path>" line).
        last_run: dict[str, Any] = {
            "command": run_command,
            "returncode": None,
            "stdout": "",
            "stderr": "Code was never run.",
            "timed_out": False,
        }
        iterations = 0
        for iteration in range(1, self.max_iterations + 1):
            iterations = iteration
            last_run = self.tools.run_command(run_command, timeout=self.timeout)
            if last_run["returncode"] == 0:
                return {
                    "success": True,
                    # iterations counts FIX rounds: 0 when the first
                    # verification run already passes.
                    "iterations": iteration - 1,
                    "plan": plan,
                    "files": written,
                    "last_run": last_run,
                }
            # Ask the model to fix; it names the file with "FILE: <path>".
            fix_context = "\n\n".join(
                f"--- {p} ---\n{c}" for p, c in written.items()
            )
            prompt = (
                "You are a coding agent. The project below was run and "
                "FAILED. Fix it: reply with a leading line "
                "'FILE: <path>' naming the file to rewrite, then the "
                "complete corrected code for that file in one fenced code "
                "block.\n\n"
                f"Task: {task}\n\n"
                f"Run command: {run_command}\n"
                f"Exit code: {last_run['returncode']}\n"
                f"Stdout:\n{last_run['stdout']}\n"
                f"Stderr:\n{last_run['stderr']}\n\n"
                f"Current files:\n{fix_context}\n"
            )
            target, fixed = _parse_fix_reply(
                self.backend.generate(prompt), entry_file
            )
            self.tools.write_file(target, fixed)
            written[target] = fixed
        return {
            "success": False,
            "iterations": iterations,
            "plan": plan,
            "files": written,
            "last_run": last_run,
        }


# ---------------------------------------------------------------------------
# Minimal CLI: python agent.py "task" [--dir DIR] [--multi]
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Bongo-AGI v1.0 agentic coding loop "
                    "(needs serve.py running on :8002)"
    )
    parser.add_argument("task", help="coding task to solve")
    parser.add_argument("--dir", default=".", help="working directory")
    parser.add_argument("--entry", default="main.py", help="entry file")
    parser.add_argument("--run", default=None, help="command to verify with")
    parser.add_argument("--multi", action="store_true",
                        help="multi-file generation (file plan first)")
    parser.add_argument("--url", default="http://127.0.0.1:8002",
                        help="serve.py base URL")
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    args = parser.parse_args(argv)

    agent = Agent(
        ServeBackend(base_url=args.url),
        working_dir=args.dir,
        max_iterations=args.max_iterations,
    )
    if args.multi:
        result = agent.run_multi_file(
            args.task, entry_file=args.entry, run_command=args.run
        )
    else:
        result = agent.run(
            args.task, entry_file=args.entry, run_command=args.run
        )
    print(f"success={result['success']} iterations={result['iterations']}")
    print(f"files: {', '.join(result['files'])}")
    run = result["last_run"]
    print(f"last run: {run['command']} -> exit {run['returncode']}"
          + (" (timed out)" if run.get("timed_out") else ""))
    if run["stdout"]:
        print("--- stdout ---")
        print(run["stdout"])
    if run["stderr"]:
        print("--- stderr ---")
        print(run["stderr"])
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
