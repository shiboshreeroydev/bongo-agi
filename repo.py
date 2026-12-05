#!/usr/bin/env python3
"""Bongo-AGI v1.0 — project-aware retriever.

Given a project root and a task string, rank the project's source files
by keyword overlap with the task and return the top N with their contents
truncated to a total character budget, ready to paste into a model prompt
as project context.

Ranking
-------
* Tokenize the task and each file (lowercase alphanumeric words, minus a
  small stop-word list).
* Score a file by the *distinctive* tokens it shares with the task:
  a shared token is worth ``log(N / df)`` where ``df`` is how many files
  contain it — a rare token like ``invoice`` counts far more than a token
  that appears everywhere. This is plain IDF, no embeddings, no deps.
* Prefer smaller relevant files: the raw score is divided by
  ``1 + log10(file size in bytes)``, so when two files match equally the
  shorter, more focused one ranks first.

Safety (READ-ONLY — this module never writes)
---------------------------------------------
* Never reads secrets or generated/vendor trees: ``.env`` / ``.env.*``,
  ``storage/``, ``vendor/``, ``node_modules/``, ``.git/``,
  ``__pycache__/`` (any depth).
* Only reads source-ish files: ``.py .php .js .ts .json .md .blade.php
  .sql .html .css``.
* Skips files over 200 KB and anything that fails to decode as UTF-8.

Usage::

    from repo import retrieve, format_context

    files = retrieve("/path/to/project", "fix the invoice total bug")
    prompt_context = format_context(files)
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Safety constants
# ---------------------------------------------------------------------------

MAX_FILE_BYTES = 200 * 1024  # skip files over 200 KB

ALLOWED_SUFFIXES = {
    ".py", ".php", ".js", ".ts", ".json", ".md", ".sql", ".html", ".css",
}

EXCLUDED_DIRS = {
    ".git", "__pycache__", "node_modules", "vendor", "storage",
}

EXCLUDED_FILES = {
    ".env",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Small stop-word list: words that carry no signal about *which* file is
# relevant (task words like "fix", "add", "write" match everything).
STOP_WORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
    "by", "at", "is", "are", "be", "it", "this", "that", "please", "how",
    "do", "does", "can", "i", "you", "we", "my", "our", "your", "me",
    "fix", "add", "write", "make", "create", "update", "change", "use",
    "using", "new", "code", "file", "files", "function", "bug", "error",
    "when", "from", "into", "as", "if", "not", "no", "yes", "should",
}


# ---------------------------------------------------------------------------
# Tokenizing / scoring
# ---------------------------------------------------------------------------


def tokenize(text: str) -> set[str]:
    """Lowercase alphanumeric tokens, minus stop-words."""
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in STOP_WORDS}


def _is_readable(path: Path, root: Path) -> bool:
    """True if ``path`` is a file the retriever is allowed to read."""
    rel = path.relative_to(root)
    if any(part in EXCLUDED_DIRS for part in rel.parts):
        return False
    if path.name in EXCLUDED_FILES or path.name.startswith(".env."):
        return False
    # .blade.php counts as readable; check the double suffix first.
    if path.name.endswith(".blade.php"):
        return True
    return path.suffix.lower() in ALLOWED_SUFFIXES


def _collect_files(root: Path) -> list[Path]:
    """All readable files under ``root`` (sorted for determinism)."""
    found: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if not _is_readable(path, root):
            continue
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                continue
        except OSError:
            continue
        found.append(path)
    return found


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def retrieve(
    project_root: str | Path,
    task: str,
    top_n: int = 5,
    char_budget: int = 8000,
) -> list[dict[str, Any]]:
    """Rank project files by relevance to ``task``.

    Returns a list of ``{"path", "content", "score"}`` dicts, most
    relevant first. ``content`` is truncated so the *total* characters
    across all returned files never exceed ``char_budget``. Returns []
    when nothing matches.
    """
    root = Path(project_root).resolve()
    if not root.is_dir():
        raise ValueError(f"Project root is not a directory: {project_root}")
    task_tokens = tokenize(task)
    if not task_tokens:
        return []

    files = _collect_files(root)
    if not files:
        return []

    # Read + tokenize each file once.
    docs: list[dict[str, Any]] = []
    for path in files:
        text = _read_text(path)
        if text is None:
            continue
        docs.append({"path": path, "text": text, "tokens": tokenize(text)})

    # Document frequency per token, for IDF weighting.
    n_docs = len(docs)
    df: dict[str, int] = {}
    for doc in docs:
        for token in doc["tokens"]:
            df[token] = df.get(token, 0) + 1

    scored: list[dict[str, Any]] = []
    for doc in docs:
        shared = task_tokens & doc["tokens"]
        if not shared:
            continue
        raw = sum(math.log(n_docs / df[token]) for token in shared)
        size = len(doc["text"].encode("utf-8", "ignore"))
        # Prefer smaller relevant files: dampen by log file size.
        score = raw / (1.0 + math.log10(size + 1))
        scored.append(
            {
                "path": str(doc["path"].relative_to(root)),
                "text": doc["text"],
                "score": score,
            }
        )

    scored.sort(key=lambda d: (-d["score"], d["path"]))

    # Apply top_n + the total char budget (truncate, never exceed).
    results: list[dict[str, Any]] = []
    remaining = char_budget
    for doc in scored[:top_n]:
        if remaining <= 0:
            break
        content = doc["text"][:remaining]
        results.append(
            {"path": doc["path"], "content": content, "score": round(doc["score"], 4)}
        )
        remaining -= len(content)
    return results


def format_context(files: list[dict[str, Any]]) -> str:
    """Render retrieved files as prompt context (``--- path ---`` blocks)."""
    if not files:
        return ""
    parts = []
    for entry in files:
        parts.append(f"--- {entry['path']} ---\n{entry['content']}")
    return "\n\n".join(parts)


if __name__ == "__main__":  # minimal CLI: python repo.py ROOT "task"
    import sys

    if len(sys.argv) < 3:
        print("usage: python repo.py <project-root> <task> [top_n] [char_budget]")
        raise SystemExit(2)
    root_arg, task_arg = sys.argv[1], sys.argv[2]
    top_n_arg = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    budget_arg = int(sys.argv[4]) if len(sys.argv) > 4 else 8000
    for entry in retrieve(root_arg, task_arg, top_n=top_n_arg, char_budget=budget_arg):
        print(f"{entry['score']:>8.4f}  {entry['path']}  ({len(entry['content'])} chars)")
