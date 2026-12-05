#!/usr/bin/env python3
"""Bongo-AGI v1.0 — exchange logging + learning capture (feedback loop).

This is the *capture* half of the self-learning loop. It records every
model exchange, the user's thumbs-up/down on it, and — the part that
actually teaches the model — the user's corrected code, saved as a new
instruction pair in data/learned/learned.jsonl.

The *training* half lives in learn.py: it top-up trains the LoRA adapter
on data/learned/learned.jsonl only, and only promotes the new adapter
when it scores at least as well as the old one on the 20-task eval.

Files
-----
- <log_path> (default data/logs/exchanges.jsonl): one JSON line per event.
  Exchange events: {"type": "exchange", "exchange_id": ..., "prompt": ...,
  "response": ..., "model": ..., "metadata": {...}, "timestamp": ...}
  Feedback events: {"type": "feedback", "exchange_id": ...,
  "rating": "up"|"down", "timestamp": ...}
- <learned_path> (default data/learned/learned.jsonl): one learned pair
  per line, in the same schema as the training data:
  {"instruction": <original prompt>, "input": "", "output": <corrected code>,
   "category": "learned", "source": "user-correction"}

Safety
------
Before a correction is saved it is checked two ways:
1. Dedup — sha256(instruction + "\\n" + output). A correction that is
   already in learned.jsonl is skipped ("duplicate").
2. Secrets — the corrected code is scanned with the SAME SECRET_PATTERNS
   used by data/build_dataset.py (imported, not copied). A match is
   refused ("blocked-secret") so no password / API key / private key
   ever lands in the training data.

All writes are append-only and best-effort: logging must never crash a
request or a chat session (serve.py / chat.py call these helpers inside
try/except and ignore failures).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

# Reuse the secret patterns from the dataset builder — do NOT copy them
# here, or the two lists will drift apart.
sys.path.insert(0, str(Path(__file__).resolve().parent / "data"))
try:
    from build_dataset import SECRET_PATTERNS, contains_secret  # noqa: E402
except ImportError:  # pragma: no cover - data/build_dataset.py moved
    SECRET_PATTERNS = []  # type: ignore[assignment]
    contains_secret = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent
DEFAULT_LOG_PATH = ROOT / "data" / "logs" / "exchanges.jsonl"
DEFAULT_LEARNED_PATH = ROOT / "data" / "learned" / "learned.jsonl"

VALID_RATINGS = ("up", "down")

MIN_LEARNED_PAIRS = 3  # learn.py refuses to train on fewer than this


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def _append_jsonl(path: str | Path, record: dict) -> None:
    _ensure_parent(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_jsonl(path: str | Path) -> list[dict]:
    """Read a JSONL file; missing file -> []. Malformed lines are skipped."""
    if not os.path.isfile(path):
        return []
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def pair_hash(instruction: str, output: str) -> str:
    """Dedup key for a learned pair: sha256(instruction + "\\n" + output)."""
    return hashlib.sha256(
        (instruction.strip() + "\n" + output.strip()).encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------------------------
# Exchange logging
# ---------------------------------------------------------------------------

def log_exchange(log_path: str | Path, prompt: str, response: str,
                 model: str = "bongo-agi-v1.0",
                 metadata: dict | None = None,
                 exchange_id: str | None = None) -> str:
    """Append one exchange to the log. Returns the exchange_id."""
    exchange_id = exchange_id or uuid.uuid4().hex[:16]
    record = {
        "type": "exchange",
        "exchange_id": exchange_id,
        "timestamp": _utc_now(),
        "model": model,
        "prompt": prompt,
        "response": response,
        "metadata": metadata or {},
    }
    _append_jsonl(log_path, record)
    return exchange_id


def record_feedback(log_path: str | Path, exchange_id: str,
                    rating: str) -> dict:
    """Record a thumbs-up/down for an exchange.

    Returns {"status": "ok", "exchange_id": ..., "rating": ...} or
    {"status": "error", "error": ...} for an invalid rating.
    """
    if rating not in VALID_RATINGS:
        return {"status": "error",
                "error": f"rating must be one of {VALID_RATINGS}, got {rating!r}"}
    _append_jsonl(log_path, {
        "type": "feedback",
        "exchange_id": exchange_id,
        "rating": rating,
        "timestamp": _utc_now(),
    })
    return {"status": "ok", "exchange_id": exchange_id, "rating": rating}


# ---------------------------------------------------------------------------
# Learning capture (user corrections -> learned pairs)
# ---------------------------------------------------------------------------

def _find_exchange_prompt(log_path: str | Path, exchange_id: str) -> str | None:
    """Look up the original user prompt for an exchange_id, if logged."""
    for row in _read_jsonl(log_path):
        if (row.get("type") == "exchange"
                and row.get("exchange_id") == exchange_id):
            return row.get("prompt")
    return None


def record_correction(log_path: str | Path, learned_path: str | Path,
                      exchange_id: str, corrected_code: str,
                      instruction: str | None = None) -> dict:
    """Save a user's corrected code as a learned instruction pair.

    The instruction is the original prompt of the exchange (looked up in
    the log); pass `instruction` explicitly if the exchange was never
    logged (e.g. chat.py --mock, which logs locally anyway).

    Returns one of:
      {"status": "saved", ...}            — new pair appended
      {"status": "duplicate", ...}        — same instruction+output already saved
      {"status": "blocked-secret", ...}   — corrected code matches a secret pattern
      {"status": "error", ...}            — empty code / unknown exchange_id
    """
    if not corrected_code or not corrected_code.strip():
        return {"status": "error", "error": "corrected code is empty"}
    if instruction is None:
        instruction = _find_exchange_prompt(log_path, exchange_id)
    if instruction is None or not instruction.strip():
        return {"status": "error",
                "error": f"no logged exchange with id {exchange_id!r}; "
                         "pass instruction= explicitly"}
    if contains_secret is not None and contains_secret(corrected_code):
        return {"status": "blocked-secret",
                "error": "corrected code matches a secret pattern "
                         "(password / API key / private key) and was NOT saved"}
    if contains_secret is None:  # pragma: no cover - defensive fallback
        import re
        if re.search(r"password\s*=\s*['\"][^'\"]+['\"]", corrected_code,
                     re.IGNORECASE):
            return {"status": "blocked-secret",
                    "error": "corrected code looks like it contains a password"}

    pair = {
        "instruction": instruction.strip(),
        "input": "",
        "output": corrected_code.strip(),
        "category": "learned",
        "source": "user-correction",
    }
    digest = pair_hash(pair["instruction"], pair["output"])
    existing = _read_jsonl(learned_path)
    for row in existing:
        if pair_hash(str(row.get("instruction", "")),
                     str(row.get("output", ""))) == digest:
            return {"status": "duplicate",
                    "exchange_id": exchange_id,
                    "hash": digest,
                    "learned_total": len(existing)}
    _append_jsonl(learned_path, pair)
    return {"status": "saved", "exchange_id": exchange_id, "hash": digest,
            "learned_total": len(existing) + 1}


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def stats(log_path: str | Path | None = None,
          learned_path: str | Path | None = None) -> dict:
    """Counts: exchanges, ratings, learned pairs.

    Returns {"exchanges": n, "up": n, "down": n, "learned_pairs": n,
             "log_path": ..., "learned_path": ...}.
    """
    log_path = log_path or DEFAULT_LOG_PATH
    learned_path = learned_path or DEFAULT_LEARNED_PATH
    counts = {"exchanges": 0, "up": 0, "down": 0}
    for row in _read_jsonl(log_path):
        if row.get("type") == "exchange":
            counts["exchanges"] += 1
        elif row.get("type") == "feedback":
            rating = row.get("rating")
            if rating in counts:
                counts[rating] += 1
    return {
        "exchanges": counts["exchanges"],
        "up": counts["up"],
        "down": counts["down"],
        "learned_pairs": len(_read_jsonl(learned_path)),
        "log_path": str(log_path),
        "learned_path": str(learned_path),
    }


if __name__ == "__main__":  # tiny CLI: python feedback.py --stats
    import argparse

    parser = argparse.ArgumentParser(description="Bongo-AGI feedback stats")
    parser.add_argument("--log", default=str(DEFAULT_LOG_PATH))
    parser.add_argument("--learned", default=str(DEFAULT_LEARNED_PATH))
    args = parser.parse_args()
    print(json.dumps(stats(args.log, args.learned), indent=2))
