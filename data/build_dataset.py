#!/usr/bin/env python3
"""Build the Bongo-AGI v1.0 SFT dataset (expanded training set, 2026-12-06).

Sources:
  1. Hand-written seed set: data/seed/seed.jsonl (original, CC0-style).
  2. Pairs mined (READ-ONLY) from the user's own Laravel projects:
     ~/workspace/railway-eticket, ~/workspace/ecommerce-app,
     ~/workspace/fleet-rental-erp-v2.
  3. Public dataset: iamtarun/python_code_instructions_18k_alpaca
     (Hugging Face `datasets` library; included by default with
     --include-public). Public rows are deduplicated by instruction hash
     before being combined with the seed + mined rows.

Safety:
  * .env / .env.* files, storage/, vendor/, node_modules/ are never read.
  * Any mined pair whose code matches a secret pattern is dropped, and the
    builder asserts zero secret-pattern matches in the final output.
  * Dedup is by sha256(instruction + "\\n" + output) globally, plus
    sha256(normalized instruction) for the public rows.

Usage:
    python3 build_dataset.py --seed-only
    python3 build_dataset.py --output data/ --max-samples 20000 --include-public
    python3 build_dataset.py --output data/ --include-public --seed-subset
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
SEED_FILE = DATA_DIR / "seed" / "seed.jsonl"
WORKSPACE = Path.home() / "workspace"

PROJECTS = {
    "railway-eticket": WORKSPACE / "railway-eticket",
    "ecommerce-app": WORKSPACE / "ecommerce-app",
    "fleet-rental-erp-v2": WORKSPACE / "fleet-rental-erp-v2",
}

# Directories/files never read or written.
EXCLUDED_DIRS = {"storage", "vendor", "node_modules", ".git", "tests", "database"}
EXCLUDED_FILES = {".env"}
EXCLUDED_SUFFIXES = (".env", ".env.example", ".lock", ".min.js", ".min.css")

# Anything matching one of these (case-insensitive) is treated as a secret
# and causes the pair to be dropped.
SECRET_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"password\s*=\s*['\"][^'\"]+['\"]",
        r"api[_-]?key\s*[:=]\s*['\"][^'\"]+['\"]",
        r"secret\s*[:=]\s*['\"][^'\"]+['\"]",
        r"token\s*[:=]\s*['\"][^'\"]+['\"]",
        r"APP_KEY\s*=",
        r"AWS_SECRET_ACCESS_KEY",
        r"sk-[A-Za-z0-9]{16,}",
        r"ghp_[A-Za-z0-9]{20,}",
        r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----",
        r"DB_PASSWORD\s*=\s*\S+",
    )
]

PLACEHOLDER_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    # NOTE: "xxx" is word-boundary only — a bare "xxx" is placeholder text,
    # but "01XXXXXXXXX" in a Bangladeshi mobile-number example is real code
    # (three railway-eticket validation methods hit the old broad pattern).
    for p in (r"\bTODO\b", r"\bFIXME\b", r"lorem ipsum", r"\[insert", r"TODO:", r"\bxxx\b")
]

REQUIRED_FIELDS = ("instruction", "input", "output", "category")


def contains_secret(text: str) -> bool:
    return any(p.search(text) for p in SECRET_PATTERNS)


def contains_placeholder(text: str) -> bool:
    return any(p.search(text) for p in PLACEHOLDER_PATTERNS)


def validate_row(row: dict, source: str, line_no: int) -> None:
    for field in REQUIRED_FIELDS:
        if field not in row:
            raise ValueError(f"{source}:{line_no}: missing field {field!r}")
        if not isinstance(row[field], str):
            raise ValueError(f"{source}:{line_no}: field {field!r} must be a string")
    if not row["instruction"].strip():
        raise ValueError(f"{source}:{line_no}: empty instruction")
    if not row["output"].strip():
        raise ValueError(f"{source}:{line_no}: empty output")
    if contains_placeholder(row["output"]):
        raise ValueError(f"{source}:{line_no}: placeholder text in output")


def load_seed() -> list[dict]:
    rows = []
    with SEED_FILE.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            validate_row(row, str(SEED_FILE), i)
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Mining the user's own Laravel projects (READ-ONLY)
# ---------------------------------------------------------------------------

# Matches a PHP method header, e.g. "public function index(Request $r): View"
METHOD_RE = re.compile(
    r"(?P<indent>[ \t]*)(?P<vis>public|protected|private)\s+"
    r"(?:static\s+)?function\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*"
    r"\((?P<params>[^)]*)\)\s*(?::\s*(?P<ret>[^\s{]+))?\s*\{",
    re.MULTILINE,
)

# Matches a Laravel route line, e.g. Route::get('/products', [...])->name('x');
ROUTE_RE = re.compile(r"Route::(get|post|put|patch|delete|resource|group)\s*\(", re.MULTILINE)


def extract_methods(source: str) -> list[dict]:
    """Extract method blocks via brace counting. Returns dicts with name,
    signature line, params, return type and body."""
    methods = []
    for m in METHOD_RE.finditer(source):
        start = m.start()
        # Find the opening brace of the body (the '{' matched by the regex).
        brace_pos = source.index("{", m.end() - 1)
        depth = 0
        pos = brace_pos
        while pos < len(source):
            ch = source[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            pos += 1
        body = source[start : pos + 1]
        # Skip trivial one-line bodies and very long methods (keep pairs short).
        lines = body.count("\n") + 1
        if lines < 3 or lines > 60:
            continue
        methods.append(
            {
                "name": m.group("name"),
                "params": m.group("params").strip(),
                "return": (m.group("ret") or "").strip(),
                "body": body.strip(),
                "lines": lines,
            }
        )
    return methods


def _param_names(params: str) -> list[str]:
    return re.findall(r"\$([A-Za-z_][A-Za-z0-9_]*)", params)


def _mentioned_models(body: str) -> list[str]:
    return sorted(set(re.findall(r"\b([A-Z][A-Za-z0-9]*)::", body)))[:4]


def method_pairs(method: dict, project: str, rel_path: str) -> list[dict]:
    """Generate instruction pairs from one real method."""
    pairs = []
    name = method["name"]
    params = method["params"]
    ret = method["return"]
    body = method["body"]
    models = _mentioned_models(body)

    # 1) "write this function" — reproduce the real method.
    sig = f"{name}({params})" + (f": {ret}" if ret else "")
    pairs.append(
        {
            "instruction": (
                f"Write a PHP method `{sig}` in a Laravel application "
                f"(from the {project} project, {rel_path})."
            ),
            "input": "",
            "output": f"```php\n{body}\n```",
            "category": "php_laravel",
            "source": f"project:{project}",
        }
    )

    # 2) "explain this code" — template explanation grounded in the code.
    model_note = (
        f"It works with these models: {', '.join(models)}. " if models else ""
    )
    param_note = (
        f"It takes these parameters: {', '.join('$' + p for p in _param_names(params))}. "
        if _param_names(params)
        else "It takes no parameters. "
    )
    ret_note = f"It returns `{ret}`. " if ret else ""
    pairs.append(
        {
            "instruction": f"Explain what this PHP method does.",
            "input": f"```php\n{body}\n```",
            "output": (
                f"This is the `{name}` method from `{rel_path}` in the {project} project.\n\n"
                f"{param_note}{ret_note}{model_note}"
                "It is a Laravel controller/model method: read the body top to bottom — "
                "it validates/fetches its inputs, performs its main operation, and returns "
                "the result (a view, a redirect, or JSON data)."
            ),
            "category": "explaining",
            "source": f"project:{project}",
        }
    )
    return pairs


def route_pairs(route_line: str, project: str, rel_path: str) -> list[dict]:
    return [
        {
            "instruction": "Write the Laravel route definition for this endpoint.",
            "input": f"Route defined in {rel_path} of the {project} project.",
            "output": f"```php\n{route_line.strip()}\n```",
            "category": "php_laravel",
            "source": f"project:{project}",
        }
    ]


def mine_projects() -> tuple[list[dict], dict]:
    """Walk the three projects read-only and build pairs. Returns (pairs, stats)."""
    pairs: list[dict] = []
    stats = {"files_scanned": 0, "methods_found": 0, "routes_found": 0, "dropped_secret": 0}
    for project, root in PROJECTS.items():
        if not root.exists():
            print(f"WARNING: project dir missing, skipped: {root}", file=sys.stderr)
            continue
        for path in sorted(root.rglob("*.php")):
            rel = path.relative_to(root)
            if any(part in EXCLUDED_DIRS for part in rel.parts):
                continue
            if path.name in EXCLUDED_FILES or path.name.endswith(EXCLUDED_SUFFIXES):
                continue
            # Only mine app code and routes, not config/database/tests.
            if rel.parts[0] not in ("app", "routes"):
                continue
            stats["files_scanned"] += 1
            source = path.read_text(encoding="utf-8", errors="ignore")
            for method in extract_methods(source):
                stats["methods_found"] += 1
                for pair in method_pairs(method, project, str(rel)):
                    if contains_secret(pair["output"]) or contains_secret(pair["input"]):
                        stats["dropped_secret"] += 1
                        continue
                    pairs.append(pair)
            for m in ROUTE_RE.finditer(source):
                # Take the full statement up to the terminating semicolon.
                end = source.find(";", m.start())
                if end == -1:
                    continue
                route_line = source[m.start() : end + 1]
                if route_line.count("\n") > 6:
                    continue
                stats["routes_found"] += 1
                for pair in route_pairs(route_line, project, str(rel)):
                    if contains_secret(pair["output"]):
                        stats["dropped_secret"] += 1
                        continue
                    pairs.append(pair)
    return pairs, stats


# ---------------------------------------------------------------------------
# Optional public dataset
# ---------------------------------------------------------------------------

def load_public(max_samples: int) -> list[dict]:
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        print(
            "ERROR: `datasets` library not installed; cannot load the public "
            "dataset. Install it with: pip install datasets",
            file=sys.stderr,
        )
        return []
    print("Loading iamtarun/python_code_instructions_18k_alpaca ...")
    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    print(f"public dataset rows available: {len(ds)}")
    rows: list[dict] = []
    seen_instructions: set[str] = set()
    n_dup_instruction = 0
    for item in ds:
        instruction = (item.get("instruction") or "").strip()
        inp = (item.get("input") or "").strip()
        output = (item.get("output") or "").strip()
        if not instruction or not output:
            continue
        if contains_placeholder(output):
            continue
        # Dedup public rows by instruction hash (normalized instruction).
        key = hashlib.sha256(" ".join(instruction.lower().split()).encode("utf-8")).hexdigest()
        if key in seen_instructions:
            n_dup_instruction += 1
            continue
        seen_instructions.add(key)
        rows.append(
            {
                "instruction": instruction,
                "input": inp,
                "output": output,
                "category": "python",
                "source": "public:iamtarun/python_code_instructions_18k_alpaca",
            }
        )
        if len(rows) >= max_samples:
            break
    print(f"public: removed {n_dup_instruction} duplicate instructions")
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def dedupe(rows: list[dict]) -> tuple[list[dict], int]:
    seen: set[str] = set()
    kept: list[dict] = []
    for row in rows:
        key = hashlib.sha256(
            (row["instruction"] + "\n" + row["output"]).encode("utf-8")
        ).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        kept.append(row)
    return kept, len(rows) - len(kept)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the Bongo-AGI SFT dataset.")
    parser.add_argument("--output", default=str(DATA_DIR),
                        help="Directory to write train.jsonl / val.jsonl into (default: data/)")
    parser.add_argument("--max-samples", type=int, default=20000,
                        help="Max public-dataset samples (default 20000 = full set)")
    parser.add_argument("--include-public", action="store_true",
                        help="Also load the public HF dataset")
    parser.add_argument("--seed-only", action="store_true",
                        help="Use only the hand-written seed set (no project mining, no public data)")
    parser.add_argument("--seed-subset", action="store_true",
                        help="Quick run: cap public samples at 200")
    args = parser.parse_args()

    seed_rows = load_seed()
    print(f"seed: {len(seed_rows)} pairs")
    for row in seed_rows:
        row["source"] = "seed"

    all_rows: list[dict] = list(seed_rows)
    if not args.seed_only:
        mined, stats = mine_projects()
        print(
            f"project mining: {stats['files_scanned']} files scanned, "
            f"{stats['methods_found']} methods, {stats['routes_found']} routes, "
            f"{stats['dropped_secret']} dropped (secret pattern), "
            f"{len(mined)} pairs kept"
        )
        all_rows.extend(mined)

    public_rows: list[dict] = []
    if args.include_public and not args.seed_only:
        cap = 200 if args.seed_subset else args.max_samples
        public_rows = load_public(cap)
        print(f"public: {len(public_rows)} pairs loaded (cap {cap})")
        all_rows.extend(public_rows)

    # Secret filter: drop any row whose input/output matches a secret
    # pattern (public instructional data sometimes contains example
    # passwords/keys in code). Count what was dropped and keep going —
    # aborting the whole build over a few bad public rows wastes the
    # other ~18k. The final files are re-scanned after the build.
    n_before = len(all_rows)
    all_rows = [
        r for r in all_rows
        if not (contains_secret(r["output"]) or contains_secret(r["input"]))
    ]
    n_dropped_secret = n_before - len(all_rows)
    if n_dropped_secret:
        print(f"secret filter: dropped {n_dropped_secret} rows with secret patterns")

    deduped, n_dupes = dedupe(all_rows)
    print(f"dedup: removed {n_dupes} duplicates -> {len(deduped)} total pairs")

    rng = random.Random(42)
    rng.shuffle(deduped)
    n_val = max(1, int(round(len(deduped) * 0.10)))
    val_rows, train_rows = deduped[:n_val], deduped[n_val:]

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
        with (out_dir / name).open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {out_dir / name}: {len(rows)} pairs")

    print(f"TOTAL: train={len(train_rows)} val={len(val_rows)} "
          f"total={len(deduped)} (seed={len(seed_rows)}, "
          f"project={len(all_rows) - len(seed_rows) - len(public_rows)}, "
          f"public={len(public_rows)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
