#!/usr/bin/env python3
"""Evaluation harness for Bongo-AGI v1.0.

Scores a model on the 20 hand-written coding tasks in tasks.json.
Each task's `test` is Python code that runs the candidate solution and
asserts correctness. Tests run in a fresh subprocess with a timeout.

Sources of candidate output (pick one):
  --offline-dummy   Score the canned reference solutions in tasks.json.
                    This tests the harness itself, no weights needed.
  --outputs FILE    JSON mapping task id -> raw model output text
                    (prose + code fences are fine; code is extracted).
  --model PATH      Load a local HF causal-LM checkpoint and generate
                    (requires transformers + torch; not installed in this VM).
  --api-url URL     POST {"prompt": ...} and read "text"/"completion"/"output".

Writes results.json (default: eval/results.json) with per-task pass/fail
and the total pass@1 score.

Usage:
    python3 run_eval.py --offline-dummy
    python3 run_eval.py --outputs model_outputs.json --results results.json
    python3 run_eval.py --model ~/models/bongo-agi-v1 --max-new-tokens 256
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
TASKS_FILE = EVAL_DIR / "tasks.json"

# Runner executed in a subprocess per task. It receives {"code": ..., "test": ...}
# on stdin as JSON and prints PASS or FAIL + traceback to stdout.
RUNNER = r'''
import json, sqlite3, subprocess, sys, tempfile, os

def run_cmd(argv, code, timeout=15):
    with tempfile.NamedTemporaryFile("w", suffix=".tmp", delete=False) as f:
        f.write(code)
        path = f.name
    try:
        p = subprocess.run(argv + [path], capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "timeout"
    finally:
        os.unlink(path)

def run_php(code, timeout=15):
    src = code if code.lstrip().startswith("<?php") else "<?php\n" + code
    return run_cmd(["php"], src, timeout)

def run_php_lint(code, timeout=15):
    src = code if code.lstrip().startswith("<?php") else "<?php\n" + code
    return run_cmd(["php", "-l"], src, timeout)

def run_js(code, timeout=15):
    return run_cmd(["node"], code, timeout)

def run_sql(query, setup=None, timeout=15):
    con = sqlite3.connect(":memory:")
    cur = con.cursor()
    for stmt in (setup or []):
        cur.execute(stmt)
    cur.execute(query)
    rows = cur.fetchall()
    con.close()
    return rows

def main():
    payload = json.load(sys.stdin)
    code = payload["code"]
    test = payload["test"]
    ns = {
        "code": code,
        "run_php": run_php,
        "run_php_lint": run_php_lint,
        "run_js": run_js,
        "run_sql": run_sql,
    }
    try:
        exec(test, ns)
    except Exception:
        import traceback
        print("FAIL")
        traceback.print_exc()
        return 1
    print("PASS")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''

FENCE_LANG = {
    "python": ("python", "py"),
    "php": ("php",),
    "javascript": ("javascript", "js"),
    "sql": ("sql",),
}


def extract_code(raw: str, language: str) -> str:
    """Extract the code block for the task language from raw model output."""
    blocks = re.findall(r"```([A-Za-z0-9_-]*)\n(.*?)```", raw, re.S)
    if not blocks:
        return raw.strip()
    wanted = FENCE_LANG.get(language, ())
    for lang, body in blocks:
        if lang.lower() in wanted:
            return body.strip()
    return blocks[0][1].strip()


def load_tasks() -> list[dict]:
    with TASKS_FILE.open(encoding="utf-8") as f:
        return json.load(f)


def run_one_task(code: str, test: str, timeout: int) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix="_runner.py", delete=False) as f:
        f.write(RUNNER)
        runner = f.name
    try:
        payload = json.dumps({"code": code, "test": test})
        p = subprocess.run(
            [sys.executable, runner],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout + 10,
        )
        passed = p.stdout.startswith("PASS")
        detail = p.stdout.strip() + ("\n" + p.stderr.strip() if p.stderr.strip() else "")
        return passed, detail
    except subprocess.TimeoutExpired:
        return False, "FAIL: harness timeout"
    finally:
        Path(runner).unlink(missing_ok=True)


def generate_with_model(model_path: str, prompts: list[str], max_new_tokens: int) -> list[str]:
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        print(
            "ERROR: --model needs `transformers` and `torch`, which are not "
            f"installed in this environment ({exc}). Install them and point "
            "--model at a local checkpoint directory.",
            file=sys.stderr,
        )
        sys.exit(2)
    print(f"Loading model from {model_path} ...")
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    model.eval()
    outputs = []
    for prompt in prompts:
        inputs = tok(prompt, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        outputs.append(text)
    return outputs


def generate_with_api(api_url: str, prompts: list[str]) -> list[str]:
    import urllib.request

    outputs = []
    for prompt in prompts:
        req = urllib.request.Request(
            api_url,
            data=json.dumps({"prompt": prompt}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data.get("text") or data.get("completion") or data.get("output") or ""
        outputs.append(text)
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Bongo-AGI eval harness.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--offline-dummy", action="store_true",
                     help="Score the canned reference solutions (no model needed)")
    src.add_argument("--outputs", help="JSON file mapping task id -> raw model output")
    src.add_argument("--model", help="Path to a local HF causal-LM checkpoint")
    src.add_argument("--api-url", help="HTTP endpoint accepting {\"prompt\": ...}")
    parser.add_argument("--results", default=str(EVAL_DIR / "results.json"),
                        help="Where to write results.json")
    parser.add_argument("--timeout", type=int, default=15,
                        help="Seconds allowed per task test (default 15)")
    parser.add_argument("--max-new-tokens", type=int, default=256,
                        help="Max tokens to generate with --model (default 256)")
    parser.add_argument("--model-name", default="",
                        help="Label recorded in results.json (default: source used)")
    args = parser.parse_args()

    tasks = load_tasks()
    print(f"Loaded {len(tasks)} tasks from {TASKS_FILE}")

    if args.offline_dummy:
        model_name = args.model_name or "offline-dummy (reference solutions)"
        raw_outputs = {t["id"]: t["reference"] for t in tasks}
    elif args.outputs:
        model_name = args.model_name or f"outputs:{args.outputs}"
        with open(args.outputs, encoding="utf-8") as f:
            raw_outputs = json.load(f)
    elif args.model:
        model_name = args.model_name or args.model
        prompts = [t["prompt"] for t in tasks]
        generated = generate_with_model(args.model, prompts, args.max_new_tokens)
        raw_outputs = {t["id"]: g for t, g in zip(tasks, generated)}
    else:  # --api-url
        model_name = args.model_name or args.api_url
        prompts = [t["prompt"] for t in tasks]
        generated = generate_with_api(args.api_url, prompts)
        raw_outputs = {t["id"]: g for t, g in zip(tasks, generated)}

    results = {"model": model_name, "tasks": [], "pass_count": 0, "total": len(tasks)}
    started = time.time()
    for task in tasks:
        raw = raw_outputs.get(task["id"], "")
        code = extract_code(raw, task["language"])
        passed, detail = run_one_task(code, task["test"], args.timeout)
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {task['id']} ({task['language']})")
        if not passed:
            print("       " + detail.splitlines()[-1][:200] if detail else "")
        results["tasks"].append({
            "id": task["id"],
            "language": task["language"],
            "passed": passed,
            "error": "" if passed else detail,
        })
        results["pass_count"] += int(passed)

    results["elapsed_seconds"] = round(time.time() - started, 2)
    results["pass_at_1"] = results["pass_count"] / max(1, results["total"])
    print(f"\npass@1: {results['pass_count']}/{results['total']} "
          f"= {results['pass_at_1']:.2%} in {results['elapsed_seconds']}s")

    out_path = Path(args.results)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
