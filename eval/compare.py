#!/usr/bin/env python3
"""Compare two eval results.json files (base vs fine-tuned).

Usage:
    python3 compare.py base_results.json tuned_results.json [--label-a base] [--label-b tuned]

Prints a side-by-side table per task and the overall delta.

WARNING: scores are only comparable when both runs used the same tasks.json,
the same harness version, the same timeout, and the same hardware/runtime
(PHP/Node/Python versions). Different conditions make the delta meaningless.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(path: str) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two eval results.json files.")
    parser.add_argument("results_a", help="First results.json (e.g. base model)")
    parser.add_argument("results_b", help="Second results.json (e.g. fine-tuned model)")
    parser.add_argument("--label-a", default=None)
    parser.add_argument("--label-b", default=None)
    args = parser.parse_args()

    a = load(args.results_a)
    b = load(args.results_b)
    label_a = args.label_a or a.get("model", "A")
    label_b = args.label_b or b.get("model", "B")

    print("WARNING: scores are only comparable when both runs used the same "
          "tasks.json, harness version, timeout, and hardware/runtime.")
    print(f"A: {label_a}  ({args.results_a})")
    print(f"B: {label_b}  ({args.results_b})")
    print()

    map_a = {t["id"]: t["passed"] for t in a["tasks"]}
    map_b = {t["id"]: t["passed"] for t in b["tasks"]}
    ids = sorted(set(map_a) | set(map_b))

    width = max(len(i) for i in ids)
    print(f"{'task':<{width}}  {'A':>5}  {'B':>5}  delta")
    print("-" * (width + 22))
    improved = regressed = 0
    for task_id in ids:
        pa = map_a.get(task_id)
        pb = map_b.get(task_id)
        if pa is None or pb is None:
            delta = "n/a (missing in one run)"
        elif pb and not pa:
            delta = "+1 improved"
            improved += 1
        elif pa and not pb:
            delta = "-1 regressed"
            regressed += 1
        else:
            delta = "="
        fmt = lambda v: "PASS" if v else ("FAIL" if v is not None else "  -  ")
        print(f"{task_id:<{width}}  {fmt(pa):>5}  {fmt(pb):>5}  {delta}")

    total_a = a.get("total", len(map_a))
    total_b = b.get("total", len(map_b))
    pass_a = a.get("pass_count", sum(1 for v in map_a.values() if v))
    pass_b = b.get("pass_count", sum(1 for v in map_b.values() if v))
    print()
    print(f"Total: A {pass_a}/{total_a} ({pass_a / max(1, total_a):.1%})  "
          f"B {pass_b}/{total_b} ({pass_b / max(1, total_b):.1%})")
    print(f"Delta: {pass_b - pass_a:+d} tasks "
          f"({(pass_b / max(1, total_b)) - (pass_a / max(1, total_a)):+.1%})")
    print(f"Improved: {improved}  Regressed: {regressed}")
    if a.get("total") != b.get("total"):
        print("NOTE: the two runs have different task totals — the comparison "
              "may not be apples-to-apples.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
