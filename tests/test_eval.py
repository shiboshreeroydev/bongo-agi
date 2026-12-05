"""Tests for the eval harness (code extraction + task scoring).

Run:  python -m pytest tests/ -q        (or: python -m unittest discover -s tests)
Only the Python standard library is required for this module.
"""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

import run_eval  # noqa: E402
import compare  # noqa: E402


class TestExtractCode(unittest.TestCase):
    def test_fenced_block_extracted(self):
        raw = "Here is the code:\n```python\ndef add(a, b):\n    return a + b\n```\nDone."
        self.assertEqual(
            run_eval.extract_code(raw, "python"), "def add(a, b):\n    return a + b")

    def test_plain_code_returned_as_is(self):
        raw = "def add(a, b):\n    return a + b"
        self.assertEqual(run_eval.extract_code(raw, "python"), raw)

    def test_matching_language_block_preferred(self):
        raw = "```javascript\nconst x = 1;\n```\n```python\ndef add(a, b):\n    return a + b\n```"
        self.assertEqual(
            run_eval.extract_code(raw, "python"), "def add(a, b):\n    return a + b")

    def test_single_block_returned_as_fallback(self):
        # With only one block and no language match, the harness falls back
        # to that block rather than returning nothing.
        raw = "```javascript\nconst x = 1;\n```"
        self.assertEqual(run_eval.extract_code(raw, "python"), "const x = 1;")


class TestRunOneTask(unittest.TestCase):
    def test_correct_solution_passes(self):
        # Contract: the test string receives `code` in its namespace and
        # is responsible for executing it (see tasks.json).
        code = "def add(a, b):\n    return a + b"
        test = ("ns = {}\nexec(code, ns)\n"
                "assert ns['add'](2, 3) == 5\nassert ns['add'](-1, 1) == 0")
        ok, _ = run_eval.run_one_task(code, test, 15)
        self.assertTrue(ok)

    def test_wrong_solution_fails(self):
        code = "def add(a, b):\n    return a - b"
        test = "ns = {}\nexec(code, ns)\nassert ns['add'](2, 3) == 5"
        ok, _ = run_eval.run_one_task(code, test, 15)
        self.assertFalse(ok)

    def test_syntax_error_fails(self):
        code = "def add(a, b)\n    return a + b"
        test = "ns = {}\nexec(code, ns)\nassert ns['add'](2, 3) == 5"
        ok, _ = run_eval.run_one_task(code, test, 15)
        self.assertFalse(ok)


class TestTasksFile(unittest.TestCase):
    def test_twenty_tasks_with_required_fields(self):
        tasks = run_eval.load_tasks()
        self.assertEqual(len(tasks), 20)
        for task in tasks:
            for field in ("id", "task", "prompt", "test", "language"):
                self.assertIn(field, task, f"task {task.get('id')} missing {field}")
        ids = [t["id"] for t in tasks]
        self.assertEqual(len(set(ids)), 20, "task ids must be unique")

    def test_compare_loads_results(self):
        result = compare.load(str(ROOT / "eval" / "results.json"))
        self.assertEqual(result["pass_count"], 20)
        self.assertEqual(result["total"], 20)
        self.assertEqual(result["pass_at_1"], 1.0)


if __name__ == "__main__":
    unittest.main()
