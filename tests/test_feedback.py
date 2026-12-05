"""Tests for feedback.py — exchange logging + learning capture.

Run:  python -m pytest tests/test_feedback.py -q
No model, no network, no weights: everything runs on temp files.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import feedback


def _read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class TestLogExchange(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "exchanges.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_trip(self):
        exchange_id = feedback.log_exchange(
            self.log, "Write a Python function to add two numbers",
            "def add(a, b):\n    return a + b", model="bongo-agi-v1.0",
            metadata={"source": "test"})
        rows = _read(self.log)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["type"], "exchange")
        self.assertEqual(row["exchange_id"], exchange_id)
        self.assertEqual(row["prompt"], "Write a Python function to add two numbers")
        self.assertIn("def add", row["response"])
        self.assertEqual(row["model"], "bongo-agi-v1.0")
        self.assertEqual(row["metadata"], {"source": "test"})
        self.assertIn("timestamp", row)

    def test_creates_parent_dirs(self):
        deep = Path(self.tmp.name) / "a" / "b" / "exchanges.jsonl"
        feedback.log_exchange(deep, "hi", "hello")
        self.assertTrue(deep.exists())


class TestRecordFeedback(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "exchanges.jsonl"
        self.exchange_id = feedback.log_exchange(self.log, "q", "a")

    def tearDown(self):
        self.tmp.cleanup()

    def test_up_and_down(self):
        self.assertEqual(
            feedback.record_feedback(self.log, self.exchange_id, "up")["status"],
            "ok")
        self.assertEqual(
            feedback.record_feedback(self.log, self.exchange_id, "down")["status"],
            "ok")
        rows = [r for r in _read(self.log) if r["type"] == "feedback"]
        self.assertEqual([r["rating"] for r in rows], ["up", "down"])
        self.assertTrue(all(r["exchange_id"] == self.exchange_id for r in rows))

    def test_invalid_rating(self):
        result = feedback.record_feedback(self.log, self.exchange_id, "meh")
        self.assertEqual(result["status"], "error")
        rows = [r for r in _read(self.log) if r["type"] == "feedback"]
        self.assertEqual(rows, [])


class TestRecordCorrection(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "exchanges.jsonl"
        self.learned = Path(self.tmp.name) / "learned" / "learned.jsonl"
        self.exchange_id = feedback.log_exchange(
            self.log, "Write a Python function to add two numbers", "bad code")

    def tearDown(self):
        self.tmp.cleanup()

    def test_saved_pair_schema(self):
        result = feedback.record_correction(
            self.log, self.learned, self.exchange_id,
            "def add(a, b):\n    return a + b")
        self.assertEqual(result["status"], "saved")
        self.assertEqual(result["learned_total"], 1)
        rows = _read(self.learned)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0], {
            "instruction": "Write a Python function to add two numbers",
            "input": "",
            "output": "def add(a, b):\n    return a + b",
            "category": "learned",
            "source": "user-correction",
        })

    def test_duplicate_saved_once(self):
        code = "def add(a, b):\n    return a + b"
        first = feedback.record_correction(self.log, self.learned,
                                           self.exchange_id, code)
        second = feedback.record_correction(self.log, self.learned,
                                            self.exchange_id, code)
        self.assertEqual(first["status"], "saved")
        self.assertEqual(second["status"], "duplicate")
        self.assertEqual(len(_read(self.learned)), 1)

    def test_secret_blocked_app_key(self):
        result = feedback.record_correction(
            self.log, self.learned, self.exchange_id,
            "APP_KEY=base64:abc123def456\ndef add(a, b):\n    return a + b")
        self.assertEqual(result["status"], "blocked-secret")
        self.assertFalse(self.learned.exists())

    def test_secret_blocked_password(self):
        result = feedback.record_correction(
            self.log, self.learned, self.exchange_id,
            "password = 'hunter2'\ndef add(a, b):\n    return a + b")
        self.assertEqual(result["status"], "blocked-secret")
        self.assertFalse(self.learned.exists())

    def test_secret_patterns_come_from_build_dataset(self):
        # feedback.py must reuse data/build_dataset.py's patterns, not a copy.
        self.assertTrue(feedback.SECRET_PATTERNS)
        self.assertTrue(any(p.pattern == "APP_KEY\\s*=" for p in feedback.SECRET_PATTERNS))

    def test_unknown_exchange_id(self):
        result = feedback.record_correction(
            self.log, self.learned, "does-not-exist", "def add(a, b): return a+b")
        self.assertEqual(result["status"], "error")

    def test_empty_correction(self):
        result = feedback.record_correction(
            self.log, self.learned, self.exchange_id, "   ")
        self.assertEqual(result["status"], "error")
        self.assertFalse(self.learned.exists())


class TestStats(unittest.TestCase):
    def test_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "exchanges.jsonl"
            learned = Path(tmp) / "learned.jsonl"
            e1 = feedback.log_exchange(log, "q1", "a1")
            e2 = feedback.log_exchange(log, "q2", "a2")
            feedback.record_feedback(log, e1, "up")
            feedback.record_feedback(log, e2, "down")
            feedback.record_feedback(log, e2, "down")
            feedback.record_correction(log, learned, e1,
                                       "def f():\n    return 1")
            s = feedback.stats(log, learned)
            self.assertEqual(s["exchanges"], 2)
            self.assertEqual(s["up"], 1)
            self.assertEqual(s["down"], 2)
            self.assertEqual(s["learned_pairs"], 1)

    def test_empty_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = feedback.stats(Path(tmp) / "nope.jsonl", Path(tmp) / "nope2.jsonl")
            self.assertEqual((s["exchanges"], s["up"], s["down"],
                              s["learned_pairs"]), (0, 0, 0, 0))


if __name__ == "__main__":
    unittest.main()
