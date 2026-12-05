"""Tests for the Bongo-AGI dataset builder.

Run:  python -m pytest tests/ -q        (or: python -m unittest discover -s tests)
Only the Python standard library is required for this module.
"""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))

import build_dataset  # noqa: E402


class TestSchemaValidation(unittest.TestCase):
    def test_valid_row_passes(self):
        build_dataset.validate_row(
            {"instruction": "Write a function.", "input": "",
             "output": "def f():\n    return 1", "category": "python"},
            "test", 1,
        )

    def test_missing_field_rejected(self):
        with self.assertRaises(ValueError):
            build_dataset.validate_row(
                {"instruction": "x", "output": "y"}, "test", 1)

    def test_empty_output_rejected(self):
        with self.assertRaises(ValueError):
            build_dataset.validate_row(
                {"instruction": "x", "input": "", "output": "  ",
                 "category": "python"},
                "test", 1)

    def test_placeholder_rejected(self):
        with self.assertRaises(ValueError):
            build_dataset.validate_row(
                {"instruction": "x", "input": "", "output": "TODO: implement",
                 "category": "python"},
                "test", 1)


class TestSecrets(unittest.TestCase):
    def test_secret_patterns_detected(self):
        self.assertTrue(build_dataset.contains_secret("APP_KEY=base64:abc123"))
        self.assertTrue(build_dataset.contains_secret("password = 'hunter2'"))
        self.assertTrue(build_dataset.contains_secret("api_key: 'sk-live-123'"))
        self.assertTrue(build_dataset.contains_secret("AWS_SECRET_ACCESS_KEY=x"))

    def test_clean_code_not_flagged(self):
        self.assertFalse(
            build_dataset.contains_secret("def add(a, b):\n    return a + b"))
        self.assertFalse(
            build_dataset.contains_secret("return $this->hasMany(Order::class);"))

    def test_built_files_have_no_secrets(self):
        for name in ("train.jsonl", "val.jsonl"):
            path = ROOT / "data" / name
            self.assertTrue(path.exists(), f"{name} missing — run build_dataset.py")
            for i, line in enumerate(path.read_text().splitlines(), 1):
                row = json.loads(line)
                self.assertFalse(
                    build_dataset.contains_secret(row["output"])
                    or build_dataset.contains_secret(row["input"]),
                    f"secret pattern in {name}:{i}")


class TestDedup(unittest.TestCase):
    def test_exact_duplicates_removed(self):
        rows = [
            {"instruction": "a", "input": "", "output": "x", "category": "python"},
            {"instruction": "a", "input": "", "output": "x", "category": "python"},
            {"instruction": "b", "input": "", "output": "y", "category": "python"},
        ]
        kept, removed = build_dataset.dedupe(rows)
        self.assertEqual(len(kept), 2)
        self.assertEqual(removed, 1)

    def test_different_outputs_kept(self):
        rows = [
            {"instruction": "a", "input": "", "output": "x", "category": "python"},
            {"instruction": "a", "input": "", "output": "z", "category": "python"},
        ]
        kept, removed = build_dataset.dedupe(rows)
        self.assertEqual(len(kept), 2)
        self.assertEqual(removed, 0)


class TestBuiltDataset(unittest.TestCase):
    def test_seed_file_loads(self):
        rows = build_dataset.load_seed()
        self.assertGreaterEqual(len(rows), 50)
        for row in rows:
            build_dataset.validate_row(row, "seed", 0)

    def test_train_val_split_counts(self):
        train = [json.loads(l) for l in
                 (ROOT / "data" / "train.jsonl").read_text().splitlines() if l.strip()]
        val = [json.loads(l) for l in
               (ROOT / "data" / "val.jsonl").read_text().splitlines() if l.strip()]
        # Expanded v1.0 dataset (2026-12-06): seed 184 + project-mined 728
        # + public 18,387 = 19,299 total, 90/10 split (seed 42).
        self.assertEqual(len(train), 17369)
        self.assertEqual(len(val), 1930)
        self.assertEqual(len(train) + len(val), 19299)
        # No overlap between train and val (by instruction+output hash).
        train_keys = {(r["instruction"], r["output"]) for r in train}
        val_keys = {(r["instruction"], r["output"]) for r in val}
        self.assertFalse(train_keys & val_keys)

    def test_built_dataset_has_expected_sources(self):
        # Every row carries a source tag; the three sources are all present.
        sources = set()
        for name in ("train.jsonl", "val.jsonl"):
            for line in (ROOT / "data" / name).read_text().splitlines():
                if line.strip():
                    sources.add(json.loads(line).get("source", "").split(":")[0])
        self.assertEqual(sources, {"seed", "project", "public"})

    def test_built_dataset_has_no_secrets(self):
        for name in ("train.jsonl", "val.jsonl"):
            for line in (ROOT / "data" / name).read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                self.assertFalse(
                    build_dataset.contains_secret(row["output"])
                    or build_dataset.contains_secret(row["input"]),
                    f"secret pattern in {name}: {row['instruction'][:60]}",
                )


if __name__ == "__main__":
    unittest.main()
