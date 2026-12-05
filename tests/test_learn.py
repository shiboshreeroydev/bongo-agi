"""Tests for learn.py — top-up training + eval-gated promotion.

Run:  python -m pytest tests/test_learn.py -q
No model, no GPU, no weights: training and eval are mocked; only the
dry-run, file handling and promotion logic run for real.
"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import learn
import run_eval  # noqa: E402  (imported via learn's sys.path setup)

CONFIG = str(ROOT / "train_config.yaml")


def _learned_file(path: Path, n: int = 3) -> Path:
    rows = [
        {"instruction": f"Write a Python function f{i}(x) that returns x + {i}",
         "input": "", "output": f"def f{i}(x):\n    return x + {i}",
         "category": "learned", "source": "user-correction"}
        for i in range(n)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return path


class TestDryRun(unittest.TestCase):
    def test_dry_run_validates_and_prints_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            learned = _learned_file(Path(tmp) / "learned.jsonl", n=5)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = learn.main([
                    "--adapter", str(Path(tmp) / "adapter"),
                    "--learned", str(learned),
                    "--out", str(Path(tmp) / "out"),
                    "--config", CONFIG, "--dry-run",
                ])
            out = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("DRY RUN PASSED", out)
            self.assertIn("5 learned pair(s)", out)
            self.assertIn("1 epoch", out)
            self.assertIn("max 50 steps", out)
            self.assertIn("eval gate", out.lower())
            # Dry run must not create any adapter output.
            self.assertFalse((Path(tmp) / "out").exists())

    def test_dry_run_missing_learned_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = learn.main([
                    "--adapter", str(Path(tmp) / "adapter"),
                    "--learned", str(Path(tmp) / "does-not-exist.jsonl"),
                    "--config", CONFIG, "--dry-run",
                ])
            self.assertNotEqual(rc, 0)
            self.assertIn("No learned pairs yet", buf.getvalue())

    def test_dry_run_too_few_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            learned = _learned_file(Path(tmp) / "learned.jsonl", n=2)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = learn.main([
                    "--adapter", str(Path(tmp) / "adapter"),
                    "--learned", str(learned),
                    "--config", CONFIG, "--dry-run",
                ])
            self.assertNotEqual(rc, 0)
            self.assertIn("at least 3", buf.getvalue())

    def test_load_learned_or_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows, msg = learn.load_learned_or_report(str(Path(tmp) / "nope.jsonl"))
            self.assertIsNone(rows)
            self.assertIn("does not exist", msg)
            learned = _learned_file(Path(tmp) / "learned.jsonl", n=4)
            rows, msg = learn.load_learned_or_report(str(learned))
            self.assertEqual(len(rows), 4)
            empty = Path(tmp) / "empty.jsonl"
            empty.write_text("", encoding="utf-8")
            rows, msg = learn.load_learned_or_report(str(empty))
            self.assertIsNone(rows)


class TestEvalGate(unittest.TestCase):
    def _adapters(self, tmp: str):
        old = Path(tmp) / "output" / "bongo-agi-v1.0"
        new = Path(tmp) / "output" / "bongo-agi-v1.0-learned"
        for d in (old, new):
            d.mkdir(parents=True)
            (d / "adapter_model.safetensors").write_text("fake", encoding="utf-8")
        (old / "OLD").write_text("old adapter", encoding="utf-8")
        (new / "NEW").write_text("new adapter", encoding="utf-8")
        return old, new

    def test_promote_when_new_equal(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new = self._adapters(tmp)
            scorer = mock.Mock(side_effect=[
                {"pass_count": 14, "total": 20},
                {"pass_count": 14, "total": 20},
            ])
            gate = learn.evaluate_gate(str(old), str(new), "base",
                                       scorer=scorer)
            self.assertTrue(gate["promoted"])
            self.assertEqual((gate["old_score"], gate["new_score"]), (14, 14))
            # New adapter is now at the old path; previous kept as backup.
            self.assertTrue((old / "NEW").exists())
            self.assertTrue((Path(str(old) + "-previous") / "OLD").exists())
            self.assertFalse(new.exists())

    def test_promote_when_new_better(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new = self._adapters(tmp)
            scorer = mock.Mock(side_effect=[
                {"pass_count": 12, "total": 20},
                {"pass_count": 15, "total": 20},
            ])
            gate = learn.evaluate_gate(str(old), str(new), "base",
                                       scorer=scorer)
            self.assertTrue(gate["promoted"])
            self.assertIn("promoted", gate["reason"])

    def test_reject_when_new_worse_old_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new = self._adapters(tmp)
            scorer = mock.Mock(side_effect=[
                {"pass_count": 15, "total": 20},
                {"pass_count": 12, "total": 20},
            ])
            gate = learn.evaluate_gate(str(old), str(new), "base",
                                       scorer=scorer)
            self.assertFalse(gate["promoted"])
            self.assertEqual((gate["old_score"], gate["new_score"]), (15, 12))
            self.assertIn("WORSE", gate["reason"])
            # Old adapter untouched, new one moved to -rejected.
            self.assertTrue((old / "OLD").exists())
            self.assertFalse(new.exists())
            rejected = Path(str(new) + "-rejected")
            self.assertTrue((rejected / "NEW").exists())
            self.assertEqual(gate["final_path"], str(rejected))


class TestScoreAdapter(unittest.TestCase):
    def test_score_uses_eval_scoring_functions(self):
        # Fake generator returns the reference solution for every task,
        # and the per-task runner is stubbed to PASS — this tests the
        # wiring (load_tasks -> extract_code -> run_one_task -> counts),
        # not the real model.
        tasks = run_eval.load_tasks()
        self.assertEqual(len(tasks), 20)
        fake_outputs = {t["id"]: t["reference"] for t in tasks}
        with mock.patch.object(run_eval, "run_one_task",
                               return_value=(True, "PASS")) as run_one:
            results = learn.score_adapter(
                "fake-adapter", "fake-base",
                generate_fn=lambda prompts: [fake_outputs[t["id"]]
                                             for t in tasks])
        self.assertEqual(results["pass_count"], 20)
        self.assertEqual(results["total"], 20)
        self.assertEqual(run_one.call_count, 20)
        # extract_code really ran: the first task's code is the reference.
        self.assertEqual(results["tasks"][0]["id"], tasks[0]["id"])


class TestMainNoEval(unittest.TestCase):
    def _fake_trained_out(self, tmp: str, out_name: str = "learned-out"):
        out = Path(tmp) / out_name
        out.mkdir(parents=True)
        (out / "adapter_model.safetensors").write_text("fake", encoding="utf-8")
        return out

    def test_no_eval_does_not_promote(self):
        with tempfile.TemporaryDirectory() as tmp:
            learned = _learned_file(Path(tmp) / "learned.jsonl", n=3)
            adapter = Path(tmp) / "adapter"
            adapter.mkdir()
            (adapter / "OLD").write_text("old", encoding="utf-8")
            out = Path(tmp) / "out"
            with mock.patch.object(learn, "run_top_up",
                                   return_value=0) as run_top_up:
                # run_top_up is mocked, so simulate it writing the new adapter.
                def _fake_run(cfg, args):
                    out.mkdir(exist_ok=True)
                    (out / "NEW").write_text("new", encoding="utf-8")
                    return 0
                run_top_up.side_effect = _fake_run
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = learn.main([
                        "--adapter", str(adapter),
                        "--learned", str(learned),
                        "--out", str(out),
                        "--config", CONFIG, "--no-eval",
                    ])
            self.assertEqual(rc, 0)
            self.assertIn("NOT promoted", buf.getvalue())
            self.assertTrue((adapter / "OLD").exists())  # old untouched
            self.assertTrue((out / "NEW").exists())       # new stays in --out

    def test_no_eval_force_promote(self):
        with tempfile.TemporaryDirectory() as tmp:
            learned = _learned_file(Path(tmp) / "learned.jsonl", n=3)
            adapter = Path(tmp) / "adapter"
            adapter.mkdir()
            (adapter / "OLD").write_text("old", encoding="utf-8")
            out = Path(tmp) / "out"
            with mock.patch.object(learn, "run_top_up", return_value=0):
                def _fake_run(cfg, args):
                    out.mkdir(exist_ok=True)
                    (out / "NEW").write_text("new", encoding="utf-8")
                    return 0
                learn.run_top_up.side_effect = _fake_run
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = learn.main([
                        "--adapter", str(adapter),
                        "--learned", str(learned),
                        "--out", str(out),
                        "--config", CONFIG, "--no-eval", "--force-promote",
                    ])
            self.assertEqual(rc, 0)
            self.assertTrue((adapter / "NEW").exists())
            self.assertIn("WITHOUT eval", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
