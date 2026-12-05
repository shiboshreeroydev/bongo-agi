"""Tests for quantize.py's torchao version guard.

Run:  python -m pytest tests/ -q        (or: python -m unittest discover -s tests)
quantize.py has no heavy imports at module level, so it imports without
torch/transformers/peft installed. The guard itself only needs
importlib.metadata.
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import quantize  # noqa: E402


class TestTorchaoGuard(unittest.TestCase):
    def test_no_torchao_installed_is_ok(self):
        with mock.patch("importlib.metadata.version",
                        side_effect=Exception("not installed")):
            self.assertIsNone(quantize.check_torchao())

    def test_new_torchao_is_ok(self):
        with mock.patch("importlib.metadata.version", return_value="0.16.0"):
            self.assertIsNone(quantize.check_torchao())
        with mock.patch("importlib.metadata.version", return_value="0.17.1"):
            self.assertIsNone(quantize.check_torchao())

    def test_old_torchao_reports_a_fix(self):
        # The version Kaggle preinstalled (0.10.0) breaks PEFT's merge.
        with mock.patch("importlib.metadata.version", return_value="0.10.0"):
            problem = quantize.check_torchao()
        self.assertIsNotNone(problem)
        self.assertIn("0.10.0", problem)
        self.assertIn("torchao", problem)
        self.assertIn("pip uninstall -y torchao", problem)

    def test_merge_refuses_old_torchao_by_default(self):
        # merge_and_convert must fail BEFORE loading any weights when the
        # installed torchao is too old (exit code 2, clear message).
        with mock.patch("importlib.metadata.version", return_value="0.10.0"):
            code = quantize.merge_and_convert(
                base="Qwen/Qwen2.5-Coder-1.5B-Instruct",
                adapter="output/bongo-agi-v1.0",
                out="output/bongo-agi-v1.0-Q4_K_M.gguf",
                quant="Q4_K_M", device="cpu")
        self.assertEqual(code, 2)

    def test_allow_old_torchao_skips_the_guard(self):
        # With the escape hatch the guard is skipped and the merge proceeds
        # to the (missing) dependency check instead of failing on torchao.
        with mock.patch("importlib.metadata.version", return_value="0.10.0"):
            with mock.patch("quantize.check_torchao") as guard:
                quantize.merge_and_convert(
                    base="Qwen/Qwen2.5-Coder-1.5B-Instruct",
                    adapter="output/bongo-agi-v1.0",
                    out="output/bongo-agi-v1.0-Q4_K_M.gguf",
                    quant="Q4_K_M", device="cpu",
                    allow_old_torchao=True)
                guard.assert_not_called()


if __name__ == "__main__":
    unittest.main()
