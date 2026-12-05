"""Tests for the Kaggle notebook file (structure only — not executed).

Run:  python -m pytest tests/ -q        (or: python -m unittest discover -s tests)
nbformat validation runs when nbformat is installed, otherwise a
plain-JSON structure check runs instead.
"""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:
    import nbformat  # noqa: F401
    NBFORMAT_OK = True
except ImportError:
    NBFORMAT_OK = False


class TestNotebook(unittest.TestCase):
    def test_notebook_is_valid_json_with_cells(self):
        nb = json.loads((ROOT / "bongo-agi-train.ipynb").read_text())
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 10)
        kinds = {c["cell_type"] for c in nb["cells"]}
        self.assertIn("code", kinds)
        self.assertIn("markdown", kinds)

    @unittest.skipUnless(NBFORMAT_OK, "nbformat not installed")
    def test_notebook_validates_with_nbformat(self):
        nb = nbformat.read(str(ROOT / "bongo-agi-train.ipynb"), as_version=4)
        nbformat.validate(nb)
        self.assertEqual(len(nb.cells), 15)

    def test_notebook_mentions_key_steps(self):
        text = (ROOT / "bongo-agi-train.ipynb").read_text()
        for keyword in ("Qwen2.5-Coder-1.5B", "nvidia-smi", "merge",
                        "kaggle", "train.py"):
            self.assertIn(keyword, text, f"notebook missing step: {keyword}")

    def test_notebook_uses_trl1x_fp16_setup(self):
        """Backported from the first real Kaggle run (2026-12-06, T4 x2):
        TRL 1.x API + fp16 throughout; no stale warmup_ratio /
        max_seq_length / bfloat16 anywhere."""
        text = (ROOT / "bongo-agi-train.ipynb").read_text()
        for keyword in ("warmup_steps", "max_length", "float16",
                        "torchao", "LoRA weights cast to float32"):
            self.assertIn(keyword, text, f"notebook missing fix: {keyword}")
        for stale in ("warmup_ratio", "max_seq_length", "bfloat16",
                      "torch.bfloat16"):
            self.assertNotIn(stale, text,
                             f"notebook still has stale string: {stale}")


if __name__ == "__main__":
    unittest.main()
