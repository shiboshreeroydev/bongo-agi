"""Tests for training config validation and prompt building.

Run:  python -m pytest tests/ -q        (or: python -m unittest discover -s tests)
The config tests need PyYAML; they are skipped if it is missing.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import yaml  # noqa: F401
except ImportError:
    yaml = None

import train  # noqa: E402


class TestConfig(unittest.TestCase):
    @unittest.skipUnless(yaml, "PyYAML not installed")
    def test_config_loads_and_validates(self):
        cfg = train.load_config(str(ROOT / "train_config.yaml"))
        errors = train.validate_config(cfg)
        self.assertEqual(errors, [], f"config errors: {errors}")

    @unittest.skipUnless(yaml, "PyYAML not installed")
    def test_config_values(self):
        cfg = train.load_config(str(ROOT / "train_config.yaml"))
        self.assertEqual(cfg["base_model"], "Qwen/Qwen2.5-Coder-1.5B-Instruct")
        self.assertEqual(cfg["lora"]["r"], 16)
        self.assertEqual(cfg["lora"]["alpha"], 32)
        self.assertEqual(cfg["learning_rate"], 2e-4)
        self.assertEqual(cfg["num_train_epochs"], 2)
        self.assertEqual(cfg["seed"], 42)
        self.assertTrue(cfg["load_in_4bit"])
        self.assertEqual(cfg["bnb_4bit_quant_type"], "nf4")

    @unittest.skipUnless(yaml, "PyYAML not installed")
    def test_config_uses_trl1x_fp16_setup(self):
        """Backported from the first real Kaggle run (2026-12-06, T4 x2):
        TRL 1.x API (warmup_steps, max_length) and fp16 throughout — a T4
        (compute cap 7.5) has no bf16 GEMM and GradScaler cannot unscale
        bf16 grads."""
        cfg = train.load_config(str(ROOT / "train_config.yaml"))
        self.assertEqual(cfg["bnb_4bit_compute_dtype"], "float16")
        self.assertFalse(cfg["bf16"])
        self.assertTrue(cfg["fp16"])
        self.assertEqual(cfg["warmup_steps"], 5)
        self.assertEqual(cfg["max_length"], 2048)
        self.assertNotIn("warmup_ratio", cfg)
        self.assertNotIn("max_seq_length", cfg)
        errors = train.validate_config(cfg)
        self.assertEqual(errors, [], f"config errors: {errors}")

    @unittest.skipUnless(yaml, "PyYAML not installed")
    def test_validator_rejects_old_trl_keys(self):
        cfg = train.load_config(str(ROOT / "train_config.yaml"))
        cfg["warmup_ratio"] = 0.03
        self.assertTrue(any("warmup_ratio" in e for e in train.validate_config(cfg)))
        cfg = train.load_config(str(ROOT / "train_config.yaml"))
        cfg["max_seq_length"] = 2048
        self.assertTrue(any("max_seq_length" in e for e in train.validate_config(cfg)))

    @unittest.skipUnless(yaml, "PyYAML not installed")
    def test_bad_config_reports_errors(self):
        cfg = train.load_config(str(ROOT / "train_config.yaml"))
        cfg["learning_rate"] = -1.0
        self.assertTrue(train.validate_config(cfg))


class TestPromptTemplate(unittest.TestCase):
    def test_system_prompt_names_author(self):
        self.assertIn("Bongo-AGI", train.SYSTEM_PROMPT)
        self.assertIn("Shiboshree Roy", train.SYSTEM_PROMPT)
        self.assertIn("coding", train.SYSTEM_PROMPT.lower())

    def test_build_prompt_structure(self):
        example = {
            "instruction": "Write a function that adds two numbers.",
            "input": "",
            "output": "def add(a, b):\n    return a + b",
            "category": "python",
        }
        prompt = train.build_prompt(example)
        self.assertIn("<|im_start|>system", prompt)
        self.assertIn("Bongo-AGI", prompt)
        self.assertIn("Write a function that adds two numbers.", prompt)
        self.assertIn("def add(a, b):", prompt)
        self.assertIn("<|im_start|>assistant", prompt)
        self.assertTrue(prompt.rstrip().endswith("<|im_end|>"))

    def test_build_prompt_with_input(self):
        example = {
            "instruction": "Fix the bug.",
            "input": "def f(x):\n    return x / 0",
            "output": "def f(x):\n    return x",
            "category": "debugging",
        }
        prompt = train.build_prompt(example)
        self.assertIn("def f(x):", prompt)
        self.assertIn("Fix the bug.", prompt)


if __name__ == "__main__":
    unittest.main()
