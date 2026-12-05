"""Tests for repo.py — project-aware retriever.

Run:  .venv/bin/python -m pytest tests/test_agent.py tests/test_repo.py -q
Builds a tiny fake project in tmp_path; nothing is read outside it.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from repo import format_context, retrieve, tokenize


@pytest.fixture()
def project(tmp_path):
    """A fake project with one clearly-relevant file and many traps."""
    root = tmp_path / "proj"
    (root / "billing").mkdir(parents=True)
    (root / "auth").mkdir()
    (root / "views").mkdir()

    # The file the task is really about: shares invoice/total/tax/calculate.
    (root / "billing" / "invoice.py").write_text(
        "def calculate_invoice_total(items, tax_rate):\n"
        "    subtotal = sum(item.price for item in items)\n"
        "    tax = subtotal * tax_rate\n"
        "    return subtotal + tax\n"
    )
    # Shares only "tax".
    (root / "billing" / "tax.py").write_text(
        "DEFAULT_TAX_RATE = 0.15\n"
    )
    # Unrelated file.
    (root / "auth" / "login.py").write_text(
        "def login(username, password):\n"
        "    return check_session(username, password)\n"
    )
    (root / "README.md").write_text("# Fake project\n\nNothing to see here.\n")
    # Blade template that mentions invoice (readable, allowed suffix).
    (root / "views" / "invoice.blade.php").write_text(
        "<h1>Invoice</h1>\n<p>{{ $invoice->number }}</p>\n"
    )

    # --- traps: all contain the task's keywords but must NEVER be read ---
    (root / ".env").write_text("SECRET_KEY=abc123\nDATABASE_URL=sqlite:///x\nINVOICE_TOKEN=zzz\n")
    (root / ".env.local").write_text("INVOICE_TOTAL_TAX=1\n")
    (root / "storage").mkdir()
    (root / "storage" / "cache.py").write_text("invoice total tax calculate\n" * 50)
    (root / "vendor").mkdir()
    (root / "vendor" / "pkg.py").write_text("invoice total tax calculate\n" * 50)
    (root / "node_modules").mkdir()
    (root / "node_modules" / "x.js").write_text("invoice total tax calculate\n" * 50)
    (root / ".git").mkdir()
    (root / ".git" / "config.py").write_text("invoice total tax calculate\n" * 50)
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "invoice.py").write_text("invoice total tax calculate\n" * 50)
    # Oversized file (>200KB) full of the keywords.
    (root / "billing" / "big.py").write_text("invoice total tax calculate\n" * 12000)
    # Disallowed suffix, even with the keywords.
    (root / "billing" / "notes.txt").write_text("invoice total tax calculate\n" * 50)
    return root


class TestTokenize:
    def test_lowercases_and_drops_stop_words(self):
        tokens = tokenize("Fix the Invoice TOTAL bug, please")
        assert tokens == {"invoice", "total"}
        assert "fix" not in tokens
        assert "the" not in tokens


class TestRetrieve:
    def test_relevant_file_ranks_first(self, project):
        results = retrieve(project, "calculate invoice total with tax")
        assert results
        assert results[0]["path"] == "billing/invoice.py"
        assert "calculate_invoice_total" in results[0]["content"]
        # The tax-only file ranks below the invoice file.
        paths = [r["path"] for r in results]
        assert paths.index("billing/invoice.py") < paths.index("billing/tax.py")

    def test_smaller_relevant_file_preferred_on_tie(self, tmp_path):
        root = tmp_path / "tie"
        root.mkdir()
        (root / "long.py").write_text(
            "# " + ("filler word " * 500) + "\n"
            "def invoice_total():\n    return 42\n"
        )
        (root / "short.py").write_text("def invoice_total():\n    return 42\n")
        # A third, unrelated doc so the shared tokens get non-zero IDF
        # (with only 2 docs sharing them, log(2/2) = 0 and size can't matter).
        (root / "other.py").write_text("def unrelated():\n    return 0\n")
        results = retrieve(root, "invoice total")
        assert [r["path"] for r in results] == ["short.py", "long.py"]

    def test_excluded_dirs_and_files_never_read(self, project):
        results = retrieve(project, "calculate invoice total with tax", top_n=10)
        paths = [r["path"] for r in results]
        assert ".env" not in paths
        assert ".env.local" not in paths
        assert "billing/big.py" not in paths
        assert "billing/notes.txt" not in paths
        assert not any(p.startswith(("storage/", "vendor/", "node_modules/",
                                     ".git/", "__pycache__/")) for p in paths)
        # No secret content leaks through either.
        joined = "\n".join(r["content"] for r in results)
        assert "SECRET_KEY" not in joined
        assert "abc123" not in joined

    def test_blade_templates_are_readable(self, project):
        results = retrieve(project, "invoice template", top_n=10)
        assert "views/invoice.blade.php" in [r["path"] for r in results]

    def test_char_budget_respected(self, project):
        results = retrieve(project, "calculate invoice total with tax",
                           top_n=10, char_budget=100)
        total = sum(len(r["content"]) for r in results)
        assert total <= 100
        assert total > 0

    def test_top_n_respected(self, project):
        results = retrieve(project, "invoice", top_n=2)
        assert len(results) <= 2

    def test_no_match_returns_empty(self, project):
        assert retrieve(project, "quantum entanglement") == []

    def test_empty_task_returns_empty(self, project):
        assert retrieve(project, "fix the bug") == []  # all stop-words

    def test_missing_root_raises(self, tmp_path):
        with pytest.raises(ValueError, match="not a directory"):
            retrieve(tmp_path / "nope", "invoice")

    def test_scores_descend(self, project):
        results = retrieve(project, "calculate invoice total with tax", top_n=10)
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)


class TestFormatContext:
    def test_renders_path_headers(self, project):
        results = retrieve(project, "calculate invoice total with tax", top_n=1)
        ctx = format_context(results)
        assert ctx.startswith("--- billing/invoice.py ---\n")
        assert "calculate_invoice_total" in ctx

    def test_empty_is_empty(self):
        assert format_context([]) == ""
