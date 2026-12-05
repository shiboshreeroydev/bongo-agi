"""Tests for app.py — the Bongo-AGI v1.0 Gradio demo.

Run:  .venv/bin/python -m pytest tests/test_app.py -q
No model weights, no network, no Kaggle: backends are stubbed or mocked,
and feedback is exercised against temp files.
"""

import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# NOTE: import app BEFORE gradio. app.py strips bracketed IPv6 entries
# such as "[::1]" from NO_PROXY before importing gradio, because httpx
# (used by gradio at import time) chokes on them
# (httpx InvalidURL: Invalid port: ':1]'). Importing gradio first here
# would fail on machines whose environment exports that NO_PROXY.
import app  # noqa: E402

import gradio as gr  # noqa: E402

import feedback  # noqa: E402

CANNED_CODE = (
    "```python\n"
    "def add(a, b):\n"
    "    return a + b\n"
    "```"
)


def _read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class StubBackend(app.BaseBackend):
    """Records what it was asked; answers with canned code."""

    def __init__(self, answer=CANNED_CODE):
        self.name = "stub"
        self.model_path = "stub (no weights)"
        self.answer = answer
        self.seen: list = []

    def chat(self, messages, temperature, max_tokens):
        self.seen.append((messages, temperature, max_tokens))
        return self.answer


class FailingBackend(app.BaseBackend):
    def __init__(self, message="boom"):
        self.name = "failing"
        self.model_path = "failing"
        self.message = message

    def chat(self, messages, temperature, max_tokens):
        raise app.BackendError(self.message)


class TestParseArgs(unittest.TestCase):
    def test_defaults(self):
        args = app.parse_args([])
        self.assertEqual(args.backend, "hf")
        self.assertIsNone(args.model)
        self.assertEqual(args.ollama_host, app.DEFAULT_OLLAMA_HOST)
        self.assertEqual(args.temperature, 0.2)
        self.assertEqual(args.max_tokens, 512)
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 7860)
        self.assertFalse(args.share)

    def test_ollama_and_share_flags(self):
        args = app.parse_args(["--backend", "ollama", "--model", "bongo-agi",
                               "--ollama-host", "http://127.0.0.1:11434",
                               "--temperature", "0.5", "--max-tokens", "256",
                               "--host", "0.0.0.0", "--port", "7861",
                               "--share"])
        self.assertEqual(args.backend, "ollama")
        self.assertEqual(args.model, "bongo-agi")
        self.assertEqual(args.temperature, 0.5)
        self.assertEqual(args.max_tokens, 256)
        self.assertEqual(args.host, "0.0.0.0")
        self.assertEqual(args.port, 7861)
        self.assertTrue(args.share)

    def test_invalid_backend_rejected(self):
        with self.assertRaises(SystemExit):
            app.parse_args(["--backend", "magic"])


class TestBackendSelection(unittest.TestCase):
    def test_hf_missing_explicit_path_is_clean_error(self):
        args = app.parse_args(["--backend", "hf",
                               "--model", "/nonexistent/bongo-model"])
        with self.assertRaises(app.BackendError) as ctx:
            app.create_backend(args)
        self.assertIn("/nonexistent/bongo-model", str(ctx.exception))
        # A clean message, not a traceback: it must name the fix.
        self.assertIn("--model", str(ctx.exception))

    def test_hf_missing_default_paths_is_clean_error(self):
        # Neither ./bongo-agi-v1.0-merged nor ./output/bongo-agi-v1.0-merged
        # exists in the repo, so the default lookup must fail cleanly.
        self.assertFalse(app.DEFAULT_HF_MODEL.exists())
        self.assertFalse(app.DEFAULT_HF_MODEL_FALLBACK.exists())
        with self.assertRaises(app.BackendError) as ctx:
            app.create_backend(app.parse_args(["--backend", "hf"]))
        msg = str(ctx.exception)
        self.assertIn("bongo-agi-v1.0-merged", msg)
        self.assertIn("output/bongo-agi-v1.0-merged", msg)

    def test_gguf_missing_file_is_clean_error(self):
        args = app.parse_args(["--backend", "gguf",
                               "--model", "/nonexistent/model.gguf"])
        with self.assertRaises(app.BackendError) as ctx:
            app.create_backend(args)
        self.assertIn("/nonexistent/model.gguf", str(ctx.exception))

    def test_gguf_existing_file_builds_backend_without_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "model.gguf"
            gguf.write_bytes(b"GGUF")  # only existence is checked here
            backend = app.create_backend(
                app.parse_args(["--backend", "gguf", "--model", str(gguf)]))
            self.assertIsInstance(backend, app.GGUFBackend)
            self.assertEqual(backend.model_path, str(gguf))

    def test_ollama_backend_builds_without_a_server(self):
        backend = app.create_backend(
            app.parse_args(["--backend", "ollama"]))
        self.assertIsInstance(backend, app.OllamaBackend)
        self.assertEqual(backend.model, "bongo-agi")
        self.assertEqual(backend.host, "http://127.0.0.1:11434")

    def test_failed_backend_replies_with_the_error(self):
        backend = app.FailedBackend("model directory not found: /x")
        with self.assertRaises(app.BackendError) as ctx:
            backend.chat([], 0.2, 512)
        self.assertIn("model directory not found", str(ctx.exception))


class TestOllamaBackendHttp(unittest.TestCase):
    def setUp(self):
        self.backend = app.OllamaBackend("http://127.0.0.1:11434",
                                         "bongo-agi")
        self.messages = [
            {"role": "system", "content": app.SYSTEM_PROMPT},
            {"role": "user", "content": "Write a debounce function"},
        ]

    def _fake_response(self, payload):
        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return json.dumps(payload).encode("utf-8")
        return FakeResp()

    def test_chat_posts_system_prompt_and_returns_content(self):
        seen = {}

        def fake_urlopen(req, timeout=None):
            seen["url"] = req.full_url
            seen["body"] = json.loads(req.data.decode("utf-8"))
            return self._fake_response(
                {"message": {"role": "assistant", "content": CANNED_CODE}})

        with mock.patch.object(urllib.request, "urlopen", fake_urlopen):
            answer = self.backend.chat(self.messages, 0.2, 512)
        self.assertEqual(answer, CANNED_CODE)
        self.assertEqual(seen["url"], "http://127.0.0.1:11434/api/chat")
        self.assertEqual(seen["body"]["model"], "bongo-agi")
        self.assertFalse(seen["body"]["stream"])
        self.assertEqual(seen["body"]["messages"], self.messages)
        self.assertEqual(seen["body"]["messages"][0]["content"],
                         app.SYSTEM_PROMPT)
        self.assertEqual(seen["body"]["options"]["temperature"], 0.2)
        self.assertEqual(seen["body"]["options"]["num_predict"], 512)

    def test_server_down_is_clean_error_not_traceback(self):
        def fake_urlopen(req, timeout=None):
            raise urllib.error.URLError("Connection refused")

        with mock.patch.object(urllib.request, "urlopen", fake_urlopen):
            with self.assertRaises(app.BackendError) as ctx:
                self.backend.chat(self.messages, 0.2, 512)
        msg = str(ctx.exception)
        self.assertIn("127.0.0.1:11434", msg)
        self.assertIn("ollama serve", msg)

    def test_http_error_surfaces_status(self):
        def fake_urlopen(req, timeout=None):
            raise urllib.error.HTTPError(
                req.full_url, 404, "Not Found", {}, None)

        with mock.patch.object(urllib.request, "urlopen", fake_urlopen):
            with self.assertRaises(app.BackendError) as ctx:
                self.backend.chat(self.messages, 0.2, 512)
        self.assertIn("404", str(ctx.exception))


class TestGGUFBackendMissingLib(unittest.TestCase):
    def test_llama_cpp_missing_is_clean_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "model.gguf"
            gguf.write_bytes(b"GGUF")
            backend = app.GGUFBackend(gguf)
            # Simulate llama-cpp-python not installed.
            with mock.patch.dict(sys.modules, {"llama_cpp": None}):
                with self.assertRaises(app.BackendError) as ctx:
                    backend.chat([{"role": "user", "content": "hi"}],
                                 0.2, 512)
            self.assertIn("llama-cpp-python", str(ctx.exception))


class TestHandleMessage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "exchanges.jsonl"
        self.backend = StubBackend()

    def tearDown(self):
        self.tmp.cleanup()

    def test_canned_answer_and_system_prompt_sent(self):
        history, state, cleared = app.handle_message(
            "Write a function to add two numbers", [], {"exchange_id": None},
            self.backend, 0.2, 512, log_path=self.log)
        self.assertEqual(cleared, "")
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0],
                         {"role": "user",
                          "content": "Write a function to add two numbers"})
        self.assertEqual(history[1]["role"], "assistant")
        self.assertIn("def add", history[1]["content"])
        # The model was called with the system prompt first.
        sent, temp, max_tokens = self.backend.seen[0]
        self.assertEqual(sent[0], {"role": "system",
                                   "content": app.SYSTEM_PROMPT})
        self.assertEqual(sent[1]["content"],
                         "Write a function to add two numbers")
        self.assertEqual((temp, max_tokens), (0.2, 512))
        # The exchange was logged and the id is in the state.
        self.assertTrue(state["exchange_id"])
        rows = _read_jsonl(self.log)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["exchange_id"], state["exchange_id"])
        self.assertEqual(rows[0]["prompt"],
                         "Write a function to add two numbers")

    def test_empty_message_is_ignored(self):
        history, state, cleared = app.handle_message(
            "   ", [], {"exchange_id": None}, self.backend, 0.2, 512,
            log_path=self.log)
        self.assertEqual((history, state, cleared),
                         ([], {"exchange_id": None}, ""))
        self.assertEqual(self.backend.seen, [])
        self.assertFalse(self.log.exists())

    def test_backend_failure_becomes_error_reply_not_fake_answer(self):
        history, state, _ = app.handle_message(
            "Write a function", [], {"exchange_id": None},
            FailingBackend("model directory not found: /x"), 0.2, 512,
            log_path=self.log)
        reply = history[1]["content"]
        self.assertIn("model directory not found", reply)
        self.assertNotIn("def add", reply)  # no fake answer
        self.assertTrue(reply.startswith("⚠️"))
        # The failed exchange is still logged, so it can be rated.
        self.assertTrue(state["exchange_id"])


class TestFeedbackWiring(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = Path(self.tmp.name) / "exchanges.jsonl"
        self.learned = Path(self.tmp.name) / "learned.jsonl"
        self.exchange_id = feedback.log_exchange(
            self.log, "Write a Python function to add two numbers",
            "bad code")
        self.state = {"exchange_id": self.exchange_id,
                      "prompt": "Write a Python function to add two numbers"}

    def tearDown(self):
        self.tmp.cleanup()

    def test_thumbs_up_saves_rating_via_feedback(self):
        status = app.handle_rating("up", self.state, log_path=self.log)
        self.assertIn("rating saved", status)
        rows = [r for r in _read_jsonl(self.log) if r["type"] == "feedback"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["rating"], "up")
        self.assertEqual(rows[0]["exchange_id"], self.exchange_id)

    def test_thumbs_down_saves_rating(self):
        status = app.handle_rating("down", self.state, log_path=self.log)
        self.assertIn("rating saved", status)
        rows = [r for r in _read_jsonl(self.log) if r["type"] == "feedback"]
        self.assertEqual(rows[0]["rating"], "down")

    def test_rating_without_an_answer(self):
        status = app.handle_rating("up", {"exchange_id": None},
                                   log_path=self.log)
        self.assertIn("No answer to rate yet", status)

    def test_correction_saves_a_learned_pair(self):
        status, cleared = app.handle_correction(
            "def add(a, b):\n    return a + b", self.state,
            log_path=self.log, learned_path=self.learned)
        self.assertIn("Saved as a learning pair", status)
        self.assertEqual(cleared, "")
        rows = _read_jsonl(self.learned)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["instruction"],
                         "Write a Python function to add two numbers")
        self.assertEqual(rows[0]["output"], "def add(a, b):\n    return a + b")
        self.assertEqual(rows[0]["category"], "learned")

    def test_duplicate_correction_reported(self):
        code = "def add(a, b):\n    return a + b"
        app.handle_correction(code, self.state, log_path=self.log,
                              learned_path=self.learned)
        status, _ = app.handle_correction(code, self.state, log_path=self.log,
                                          learned_path=self.learned)
        self.assertIn("Duplicate — already saved", status)
        self.assertEqual(len(_read_jsonl(self.learned)), 1)

    def test_correction_with_secret_is_blocked(self):
        status, _ = app.handle_correction(
            "password = 'hunter2'\ndef add(a, b):\n    return a + b",
            self.state, log_path=self.log, learned_path=self.learned)
        self.assertIn("Blocked: looks like a secret", status)
        self.assertFalse(self.learned.exists())

    def test_correction_without_an_answer(self):
        status, _ = app.handle_correction(
            "def add(a, b): return a + b", {"exchange_id": None},
            log_path=self.log, learned_path=self.learned)
        self.assertIn("No answer to correct yet", status)
        self.assertFalse(self.learned.exists())


class TestBuildDemo(unittest.TestCase):
    def test_builds_blocks_without_launching(self):
        demo = app.build_demo(StubBackend())
        self.assertIsInstance(demo, gr.Blocks)

    def test_builds_blocks_with_startup_error_banner(self):
        demo = app.build_demo(
            app.FailedBackend("model directory not found: /x"),
            error="model directory not found: /x")
        self.assertIsInstance(demo, gr.Blocks)


if __name__ == "__main__":
    unittest.main()
