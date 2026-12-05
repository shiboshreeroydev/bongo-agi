"""Tests for the serve.py API (mock mode + no-model mode).

Run:  python -m pytest tests/ -q        (or: python -m unittest discover -s tests)
Needs fastapi + httpx (see requirements.txt). Skipped if they are missing.
"""

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from fastapi.testclient import TestClient  # noqa: F401
    import serve  # noqa: F401
    FASTAPI_OK = True
except ImportError:
    FASTAPI_OK = False


@unittest.skipUnless(FASTAPI_OK, "fastapi/httpx not installed")
class TestServeMock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        serve.backend.configure(None, "auto", True)  # mock mode
        cls.client = TestClient(serve.app)

    def test_health_ok_in_mock(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")
        self.assertTrue(r.json()["mock"])

    def test_models_lists_bongo(self):
        r = self.client.get("/v1/models")
        self.assertEqual(r.status_code, 200)
        ids = [m["id"] for m in r.json()["data"]]
        self.assertIn("bongo-agi-v1.0", ids)

    def test_chat_completions_mock_answer(self):
        r = self.client.post("/v1/chat/completions", json={
            "model": "bongo-agi-v1.0",
            "messages": [{"role": "user",
                          "content": "Write a Python function to add two numbers"}],
        })
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["object"], "chat.completion")
        content = body["choices"][0]["message"]["content"]
        self.assertIn("def greet", content)
        self.assertIn("```python", content)

    def test_completions_mock_answer(self):
        r = self.client.post("/v1/completions", json={
            "model": "bongo-agi-v1.0", "prompt": "def add(a, b):",
        })
        self.assertEqual(r.status_code, 200)
        self.assertIn("def greet", r.json()["choices"][0]["text"])

    def test_empty_messages_rejected(self):
        r = self.client.post("/v1/chat/completions", json={
            "model": "bongo-agi-v1.0", "messages": [],
        })
        self.assertEqual(r.status_code, 422)

    def test_web_ui_served(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Bongo", r.text)


@unittest.skipUnless(FASTAPI_OK, "fastapi/httpx not installed")
class TestServeNoModel(unittest.TestCase):
    def test_chat_returns_503_without_model(self):
        serve.backend.configure(None, "auto", False)  # no model, no mock
        client = TestClient(serve.app)
        try:
            r = client.get("/health")
            self.assertEqual(r.json()["status"], "model_unavailable")
            r = client.post("/v1/chat/completions", json={
                "model": "bongo-agi-v1.0",
                "messages": [{"role": "user", "content": "hi"}],
            })
            self.assertEqual(r.status_code, 503)
            self.assertIn("model_not_loaded", r.text)
        finally:
            serve.backend.configure(None, "auto", True)  # restore mock


if __name__ == "__main__":
    unittest.main()
