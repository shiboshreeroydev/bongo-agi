"""Tests for agent.py — agentic coding loop, tools, sandboxing, planning.

Run:  .venv/bin/python -m pytest tests/test_agent.py tests/test_repo.py -q
Uses a fake model backend only; no server, weights or network needed.
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import agent
from agent import (
    Agent,
    AgentTools,
    CommandRejectedError,
    PathEscapeError,
    PlanError,
    ServeBackend,
    extract_code,
    parse_file_plan,
)

BROKEN_CODE = "```python\nimport sys\nsys.exit(1)\n```\n"
FIXED_CODE = "```python\nprint('hello bongo')\n```\n"


class FakeBackend:
    """Returns canned replies in sequence; repeats the last one forever."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0
        self.prompts = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply


@pytest.fixture()
def workdir(tmp_path):
    return tmp_path / "work"


# ---------------------------------------------------------------------------
# Plan parsing
# ---------------------------------------------------------------------------


class TestParseFilePlan:
    def test_fenced_plan_block(self):
        text = (
            "Here is the plan:\n"
            "```plan\n"
            "main.py: entry point, prints the result\n"
            "utils.py: helper functions used by main.py\n"
            "```\n"
        )
        plan = parse_file_plan(text)
        assert plan == [
            {"path": "main.py", "purpose": "entry point, prints the result"},
            {"path": "utils.py", "purpose": "helper functions used by main.py"},
        ]

    def test_json_plan_bare(self):
        text = json.dumps([
            {"path": "app.py", "purpose": "main app"},
            {"path": "test_app.py", "purpose": "tests"},
        ])
        assert parse_file_plan(text) == [
            {"path": "app.py", "purpose": "main app"},
            {"path": "test_app.py", "purpose": "tests"},
        ]

    def test_json_plan_fenced(self):
        text = (
            "```json\n"
            '[{"path": "a.py", "purpose": "does A"}]\n'
            "```\n"
        )
        assert parse_file_plan(text) == [{"path": "a.py", "purpose": "does A"}]

    def test_malformed_plan_line_raises(self):
        text = "```plan\nmain.py\nutils.py: helpers\n```\n"
        with pytest.raises(PlanError, match="Malformed plan line"):
            parse_file_plan(text)

    def test_empty_plan_raises(self):
        with pytest.raises(PlanError, match="empty"):
            parse_file_plan("```plan\n```\n")
        with pytest.raises(PlanError, match="empty"):
            parse_file_plan("[]")
        with pytest.raises(PlanError, match="empty"):
            parse_file_plan("")

    def test_unparseable_text_raises(self):
        with pytest.raises(PlanError, match="Could not parse"):
            parse_file_plan("Just some prose, no plan at all.")


class TestExtractCode:
    def test_fenced_block(self):
        assert extract_code("Here:\n```python\nx = 1\n```\nDone") == "x = 1"

    def test_bare_code_returned_as_is(self):
        assert extract_code("x = 1\nprint(x)") == "x = 1\nprint(x)"

    def test_empty_raises(self):
        with pytest.raises(agent.AgentError):
            extract_code("")


# ---------------------------------------------------------------------------
# Tools: path sandboxing + command allow-list
# ---------------------------------------------------------------------------


class TestTools:
    def test_write_and_read_inside_dir(self, workdir):
        tools = AgentTools(workdir)
        tools.write_file("sub/hello.py", "print(1)\n")
        assert tools.read_file("sub/hello.py") == "print(1)\n"
        assert tools.file_exists("sub/hello.py")

    def test_write_path_escape_rejected(self, workdir):
        tools = AgentTools(workdir)
        with pytest.raises(PathEscapeError, match="escapes the working directory"):
            tools.write_file("../evil.py", "x")
        with pytest.raises(PathEscapeError, match="escapes the working directory"):
            tools.write_file("sub/../../evil.py", "x")
        with pytest.raises(PathEscapeError, match="escapes the working directory"):
            tools.write_file("/tmp/evil.py", "x")

    def test_read_path_escape_rejected(self, workdir):
        tools = AgentTools(workdir)
        with pytest.raises(PathEscapeError):
            tools.read_file("../secret.txt")

    def test_run_command_success_captures_output(self, workdir):
        tools = AgentTools(workdir)
        tools.write_file("hello.py", "print('hi')\n")
        result = tools.run_command("python3 hello.py")
        assert result["returncode"] == 0
        assert result["stdout"] == "hi\n"
        assert result["timed_out"] is False

    def test_run_command_nonzero_is_data_not_exception(self, workdir):
        tools = AgentTools(workdir)
        tools.write_file("bad.py", "import sys; sys.exit(3)\n")
        result = tools.run_command("python3 bad.py")
        assert result["returncode"] == 3
        assert result["timed_out"] is False

    @pytest.mark.parametrize("cmd", [
        "rm -rf /",
        "rm hello.py",
        "sudo apt update",
        "curl http://example.com",
        "wget http://example.com/x.py",
        "python3 hello.py; rm hello.py",
        "python3 hello.py && ls",
        "python3 hello.py | cat",
        "python3 hello.py > out.txt",
        "ls *.py",
        "cat /etc/passwd",
        "python3 ../escape.py",
        "python3 `whoami`",
        "python3 $(whoami)",
    ])
    def test_rejected_commands(self, workdir, cmd):
        tools = AgentTools(workdir)
        with pytest.raises(CommandRejectedError):
            tools.run_command(cmd)

    @pytest.mark.parametrize("cmd", [
        "ls",
        "ls -la",
        "cat hello.py",
        "python3 hello.py",
        "pytest -q",
        "php -v",
        "node --version",
    ])
    def test_allowed_commands_not_rejected_for_allowlist(self, workdir, cmd):
        # These must pass validation (they may fail to run, e.g. php/node
        # missing, but must NOT raise CommandRejectedError).
        tools = AgentTools(workdir)
        tools.write_file("hello.py", "print('hi')\n")
        try:
            tools.run_command(cmd)
        except CommandRejectedError:
            pytest.fail(f"{cmd!r} should be allow-listed")

    def test_timeout(self, workdir):
        tools = AgentTools(workdir, timeout=1)
        tools.write_file("sleepy.py", "import time; time.sleep(10)\n")
        result = tools.run_command("python3 sleepy.py")
        assert result["timed_out"] is True
        assert result["returncode"] is None


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


class TestAgentRun:
    def test_failing_first_run_then_fixed(self, workdir):
        backend = FakeBackend([BROKEN_CODE, FIXED_CODE])
        ag = Agent(backend, workdir)
        result = ag.run("Print hello bongo", entry_file="main.py")
        assert result["success"] is True
        assert result["iterations"] == 2
        assert "hello bongo" in result["final_code"]
        assert result["last_run"]["returncode"] == 0
        assert result["last_run"]["stdout"] == "hello bongo\n"
        assert (workdir / "main.py").read_text() == "print('hello bongo')"
        # The fix prompt must have included the failure output.
        assert "Exit code" in backend.prompts[1]

    def test_first_try_success(self, workdir):
        backend = FakeBackend([FIXED_CODE])
        ag = Agent(backend, workdir)
        result = ag.run("Print hello bongo")
        assert result["success"] is True
        assert result["iterations"] == 1

    def test_never_fixed_stops_after_five(self, workdir):
        backend = FakeBackend([BROKEN_CODE])
        ag = Agent(backend, workdir)
        result = ag.run("Impossible task")
        assert result["success"] is False
        assert result["iterations"] == 5
        assert backend.calls == 5
        assert result["last_run"]["returncode"] == 1

    def test_custom_run_command_and_timeout(self, workdir):
        # A slow program: the loop must record the timeout, not hang.
        backend2 = FakeBackend([
            "```python\nimport time; time.sleep(10); print('late')\n```\n"
        ])
        ag2 = Agent(backend2, workdir, timeout=1, max_iterations=1)
        result = ag2.run("Slow task")
        assert result["success"] is False
        assert result["last_run"]["timed_out"] is True

    def test_no_code_from_model_raises(self, workdir):
        backend = FakeBackend([""])
        ag = Agent(backend, workdir)
        with pytest.raises(agent.AgentError, match="no code"):
            ag.run("Empty reply")


# ---------------------------------------------------------------------------
# Multi-file generation
# ---------------------------------------------------------------------------

PLAN_REPLY = (
    "```plan\n"
    "main.py: entry point, adds 2 and 3 and prints the result\n"
    "utils.py: add(a, b) helper\n"
    "```\n"
)
MAIN_CODE = "```python\nfrom utils import add\nprint(add(2, 3))\n```\n"
UTILS_CODE = "```python\ndef add(a, b):\n    return a + b\n```\n"


class TestAgentMultiFile:
    def test_plan_then_generate_each_file(self, workdir):
        backend = FakeBackend([PLAN_REPLY, MAIN_CODE, UTILS_CODE])
        ag = Agent(backend, workdir)
        result = ag.run_multi_file("Build a tiny adder CLI")
        assert result["success"] is True
        assert result["iterations"] == 0  # first verification run passed
        assert result["plan"] == [
            {"path": "main.py", "purpose": "entry point, adds 2 and 3 and prints the result"},
            {"path": "utils.py", "purpose": "add(a, b) helper"},
        ]
        assert (workdir / "main.py").read_text() == "from utils import add\nprint(add(2, 3))"
        assert (workdir / "utils.py").read_text() == "def add(a, b):\n    return a + b"
        assert result["last_run"]["stdout"] == "5\n"
        # The second file's prompt saw the first file (context chaining).
        assert "utils" in backend.prompts[1] or "main.py" in backend.prompts[2]

    def test_multi_file_fix_round_targets_named_file(self, workdir):
        broken_main = "```python\nfrom utils import add\nprint(addd(2, 3))\n```\n"
        fix_reply = (
            "FILE: main.py\n"
            "```python\nfrom utils import add\nprint(add(2, 3))\n```\n"
        )
        backend = FakeBackend([PLAN_REPLY, broken_main, UTILS_CODE, fix_reply])
        ag = Agent(backend, workdir)
        result = ag.run_multi_file("Build a tiny adder CLI")
        assert result["success"] is True
        assert result["iterations"] == 1
        assert result["last_run"]["stdout"] == "5\n"

    def test_bad_plan_aborts_before_writing(self, workdir):
        backend = FakeBackend(["no plan here at all"])
        ag = Agent(backend, workdir)
        with pytest.raises(PlanError):
            ag.run_multi_file("Build something")
        assert not list(workdir.iterdir())

    def test_multi_file_never_fixed(self, workdir):
        fix_reply = "FILE: main.py\n" + BROKEN_CODE
        backend = FakeBackend([PLAN_REPLY, BROKEN_CODE, UTILS_CODE, fix_reply])
        ag = Agent(backend, workdir)
        result = ag.run_multi_file("Build a tiny adder CLI")
        assert result["success"] is False
        assert result["iterations"] == 5


# ---------------------------------------------------------------------------
# ServeBackend (HTTP layer only; stub server, no real model)
# ---------------------------------------------------------------------------


def _stub_server(handler_cls):
    server = HTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


class _OkHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        assert body["model"] == "bongo-agi-v1.0"
        assert body["messages"][0]["role"] == "system"
        assert body["messages"][1]["content"] == "hello"
        payload = json.dumps({
            "choices": [{"message": {"role": "assistant",
                                     "content": "```python\nprint(1)\n```"}}],
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class _UnavailableHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        payload = json.dumps({"error": {"message": "No Bongo-AGI model is loaded.",
                                        "type": "model_unavailable"}}).encode()
        self.send_response(503)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class TestServeBackend:
    def test_generate_posts_openai_shape_and_reads_content(self):
        server = _stub_server(_OkHandler)
        try:
            backend = ServeBackend(
                base_url=f"http://127.0.0.1:{server.server_address[1]}"
            )
            assert backend.generate("hello") == "```python\nprint(1)\n```"
        finally:
            server.shutdown()

    def test_503_becomes_runtime_error(self):
        server = _stub_server(_UnavailableHandler)
        try:
            backend = ServeBackend(
                base_url=f"http://127.0.0.1:{server.server_address[1]}"
            )
            with pytest.raises(RuntimeError, match="503"):
                backend.generate("hello")
        finally:
            server.shutdown()

    def test_unreachable_server_becomes_runtime_error(self):
        backend = ServeBackend(base_url="http://127.0.0.1:1")
        with pytest.raises(RuntimeError, match="Could not reach"):
            backend.generate("hello")
