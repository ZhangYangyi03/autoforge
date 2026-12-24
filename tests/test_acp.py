"""ACP stdio server tests: protocol frames, session history and wire hygiene.

The server is how external ACP clients drive AutoForge over stdin/stdout. These
tests use a fake in-process agent so no API key or network call is involved;
run() here means the protocol loop and session bookkeeping, not model quality.
"""
from __future__ import annotations

import contextlib
import io
import json
from types import SimpleNamespace

import pytest

from autoforge import acp


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch, tmp_path):
    old_cwd = __import__("os").getcwd()
    acp._sessions.clear()
    acp._agent = None
    yield
    acp._sessions.clear()
    acp._agent = None
    __import__("os").chdir(old_cwd)


def _reply_of(buf: io.StringIO, req_id):
    for line in buf.getvalue().splitlines():
        obj = json.loads(line)
        if obj.get("id") == req_id:
            return obj
    raise AssertionError("no response for id %r in %r" % (req_id, buf.getvalue()))


def _updates(buf: io.StringIO, session_id):
    out = []
    for line in buf.getvalue().splitlines():
        obj = json.loads(line)
        if obj.get("method") == "session/update" and obj["params"]["sessionId"] == session_id:
            out.append(obj["params"]["update"])
    return out


def _fake_agent(reply="done", emit_progress=True):
    calls = []

    class _Agent:
        def run(self, task, history=None, progress=None):
            calls.append((task, list(history or [])))
            if emit_progress and progress is not None:
                progress("say", {"text": reply})
            return SimpleNamespace(content=reply)

    return _Agent(), calls


# -- protocol surface ------------------------------------------------------
def test_initialize_advertises_protocol_version():
    buf = io.StringIO()
    acp._OUT = buf
    acp._handle_request("initialize", {"protocolVersion": 1}, 1)
    res = _reply_of(buf, 1)["result"]
    assert res["protocolVersion"] == acp.PROTOCOL_VERSION
    assert res["agentCapabilities"]["promptCapabilities"]["image"] is False


def test_unknown_method_returns_method_not_found():
    buf = io.StringIO()
    acp._OUT = buf
    acp._handle_request("session/does-not-exist", {}, "r9")
    err = _reply_of(buf, "r9")["error"]
    assert err["code"] == -32601


def test_text_of_prompt_keeps_text_blocks_only():
    prompt = [
        {"type": "text", "text": "first"},
        {"type": "image", "data": "..."},
        {"type": "text", "text": ""},
        {"type": "text", "text": "second"},
    ]
    assert acp._text_of_prompt(prompt) == "first\nsecond"
    assert acp._text_of_prompt(None) == ""


# -- sessions & prompts ------------------------------------------------------
def test_prompt_streams_progress_and_accumulates_history(monkeypatch):
    agent, calls = _fake_agent(reply="second answer")
    monkeypatch.setattr(acp, "_get_agent", lambda: agent)
    buf = io.StringIO()
    acp._OUT = buf

    acp._handle_request("session/new", {"cwd": None}, 1)
    sid = _reply_of(buf, 1)["result"]["sessionId"]
    acp._run_prompt(2, sid, "first question")

    updates = _updates(buf, sid)
    assert updates == [{
        "sessionUpdate": "agent_message_chunk",
        "content": {"type": "text", "text": "second answer"},
    }]
    assert _reply_of(buf, 2)["result"] == {"stopReason": "end_turn"}

    # A second turn sees the first turn as (user, assistant) Message history.
    acp._run_prompt(3, sid, "second question")
    task2, hist2 = calls[1]
    assert task2 == "second question"
    assert [(m.role, m.content) for m in hist2] == [
        ("user", "first question"), ("assistant", "second answer")]


def test_prompt_does_not_duplicate_text_when_progress_already_sent_it(monkeypatch):
    # The agent reports text via progress during the run; re-sending result.content
    # would render the reply twice in the client.
    agent, _ = _fake_agent(reply="hello", emit_progress=True)
    monkeypatch.setattr(acp, "_get_agent", lambda: agent)
    buf = io.StringIO()
    acp._OUT = buf
    acp._handle_request("session/new", {}, 1)
    sid = _reply_of(buf, 1)["result"]["sessionId"]
    acp._run_prompt(2, sid, "hi")
    texts = [u["content"]["text"] for u in _updates(buf, sid)]
    assert texts == ["hello"]


def test_prompt_unknown_session_and_agent_error_report_without_crashing(monkeypatch):
    buf = io.StringIO()
    acp._OUT = buf
    acp._run_prompt(10, "missing-session", "hi")
    assert _reply_of(buf, 10)["error"]["code"] == -32602

    class _Boom:
        def run(self, *a, **kw):
            raise RuntimeError("model unreachable")

    monkeypatch.setattr(acp, "_get_agent", lambda: _Boom())
    acp._handle_request("session/new", {}, 11)
    sid = _reply_of(buf, 11)["result"]["sessionId"]
    acp._run_prompt(12, sid, "hi")
    err = _reply_of(buf, 12)["error"]
    assert err["code"] == -32000 and "model unreachable" in err["message"]
    # Failed turn is not recorded as a successful exchange in history.
    assert acp._sessions[sid]["turns"] == []


def test_agent_print_does_not_leak_into_protocol_output(monkeypatch):
    class _Noisy:
        def run(self, task, history=None, progress=None):
            print("banner printed by third-party tool")
            return SimpleNamespace(content="clean answer")

    monkeypatch.setattr(acp, "_get_agent", lambda: _Noisy())
    wire = io.StringIO()
    noise = io.StringIO()
    acp._OUT = wire
    acp._sessions["s1"] = {"cwd": ".", "turns": []}
    with contextlib.redirect_stdout(noise):
        acp._run_prompt(5, "s1", "go")
    assert "banner printed by third-party tool" in noise.getvalue()
    for line in wire.getvalue().splitlines():
        json.loads(line)


# -- config resolution ------------------------------------------------------
def test_build_cfg_prefers_configfile_over_shell_env(monkeypatch):
    monkeypatch.setenv("AUTOFORGE_BASE_URL", "http://env-host/v1")
    monkeypatch.setenv("AUTOFORGE_MODEL", "env-model")
    monkeypatch.setenv("AUTOFORGE_API_KEY", "env-key")
    monkeypatch.setattr("autoforge.configfile.load", lambda: {
        "base_url": "http://file-host:8327/v1",
        "model": "file-model",
        "api_key": "file-key",
        "proxy": True,
        "max_tokens": 4096,
    })
    cfg = acp._build_cfg()
    assert cfg["base"] == "http://file-host:8327/v1"
    assert cfg["model"] == "file-model"
    assert cfg["key"] == "file-key"
    assert cfg["proxy"] is True and cfg["max_tokens"] == 4096
    assert cfg["endpoints"] == [{
        "base_url": "http://file-host:8327/v1",
        "model": "file-model",
        "api_key": "file-key",
    }]


def test_build_cfg_local_default_key_without_config(monkeypatch):
    monkeypatch.setattr("autoforge.configfile.load", lambda: {})
    monkeypatch.setenv("AUTOFORGE_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.delenv("AUTOFORGE_API_KEY", raising=False)
    cfg = acp._build_cfg()
    assert cfg["key"] == "ollama"
    assert cfg["endpoints"][0]["api_key"] == "ollama"
