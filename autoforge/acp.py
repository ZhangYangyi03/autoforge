"""ACP (Agent Client Protocol) stdio server for AutoForge.

Speaks newline-delimited JSON-RPC 2.0 over stdin/stdout so an ACP client (DS Bot,
Zed, or a bridge from another agent host) can run AutoForge as a local agent.
One ACP session maps to one AutoForge conversation; each session/prompt runs
the agent on the new task with the conversation history so far.

stdout is reserved for protocol frames. Everything AutoForge prints is sent to
stderr, so a stray print() can never corrupt the wire.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import traceback

PROTOCOL_VERSION = 1
_NL = chr(10)

_OUT = None                       # the real stdout, protocol frames only
_write_lock = threading.Lock()


def _send(obj):
    line = json.dumps(obj, ensure_ascii=False)
    with _write_lock:
        _OUT.write(line + _NL)
        _OUT.flush()


def _result(req_id, result):
    _send({"jsonrpc": "2.0", "id": req_id, "result": result})


def _error(req_id, code, message):
    _send({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": str(message)}})


def _update(session_id, update):
    _send({"jsonrpc": "2.0", "method": "session/update",
           "params": {"sessionId": session_id, "update": update}})


# -- agent (built once, lazily) ------------------------------------------------
_agent = None
_agent_lock = threading.Lock()
_run_lock = threading.Lock()      # ForgeAgent is not re-entrant: one run at a time


def _build_cfg():
    # The file wins over environment variables here, the reverse of the CLI's
    # order: an external config writer (for example Magpie's Agents page) writes
    # this file and cannot clear a stale AUTOFORGE_BASE_URL from the shell that
    # launched the ACP server.
    from autoforge import configfile
    data = configfile.load()
    base = data.get("base_url") or os.environ.get("AUTOFORGE_BASE_URL") or "https://aiping.cn/api/v1"
    local = ("127.0.0.1" in str(base)) or ("localhost" in str(base))
    model = data.get("model") or os.environ.get("AUTOFORGE_MODEL") or "DeepSeek-V4.1-Flash"
    key = data.get("api_key") or os.environ.get("AUTOFORGE_API_KEY") or ("ollama" if local else "")
    try:
        max_tokens = int(data.get("max_tokens") or os.environ.get("AUTOFORGE_MAX_TOKENS") or 32768)
    except (TypeError, ValueError):
        max_tokens = 32768
    cfg = {
        "base": str(base),
        "model": str(model),
        "key": str(key),
        "proxy": bool(data.get("proxy", False)),
        "fast": bool(data.get("fast", False)),
        "max_tokens": max_tokens,
        "policy": str(data.get("policy") or os.environ.get("AUTOFORGE_POLICY") or "full"),
    }
    cfg["endpoints"] = [{"base_url": cfg["base"], "model": cfg["model"], "api_key": cfg["key"]}]
    return cfg


def _get_agent():
    global _agent
    with _agent_lock:
        if _agent is None:
            from autoforge.cli import _build_mode
            mode = os.environ.get("AUTOFORGE_ACP_MODE", "standard")
            _agent = _build_mode(_build_cfg(), mode)
        return _agent


# -- sessions -----------------------------------------------------------------
_sessions = {}                    # sid -> {"cwd": str, "turns": [(role, text)]}
_sessions_lock = threading.Lock()


def _new_session_id():
    return "af-" + os.urandom(8).hex()


def _text_of_prompt(prompt):
    parts = []
    for block in prompt or []:
        if isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text")
            if text:
                parts.append(text)
    return _NL.join(parts)


def _run_prompt(req_id, session_id, text):
    from autoforge.core.message import Message
    sess = _sessions.get(session_id)
    if sess is None:
        _error(req_id, -32602, "unknown session %r" % (session_id,))
        return
    history = [Message(role=role, content=content) for role, content in sess["turns"]]
    spoken = {"n": 0}

    def progress(kind, payload):
        try:
            if kind == "say" and payload.get("text"):
                spoken["n"] += 1
                _update(session_id, {"sessionUpdate": "agent_message_chunk",
                                     "content": {"type": "text", "text": payload["text"]}})
        except Exception:                       # a reporter must never kill the run
            pass

    try:
        with _run_lock:
            result = _get_agent().run(text, history, progress=progress)
        content = (getattr(result, "content", "") or "").strip()
        if spoken["n"] == 0 and content:
            _update(session_id, {"sessionUpdate": "agent_message_chunk",
                                 "content": {"type": "text", "text": content}})
        sess["turns"].append(("user", text))
        sess["turns"].append(("assistant", content))
        _result(req_id, {"stopReason": "end_turn"})
    except Exception as exc:                     # report, do not crash the server
        sys.stderr.write(traceback.format_exc() + _NL)
        _error(req_id, -32000, "autoforge run failed: %s: %s" % (type(exc).__name__, exc))


def _handle_request(method, params, req_id):
    if method == "initialize":
        _result(req_id, {
            "protocolVersion": PROTOCOL_VERSION,
            "agentCapabilities": {
                "promptCapabilities": {"image": False, "embeddedContext": False},
                "sessionCapabilities": {},
            },
        })
    elif method in ("session/new", "session/load"):
        cwd = params.get("cwd") or os.getcwd()
        sid = params.get("sessionId") or _new_session_id()
        with _sessions_lock:
            _sessions[sid] = {"cwd": cwd, "turns": []}
        try:
            if isinstance(cwd, str) and os.path.isdir(cwd):
                os.chdir(cwd)
        except Exception:
            pass
        _result(req_id, {"sessionId": sid})
    elif method == "session/prompt":
        sid = params.get("sessionId")
        text = _text_of_prompt(params.get("prompt"))
        threading.Thread(target=_run_prompt, args=(req_id, sid, text), daemon=True).start()
    elif method in ("session/set_model", "session/set_config_option", "session/set_mode",
                    "session/close", "session/cancel"):
        _result(req_id, {})                      # benign: nothing advertised that needs them
    else:
        _error(req_id, -32601, "method not found: %s" % method)


def main():
    global _OUT
    _OUT = sys.stdout
    sys.stdout = sys.stderr                      # keep the wire clean
    for raw in sys.stdin.buffer:
        line = raw.decode("utf-8", "replace").strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        if not isinstance(msg, dict):
            continue
        method = msg.get("method")
        req_id = msg.get("id")
        if isinstance(method, str) and req_id is not None:
            try:
                _handle_request(method, msg.get("params") or {}, req_id)
            except Exception as exc:
                _error(req_id, -32603, str(exc))
        # notifications (session/cancel) and stray replies: ignored in v1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
