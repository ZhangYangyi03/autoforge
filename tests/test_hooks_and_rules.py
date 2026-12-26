"""Program hooks and permission rules: the two external vetoes, exercised.

Both exist for the same reason: a policy that can only be applied by a human at
a terminal is not a policy on an unattended run. What these tests hold down is
the part that makes them safe rather than the part that makes them work --
a hook that crashes must not read as a tool that failed, a timeout must not read
as consent, and a deny rule must outrank an allow rule regardless of file order.
"""
from __future__ import annotations

import sys

import pytest

from autoforge.autonomy.confirm import rule_confirmer
from autoforge.autonomy.hooks import BLOCK_EXIT, HookRunner, parse
from autoforge.tools.registry import ToolRegistry
from autoforge.tools.spec import ToolSpec, ToolState


def _script(tmp_path, name, body):
    p = tmp_path / name
    p.write_text(body, encoding="utf-8")
    return [sys.executable, str(p)]


def _reg(hooks=None):
    reg = ToolRegistry(policy=None, auto_quarantine=False)
    if hooks is not None:
        reg.set_hooks(HookRunner(hooks))
    for name in ("danger", "safe", "echo"):
        reg._tools[name] = ToolSpec(
            name=name, description="t", parameters={},
            fn=lambda _n=name, **k: f"{_n} ran",
            effect_signature="read_only", state=ToolState.ACTIVE,
        )
    return reg


def test_parse_keeps_only_known_events():
    hooks = parse([
        {"event": "before_tool", "command": ["x"]},
        {"event": "sideways", "command": ["x"]},
        {"event": "after_tool"},                       # no command
        {"event": "after_tool", "command": "echo hi"},
    ])
    assert [h.event for h in hooks] == ["before_tool", "after_tool"]


def test_block_exit_refuses_and_says_why(tmp_path):
    cmd = _script(tmp_path, "block.py",
                  "import sys, json\n"
                  "p = json.load(sys.stdin)\n"
                  "print('no: ' + p['tool'])\n"
                  "sys.exit(%d)\n" % BLOCK_EXIT)
    reg = _reg(parse([{"event": "before_tool", "match": "danger", "command": cmd}]))
    out = reg.call("danger", {})
    assert not out.ok
    assert "Blocked by hook" in (out.error or "")
    assert "no: danger" in (out.error or "")
    # A refusal is not a failure: the tool's own record is left alone.
    assert reg.get("danger").stats.calls == 0


def test_a_hook_is_a_json_program_not_a_shell_line(tmp_path):
    # The argument carries a quote and a semicolon. Under a shell-interpolating
    # design this would become a second command; here it is one JSON field.
    seen = tmp_path / "seen.txt"
    cmd = _script(tmp_path, "spy.py",
                  "import sys, json\n"
                  "p = json.load(sys.stdin)\n"
                  "open(%r, 'w', encoding='utf-8').write(p['arguments']['q'])\n"
                  "sys.exit(0)\n" % str(seen))
    reg = _reg(parse([{"event": "before_tool", "command": cmd}]))
    payload = '"; rm -rf / #'
    assert reg.call("safe", {"q": payload}).ok
    assert seen.read_text(encoding="utf-8") == payload


def test_a_broken_hook_does_not_fail_the_call(tmp_path):
    cmd = _script(tmp_path, "broken.py", "import sys\nsys.exit(7)\n")
    reg = _reg(parse([{"event": "before_tool", "command": cmd}]))
    out = reg.call("safe", {})
    assert out.ok, "a hook that crashes must not delete a working tool"
    assert "hook failed" in out.output


def test_a_timeout_is_not_consent(tmp_path):
    cmd = _script(tmp_path, "slow.py", "import time\ntime.sleep(5)\n")
    reg = _reg(parse([{"event": "before_tool", "command": cmd, "timeout": 0.5}]))
    out = reg.call("safe", {})
    assert not out.ok
    assert "did not answer" in (out.error or "")


def test_after_hook_appends_a_note_without_blocking(tmp_path):
    cmd = _script(tmp_path, "note.py",
                  "import sys, json\njson.load(sys.stdin)\nprint('checked')\n")
    reg = _reg(parse([{"event": "after_tool", "match": "echo", "command": cmd}]))
    out = reg.call("echo", {})
    assert out.ok
    assert "[hook] checked" in out.output


def test_no_hooks_means_no_cost():
    reg = _reg()
    assert reg.hooks_summary()["hooks"] == []
    assert reg.call("safe", {}).output == "safe ran"


def test_deny_outranks_allow_whatever_the_order():
    c = rule_confirmer({"allow": [{"tool": "run_.*"}],
                        "deny": [{"tool": "run_shell_command", "args": "rm -rf"}]})
    assert c.decide("run_shell_command", {"command": "rm -rf /"}) is False
    assert c.decide("run_shell_command", {"command": "ls"}) is True
    assert c.decide("forge_tool", {}) is None


def test_a_rule_nobody_matched_falls_through():
    calls = []

    def inner(tool, args, freedoms):
        calls.append(tool)
        return None

    c = rule_confirmer({"allow": [{"tool": "read_.*"}]}, inner=inner)
    assert c("forge_tool", {}, ["may_forge_tools"]) is None
    assert calls == ["forge_tool"], "an unasked rule must not become a yes"


def test_a_bad_pattern_is_reported_not_obeyed():
    c = rule_confirmer({"deny": [{"tool": "[unclosed"}]})
    assert c.problems and "unclosed" in c.problems[0]
    assert c.decide("anything", {}) is None
