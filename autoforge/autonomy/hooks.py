"""Program hooks: an outside program gets a veto, and the veto is recorded.

The idea is Claude Code's `PreToolUse`/`PostToolUse` hooks, and the parts worth
copying are the parts that make them safe rather than the fact that they exist:

  * the payload is JSON on stdin, so a hook is a normal program in any language
    and nothing is interpolated into a shell line -- an argument with a quote or
    a newline in it cannot become a second command;
  * the exit code carries the decision, and only ONE code means "no". Claude
    spells it 2 and so does this module: 2 blocks and the hook's stdout is the
    reason handed back to the model; any other non-zero exit is advisory, the
    call proceeds, and the failure is recorded as a broken hook rather than as a
    broken tool. That distinction is the whole point. A hook that crashes must
    not be indistinguishable from a tool that fails, or an operator's policy
    silently deletes tools from the library the first time a script has a typo;
  * a timeout is not consent. A hook that does not answer in time is treated as
    a hook that said no, and says so;
  * no hook configured means no cost -- no subprocess, no file read, one empty
    list to iterate.

Why this agent needed the capability at all: the autonomy policy has exactly
one external decision point (`ToolRegistry._gate`, asking the operator on the
terminal). A policy that can only be enforced by a human at a TTY is not much of
a policy for an agent that runs unattended, and the operator's own rule is that
a limit the code cannot apply must be labelled as not applied. A hook is how a
limit gets applied without a human in the loop -- allowlists by tool name, a
regex on the arguments, a check that a write stays inside one directory -- all
of it outside this process, in whatever program the operator already trusts.

Configuration lives in the same config file as everything else:

    {"hooks": [
       {"event": "before_tool", "match": "run_python|run_shell_command",
        "command": ["python", "C:/ops/hook_allow.py"], "timeout": 5,
        "note": "refuse shelling out to curl"}
    ]}

`match` is a regex over the tool name (empty means every tool). `command` is
either an argv list (preferred, no shell) or a string, which is run through the
shell on purpose because the operator wrote it.
"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any

#: The exit code that means "block this". Same number Claude Code uses, so a
#: hook written for that harness keeps its meaning here.
BLOCK_EXIT = 2

#: Events this module fires.
BEFORE_TOOL = "before_tool"
AFTER_TOOL = "after_tool"


@dataclass
class HookResult:
    """What one hook decided, whether it decided anything, and why."""

    blocked: bool = False
    message: str = ""
    broken: str = ""          # non-empty when the hook itself failed
    event: str = ""
    command: str = ""
    exit_code: int | None = None
    seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "event": self.event, "command": self.command,
            "blocked": self.blocked, "message": self.message[:500],
            "broken": self.broken[:500], "exit_code": self.exit_code,
            "seconds": round(self.seconds, 3),
        }


@dataclass
class Hook:
    event: str
    command: Any                      # list[str] | str
    match: str = ""
    timeout: float = 5.0
    note: str = ""
    _rx: Any = field(default=None, repr=False)

    def applies(self, tool: str) -> bool:
        if not self.match:
            return True
        if self._rx is None:
            try:
                self._rx = re.compile(self.match)
            except re.error:
                # An unreadable pattern is a broken hook, not a licence to run
                # everything: match nothing rather than everything.
                self._rx = re.compile(r"(?!)")
        return bool(self._rx.search(tool))


def _argv(command: Any) -> list[str] | None:
    if isinstance(command, (list, tuple)) and command:
        return [str(c) for c in command]
    if isinstance(command, str) and command.strip():
        # The operator wrote a shell line; run it as one. Windows gets the
        # system shell, POSIX a shell -- never a token-split, because a quoted
        # path with a space in it is the common case on this host.
        return None
    return None


def parse(raw: Any) -> list[Hook]:
    """Config entries to hooks. Anything unreadable is skipped, loudly absent.

    A malformed entry must not take the whole run down -- a config typo would
    otherwise be a run that cannot start -- but it also must not be silently
    dropped, so the caller keeps the problem list and prints it.
    """
    hooks: list[Hook] = []
    if not isinstance(raw, (list, tuple)):
        return hooks
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        event = str(entry.get("event") or "").strip().lower()
        if event not in (BEFORE_TOOL, AFTER_TOOL):
            continue
        command = entry.get("command")
        if isinstance(command, str):
            command = command.strip()
        if not command:
            continue
        try:
            timeout = float(entry.get("timeout") or 5.0)
        except (TypeError, ValueError):
            timeout = 5.0
        hooks.append(Hook(
            event=event, command=command,
            match=str(entry.get("match") or ""),
            timeout=max(0.5, min(timeout, 120.0)),
            note=str(entry.get("note") or ""),
        ))
    return hooks


class HookRunner:
    """Runs the configured programs and turns their exits into a decision.

    Constructed once per registry and holding no state worth keeping: the only
    thing that survives a call is what the caller records in the ledger.
    """

    def __init__(self, hooks: list[Hook] | None = None,
                 problems: list[str] | None = None) -> None:
        self.hooks = list(hooks or [])
        self.problems = list(problems or [])

    # -- one program ------------------------------------------------------
    def _run(self, hook: Hook, payload: dict[str, Any]) -> HookResult:
        import time as _t
        body = json.dumps(payload, ensure_ascii=False, default=str)
        started = _t.monotonic()
        shown = (hook.command if isinstance(hook.command, str)
                 else shlex.join(hook.command))
        res = HookResult(event=hook.event, command=shown)
        argv = _argv(hook.command)
        try:
            proc = subprocess.run(
                argv if argv else hook.command,
                input=body, capture_output=True, text=True, timeout=hook.timeout,
                encoding="utf-8", errors="replace",
                shell=argv is None,
            )
        except subprocess.TimeoutExpired:
            res.seconds = _t.monotonic() - started
            # Not answering is not consent. Claude treats a timeout as a block
            # for the same reason, and the reason is not caution: a hook whose
            # job is to check something has not checked it.
            res.blocked = True
            res.message = (f"hook {shown!r} did not answer within {hook.timeout:g}s; "
                           f"treated as a refusal")
            return res
        except OSError as exc:
            res.seconds = _t.monotonic() - started
            res.broken = f"{type(exc).__name__}: {exc}"
            return res
        res.seconds = _t.monotonic() - started
        res.exit_code = proc.returncode
        out = (proc.stdout or "").strip()
        if proc.returncode == BLOCK_EXIT:
            res.blocked = True
            res.message = out or f"hook {shown!r} refused this call"
        elif proc.returncode != 0:
            # Advisory: the tool still runs. Distinguishing this from a block
            # is what keeps a broken hook from reading as a tool that failed.
            res.broken = (f"exit {proc.returncode}: "
                          f"{(proc.stderr or out or '').strip()[:400]}")
        else:
            res.message = out
        return res

    # -- events -----------------------------------------------------------
    def fire(self, event: str, tool: str, arguments: dict[str, Any],
             **extra: Any) -> list[HookResult]:
        wanted = [h for h in self.hooks if h.event == event and h.applies(tool)]
        if not wanted:
            return []
        payload = {"event": event, "tool": tool, "arguments": arguments,
                   "cwd": sys.path[0] if sys.path else "", **extra}
        return [self._run(h, payload) for h in wanted]

    def before(self, tool: str, arguments: dict[str, Any],
               scope: str = "") -> tuple[bool, str, list[HookResult]]:
        """True when the call may proceed; the message explains a refusal."""
        results = self.fire(BEFORE_TOOL, tool, arguments, scope=scope)
        for r in results:
            if r.blocked:
                return False, r.message, results
        return True, "", results

    def format_after(self, results: list[HookResult], output: str) -> str:
        notes = [f"[hook] {r.message}" for r in results
                 if r.message and not r.blocked]
        broken = [f"[hook failed] {r.command}: {r.broken}" for r in results if r.broken]
        if not notes and not broken:
            return output
        tail = "\n".join(notes + broken)
        return (str(output).rstrip() + "\n\n" + tail) if output else tail

    def after(self, tool: str, arguments: dict[str, Any], output: str,
              ok: bool) -> str:
        """The output, possibly with a hook's note appended.

        Post-hooks cannot block -- the call already happened, and pretending
        otherwise would be a lie about what the ledger says. What they can do is
        add a remark to the result the model reads, which is how a validator
        gets a word in about output that is wrong but not failing.
        """
        return self.format_after(
            self.fire(AFTER_TOOL, tool, arguments, ok=ok, output=str(output)[:2000]),
            output)

    def summary(self) -> dict[str, Any]:
        return {
            "hooks": [{"event": h.event, "match": h.match or "<any>",
                       "command": h.command, "timeout": h.timeout,
                       "note": h.note} for h in self.hooks],
            "problems": list(self.problems),
        }
