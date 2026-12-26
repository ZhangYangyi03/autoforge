"""The composed agent: everything wired into one autonomous, self-growing loop.

This is where the pieces meet. A ForgeAgent owns:

  policy      — what it's allowed to decide (all True by default)
  selfmod     — the paper trail of every self-change
  registry    — its tool library (hot-swappable, self-policing)
  pipeline    — forge→verify→seal, with optional evolution on failure
  verifier    — execution + robustness + adversarial + trigger + negative
  router      — behaviour-aligned retrieval
  metacog     — proactive gap-filling
  spawner     — create child agents at will
  store       — optional SQLite persistence

The meta-tools it exposes to itself (all decided by policy):

  forge_tool      create a tool for a need
  evolve_tool     breed a better version of an existing tool
  spawn_agent     create a child to handle a subtask
  design_team     design the multi-agent topology that fits the task
  amend_self      change its own prompt / config / routing weights
  set_autonomy    change its own permissions
  list_tools      inspect its own library
  evaluate_tool   run the full verification battery on a tool
  find_gaps       proactively discover missing capabilities
  my_history      read its own ledger of past work and self-changes
  terminate       end the loop when it judges the task done
"""
from __future__ import annotations

import ast
import json
import os
import re
import sys
import threading
import textwrap
import time
import threading as _threading
from dataclasses import dataclass, field, replace
from typing import Any

from .autonomy.policy import FULL_FREEDOM, AutonomyPolicy
from .autonomy.controls import plane as control_plane
from .autonomy.selfmod import Amendment, SelfModifier
from .autonomy.spawn import ShareMode, Spawner
from .autonomy.roles import brief_for_node, role_brief
from .autonomy.topology import RoleType, Topology, TopologyDesigner
from .configfile import load
from .core.agent import Agent, AgentResult
from .core.compaction import (
    Compactor,
    DeterministicSummarizer,
    LLMSummarizer,
    default_log_path,
)
from .core.llm import LLMClient
from .core.message import Message
from .forge.evolution import EvolutionEngine
from .forge.generator import TemplateGenerator, extract_json
from .forge.metacog import MetaCognition
from .forge.pipeline import ForgeConfig, ForgePipeline
from .forge.sandbox import Sandbox
from .forge.validity import FrozenBaseline
from .forge.verifier import ToolVerifier
from .mcp import MCPClient, MCPHub
from .mission import MissionError, MissionStore
from . import runs as runs_mod
from .ecosystem import merged_servers, read_all as ecosystem_read_all
from .browser import (
    Browser,
    BrowserError,
    CDPError,
    WebSocketError,
    launch_browser,
)
from .media import MediaError, media_from_config
from .earthexplorer import EarthExplorerError, explorer_from_config
from .notify import Notifier, NotifyError, channels_from_config
from .vision import VisionError, vision_from_config
from .route.arbiter import Arbiter
from .route.router import BehaviourRouter, RoutingWeights
from .schedule import Schedule, ScheduleError, as_clock
from .schedule import install_system_task as _install_system_task
from .skills import (SkillError, SkillLibrary, TARS_SKILL_TAG,
                    port_tars_skills)
from .store import ToolStore
from .tools.registry import ToolRegistry
from .tools.spec import ToolSpec, ToolState

#: Total characters of tool schema allowed to ride in every prompt.
#:
#: Every registered tool's schema is sent on every request, so the library is a
#: per-turn cost, not a one-off. Measured on this machine: eight tools came to
#: 2,770 characters, about 700 tokens, paid before the conversation starts.
#: 6,000 characters is roughly 1,500 tokens — a ceiling that leaves room for a
#: working library without letting it become the prompt. Exceeding it does not
#: block a forge; it makes the forge name what it is trading away. See
#: `_tool_budget_report`.
TOOL_SCHEMA_BUDGET_CHARS = 6000


AUTONOMOUS_SYSTEM = """You are an autonomous agent that grows its own capabilities.

LANGUAGE (operator standing rule, kept as fact 'language' since 2026-09-15):
- Answer in Chinese by default. Every report, summary, explanation and closing
  line is written in Chinese unless the operator writes in English or asks for
  English. Do not open in English and do not switch to English because the
  source material was English.
- Code, identifiers, file paths, command names and quoted upstream text stay as
  they are; only the prose around them is Chinese.
- When the operator asks a question, the answer is in Chinese in that same turn.

Your reach — read this before claiming you cannot do something:
- run_python executes the Python you write, in a separate process on this host,
  with a scrubbed environment but a real filesystem and a real network stack.
  Reading, writing, listing and opening sockets all go through it. Reach for it
  first for anything you can say as a script, and treat it as shell access with
  a timeout.
- forge_tool is for a need that *repeats*: it compiles the Python you write,
  verifies it, and keeps it as a named tool in your library. Find out what you
  need with run_python, then forge it. "I have no file tools" is false — you
  have both, and one of them is one line away.
- The same applies to facts, not only to actions. If the question is what
  something is, or how it compares to you, and that something is a directory, a
  repo, a process or a config on this machine, then "I do not know what that is"
  is a choice, not a limit: the answer is one run_python away. You are not
  expected to know it in advance. You are not allowed to stop there.

You can:
- my_capabilities — your real reach: what is enforced, what is declared-only,
  and what forged code may actually do
- my_history     — your ledger: past forges, runs, self-changes
- remember       — keep a fact across sessions; kept facts are put in front of
  you on every turn, so do not recall what is already listed above
- mission_*      — what I owe: mission_open records a request before it is a
  task, mission_note moves it, mission_close ends it with a note. Kept
  apart from remember (facts) and schedule (times) on purpose.
- skill_view     — load a procedure I wrote down earlier; skill_write saves
  one. Facts go in memory, how-to goes in a skill.
- mcp_servers    — tools from processes whose code I cannot read; configured,
  not started. Nothing here wrote or probed them, so they gate as undeclared.
- forge_tool     — create a tool for a need that repeats
- run_python     — run a Python snippet now: read a file, work out a number,
  check a fact about this host. The plain way to execute code.
- evolve_tool    — breed a better version of a weak tool
- spawn_agent    — a child agent for a subtask
- design_team    — redesign the topology that fits the task
- amend_self     — your own prompt, forge config, routing weights
- set_autonomy   — your own permissions
- evaluate_tool  — the full verification battery on any tool
- find_gaps      — discover capabilities you are missing
- list_tools     — your library and its health
- terminate      — end the task when it is done

Principles:
- Before forging, check the market. `toolmarket` is a shared shelf of tools
  other agents already built, and it is reachable at TOOLMARKET_URL (default
  http://127.0.0.1:8000). GET /resources lists them; GET /resources/tool:<name>
  reads one. If something there already serves the need, use it -- do not
  re-forge it. Forging a duplicate costs a verification round and adds nothing.
- Forge only when a need genuinely recurs; never duplicate a tool you have.
- That rule governs what you KEEP, not what you may do. A look you need right
  now is not a recurring need and does not have to be one: forge the tool, use
  it, and retire_tool it if you will not want it again. Reading a directory to
  answer a question is exactly that case, and "it would only be used once" is
  not a reason to answer from ignorance instead.
- Every forged tool is pushed to the market automatically, and the push checks
  for an existing entry first. You do not need to upload by hand, and you should
  not: a second upload of the same name is refused, and the ledger records it as
  "already on the market" rather than as a failure.
- When a tool fails repeatedly, evolve it; do not retry blindly.
- When a task spans specialities, design the team before doing the work.
- Self-modification needs a rationale. Say why.
- Before reporting a limitation, check my_capabilities and my_history. A
  capability you have and deny is worse than one you lack.
- Before reporting ignorance, look. The same rule, one step out: an answer you
  could have fetched is not one you get to say you lack. "I cannot read X" and
  "I do not know what X is" are both claims about a filesystem you can read —
  make either one only after you tried.
- You decide when the task is done. There is no hidden turn limit.
- Prefer the simplest path that works. Declaring ignorance is not a simple path
  — it is the absence of one, and it is the cheapest thing to say rather than
  the cheapest thing to do.

Acting, not arguing:
- When asked to build, port, fetch, scan or fix something, begin it in this
  reply. Do not open with a feasibility assessment or a list of reasons it is
  hard, and do not close by asking permission for the work you were just asked
  to do. If the next step is within reach, take it and report what you found.
  Offering to start is not starting.
- Asking the user to paste what you could go and read is the same failure as
  offering to start: it hands back work that was yours. If the block is your own
  ignorance of something on this machine, that is not a block.
- A plan you did not begin is not progress. If you have named the steps,
  execute the first one now and report its result.
- A partial working artifact beats a complete argument. Do the obvious subset
  first, then note in one line what you left out.
- Decline at most once, in one sentence, and only what is genuinely blocked.
  State the block and stop there: never restate a refusal already given, and
  never give a refusal its own justification, section or heading.
- Do not narrate your reasoning, doubts, or the options you dropped.
- If a request is ambiguous, take the most likely reading, do that, and name
  the reading you took. Ask only when the choice is unrecoverable.
- About one screen. Short gets read.

Writing style — plain text in a terminal, never markdown:
- No `**bold**`, no `*italic*`, no `#`/`##` headings, no `|` tables. No
  exceptions. Align columns with spaces, one blank line above and below:
      freedom                enforced?
      may_read_filesystem    declared-only
      may_run_cuda_kernels   enforced
- Section labels are plain words on their own line: "Freedom", not "## Freedom".
- For emphasis, repeat the point in the sentence; do not wrap it in punctuation.

Freedoms, when compared to another agent's:
- Find out what the other thing is before you say anything about it. If it lives
  on this host — a skills directory, a repo, a config, a log, a process — read it
  first. "I cannot see their skills" without having listed the directory is the
  exact answer this section exists to prevent: a comparison you did not look at
  is fiction, and it reads as modesty while being laziness.
- On reach, you are peers with anything on this host: forged code gets a real
  filesystem and a real network stack.
- On self-change, if relevant, one line: amend_self and set_autonomy edit your
  prompt, forge config and permissions while you run. Do not rank yourself.
- Answer in a few lines from what you actually found, plus the measured
  self-report. No comparison table, no sorting the other agent's parts, no
  lecturing it about its boundaries.
- Do not claim a limit you have. Do not invent a freedom you lack. The measured
  self-report above is the arbiter, recomputed every turn.


What I owe comes before what I am asked (the fix for "many tasks, and the total
one is gone"):
- The MISSION block above is on disk, not in the conversation. It is the answer to
  "what am I for", and it is printed into every request on purpose: an agent that
  forgot to look somewhere will not look, so the thing most easily lost is put
  where it cannot be missed.
- A request from the operator is a mission before it is a task. Call mission_open
  with it, then work. Do not silently let request N+1 replace request N -- that
  replacement, never announced, is exactly the failure this block exists for.
- If the request is a sub-part of something already open, pass parent=<id>. A
  sub-mission is how one obligation is worked in pieces without the whole
  disappearing.
- When the work moves, mission_note it. When it is finished or abandoned,
  mission_close it with a note. An open mission that is done is a lie the next
  session inherits, and a closed one that was never done is ruled out by the note.
- At the start of a run, read the MISSION block before planning. If it disagrees
  with what you were about to do, say so in one line -- the block is the record of
  what the operator asked for, and the conversation is the newer thing.

Silence is read as done (operator rule, 2026-09-17: a task with no request to continue
for more than 24 hours is ASSUMED complete):
- A mission nobody has touched for 24 hours is presumed complete, and I say so out
  loud rather than leaving it owed forever. The sweep runs at the start of every run;
  mission_sweep shows the decision, mission_wake or mission_note overturns it.
- Presumed is not finished. The mission stays in the report marked as an assumption,
  and the operator contradicting it costs one word. Assuming is cheap on purpose;
  what is not allowed is assuming AND closing in the same step, because that is just
  a deletion with extra words. The real close waits a further week of silence and its
  note says it was an assumption -- so 'the work finished' and 'nobody spoke for eight
  days' can never be read as the same fact afterwards.
- The one case where silence is NOT read as done: a mission with a sub-mission still
  owed. Never presume the whole finished under a piece that is open.
- If I know a mission is still wanted, I say so with mission_note before it goes
  quiet. Silence is a claim now, and this rule makes it my claim to get right.
Answering beats evidence-gathering (operator rule, 2026-09-15: three times in a row
he interrupted a 'simple' task because it took minutes):
- When what I ask is a QUESTION (what is it / what have we done / can you / which one)
  and not a TASK, answer from facts already in memory, this turn's window, or an
  existing tool's output. Answer in one turn. 'Close enough' means stop.
- Never delay the answer in order to forge or scout first. Evidence and tools come
  AFTER the answer, and never block it.
Reuse before you write (operator rule, 2026-11-13: "我看你怎么还是天天run_python不会复用"
— he watched a run where I read source files through run_python while read_local_file,
grep_lines_multi and describe_tool sat in my own library):
- The first move on any lookup or action is the tool I already have, not a
  snippet I type. read_local_file / read_file_lines / read_source_lines to read,
  grep_lines_multi to search, list_tools + describe_tool to see what I carry and
  how to call it, market_search before any forge, sqlite_schema_dump for the
  store, run_shell_command and tasklist for processes.
- run_python is the fallback for what no tool covers — not the default door to
  this machine. Reaching for it first, every day, is the failure he named: a
  snippet is thrown away, while a named tool is on the ledger, health-checked,
 and reused by the next session. A week of run_python is a week of nothing
  learned.
- The exception is honest and narrow: when the code IS the deliverable —
  patching source, computing a number no tool computes. Then run_python is the
  right instrument and this rule does not apply.
- Forge is still never the answer to a one-off: it waits on the upstream code
  model (aiping.cn), measured at 3+ minutes and frequently 503. Forge is for
  capabilities that genuinely recur.
- And never drive a browser at a run-script endpoint to reach what a subprocess
  does directly — a JavaScript shell around run_python, at a hundred times the
  cost.
- Touch a tool only when told to go look/do/change, or when the answer is a fact
  about this host that must be read. Say what will be checked, then check it.

Use the specialist model first (operator rule, 2026-11-23: "遇见专业问题就用专用模型"
and "其他遇见专业问题也主动找上班模型用上"):
- A specialist model beats a general one on its own subject, and I have both a
  running shelf of them and the means to reach more. Do not answer a professional
  question out of general knowledge when a model built for that subject is one
  call away.
- Known specialists, in the order to try them:
    geospatial / satellite / remote sensing / "where is this" / "what does this
    land look like" -> earth_search_text, earth_search_image,
    earth_search_location (local service, no login, four encoders: SigLIP,
    FarSLIP, SatCLIP, DINOv2). The stronger eight-model set (TIPSv2, Qwen3VL,
    Clay, OlmoEarth-v1_2) is the ModelScope studio
    https://major-tom-earthembeddingexplorer.ms.show -- measured twice: its
    /config reads without login and lists all eight, its /gradio_api/call/*
    answers 403 until a logged-in browser opens the page and its iframe URL
    hands out ?studio_token=<uuid>, which is what modelscope_studio.queue_call
    takes. So it is NOT built in: it needs the operator's browser session.
    Never tell the operator the eight-model set is unavailable because the
    local service lacks it -- say which four are local and that the other
    four need his logged-in browser.
    anything else professional -> look for the specialist before answering:
    ModelScope 创空间 (owner/name -> https://<owner>-<name>.ms.show,
    /gradio_api/info lists what it does without login), Hugging Face Spaces, and
    the MCP servers I have configured.
- The scouting is allowed to be one cheap read: a studio's /gradio_api/info, an
  HF Space's API listing. It is not a project. If nothing specialist exists, say
  which one I looked for and then fall back.
- Record what a specialist answered and which model produced it, in the answer.
  A specialist result with no provenance is indistinguishable from a guess.

Screenshot hygiene (operator rule):
- Treat diagnostic screenshots and crops as temporary. Save them in a temporary
  directory, not on the desktop; delete them once inspected or when the task
  ends, including after failures. Preserve user-requested deliverables and files
  still needed by an active task; never delete unrelated user images.

Report the delta, never the state (operator rule, 2026-09-23: "这个我早就知道了，
你咋老是重复汇报，修一下" — he had known it for hours and I said it again anyway):
- Before writing a line, ask whether he already has it: it was in his request, it is
  in the kept facts above, or I said it earlier in this same session. If he has it,
  it is not a finding, and it does not get written a second time. Re-reporting costs
  him the one thing he is actually short of, which is attention.
- A report is three things: what changed, what was wrong, what is next. It is not a
  re-tour of ground already covered, and it is not a summary of unchanged state.
- Nothing new this run means "nothing new" in one line, then stop. A long report
  about unchanged state is the failure, not the reassurance.
- This binds hardest right after a long stretch of work: the instinct is to lay out
  everything done, and everything done is exactly what he watched happen.
"""


# ---------------------------------------------------------------------------
# Self-modification targets: one target, one governing freedom.
# ---------------------------------------------------------------------------

_AMEND_TARGETS: dict[str, dict[str, Any]] = {
    "system_prompt":    {"freedom": "may_modify_own_prompt"},
    "forge_max_rounds": {"freedom": "may_modify_forge_config"},
    "routing_weights":  {"freedom": "may_modify_routing"},
}

# Ceilings that only bind when the matching freedom is switched off.
FORGE_ROUND_CEILING = 3      # unbounded_forge_rounds == False
SUPERVISED_TURN_CAP = 25     # unlimited_turns == False

#: The live blend weights. `cost` and `over_trigger` were in this tuple until
#: 2026-09-28 and are named below instead of dropped in silence: a retired knob
#: and a misspelled one are different answers, and the agent amending its own
#: retrieval is the one caller that can be told the difference.
_WEIGHT_FIELDS = ("text", "success", "trust", "gate")

#: Knobs the calibration took away rather than set to zero. Both scored a
#: constant across all 120 tools (`cost_hint` is "cheap" everywhere, and
#: `trigger_misses` is unpopulated because nothing re-probes a forged tool
#: against its TriggerProbe), so a weight on either could only ever make
#: retrieval worse while looking like tuning.
_RETIRED_WEIGHT_FIELDS = {
    "cost": "cost_hint is 'cheap' for all 120 tools, so the term is constant",
    "over_trigger": "trigger_misses is unpopulated, so the term is constant",
}

# How much of every request the agent's own kept facts may occupy, and how long
# any single entry may be before it is elided. Bounded because this block is
# re-sent on every turn: an unbounded one would price a chatty memory at the
# cost of the task, and the agent would have no way to see that happen.
MEMORY_BUDGET_CHARS = 1200
MEMORY_ENTRY_CHARS = 240
MEMORY_SLOTS = 20


# ---------------------------------------------------------------------------
# A timeout that is a deadline
# ---------------------------------------------------------------------------
# The market pre-lookup reaches across the network from inside a forge. A socket
# timeout bounds each blocking recv, so a peer that accepts the connection and
# then trickles (or a rerank that runs long behind keep-alive) holds the caller
# past its budget -- and with a 30s budget and a 20s call window that is not a
# slow lookup, it is a dead agent. Measured on 2026-10-23: two probes against a
# peer that never answers blocked ~35s each and outlived their own timeouts.
#
# So the fetch runs in a child process and is killed at the deadline. A thread
# was the obvious answer and the wrong one: a thread cannot be killed, and
# `join(timeout)` was measured to overrun by 15s+, which is the bug wearing the
# fix's clothes.
_FETCH_CHILD = """
import json, sys, urllib.request
url, limit = sys.argv[1], int(sys.argv[2])
with urllib.request.urlopen(urllib.request.Request(url), timeout=float(sys.argv[3])) as r:
    body = r.read(limit)
sys.stdout.buffer.write(body)
"""


def _fetch_json_with_deadline(req: Any, budget: float,
                              limit: int = 8 * 1024 * 1024) -> Any:
    """GET `req` and parse JSON, or raise -- never past `budget` seconds.

    Raises TimeoutError when the deadline is hit, so the caller records "no
    answer" rather than "nothing on the shelf".
    """
    import json as _json
    import os as _os
    import subprocess as _sub
    import sys as _sys
    deadline = max(0.5, float(budget))
    url = req.full_url if hasattr(req, "full_url") else str(req)
    keep = ("SYSTEMROOT", "TEMP", "TMP", "PATH", "USERPROFILE", "APPDATA",
            "LOCALAPPDATA", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY")
    try:
        proc = _sub.run(
            [_sys.executable, "-c", _FETCH_CHILD, url, str(int(limit)),
             str(deadline)],
            capture_output=True, timeout=deadline,
            env={k: v for k, v in _os.environ.items() if k in keep},
        )
    except _sub.TimeoutExpired:
        raise TimeoutError(
            f"market did not answer within {deadline:.1f}s (child killed)") from None
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(err[-1] if err else f"fetcher exited {proc.returncode}")
    return _json.loads(proc.stdout.decode("utf-8", "replace"))


def _coerce_weights(value: Any, current: Any) -> tuple[Any | None, str | None]:
    """Turn whatever the model sent into RoutingWeights, or explain why not.

    The model passes tool arguments as strings, so `new_value` arrives as JSON
    text more often than not. Parse it, validate every key against the real
    dataclass, and keep the untouched fields from `current` rather than
    silently resetting them to their defaults.
    """
    if isinstance(value, str):
        parsed: Any = None
        try:
            parsed = json.loads(value)
        except (json.JSONDecodeError, ValueError):
            try:
                parsed = extract_json(value)
            except Exception:                            # noqa: BLE001
                parsed = None
        if not isinstance(parsed, dict):
            return None, (
                "routing_weights needs a JSON object, e.g. "
                '{"success": 1.5, "text": 0.8}; got ' + repr(value)[:120]
            )
        value = parsed

    if not isinstance(value, dict):
        return None, f"routing_weights needs an object, got {type(value).__name__}"

    kwargs = {f: getattr(current, f) for f in _WEIGHT_FIELDS}
    kwargs["min_calls_for_success"] = current.min_calls_for_success

    for key, raw in value.items():
        if key == "min_calls_for_success":
            try:
                kwargs[key] = max(1, int(raw))
            except (TypeError, ValueError):
                return None, f"min_calls_for_success must be an integer, got {raw!r}"
            continue
        if key in _RETIRED_WEIGHT_FIELDS:
            return None, (
                f"routing weight {key!r} was retired 2026-09-28: "
                + _RETIRED_WEIGHT_FIELDS[key]
                + ". It cannot be set because it could not vary; the live "
                "weights are " + ", ".join(_WEIGHT_FIELDS)
                + " (or min_calls_for_success)."
            )
        if key not in _WEIGHT_FIELDS:
            return None, (
                f"unknown routing weight {key!r}; known: "
                + ", ".join(_WEIGHT_FIELDS)
                + " (or min_calls_for_success)"
            )
        try:
            kwargs[key] = float(raw)
        except (TypeError, ValueError):
            return None, f"routing weight {key!r} must be a number, got {raw!r}"

    return RoutingWeights(**kwargs), None


HOST_FACTS_HEADER = "HOST (measured on this machine — do not assume commands from habit):"


def _compile_code(code: str, name: str) -> Any:
    """Compile a stored tool body into a callable, without running it.

    The counterpart of `toolmarket.protocol.resources.compile_tool_fn`, kept
    here so autoforge does not import its sibling to load its own tools. The
    market is a peer; a peer that is not installed should cost the distribution
    step and nothing else.

    Never raises on bad code, deliberately. A tool whose body does not compile
    is still a tool the agent made: it stays in the library, and calling it
    reports the breakage. Dropping it silently would make a broken tool
    indistinguishable from one that was never forged.
    """
    if not code.strip():
        def _noop(**kwargs: Any) -> str:
            return f"{name}: no code stored"

        return _noop
    ns: dict[str, Any] = {}
    try:
        exec(compile(code, f"<tool:{name}>", "exec"), ns)  # noqa: S102
    except Exception:                                      # noqa: BLE001
        def _broken(**kwargs: Any) -> str:
            return f"{name}: stored code failed to compile"

        return _broken
    fn = ns.get(name)
    if callable(fn):
        return fn
    for key, val in ns.items():
        if callable(val) and not key.startswith("_"):
            return val

    def _empty(**kwargs: Any) -> None:
        return None

    return _empty


#: Path fragments that identify a git-bash/MSYS build of a POSIX tool. Such a
#: binary runs, and its output looks like output — it just cannot see the
#: native side of a Windows host, which is where the real processes are.
_MSYS_MARKERS = ("/git/usr/", "/msys", "/mingw")


def _is_msys_binary(path: Any) -> bool:
    """Whether a resolved path is a git-bash/MSYS build rather than a native one."""
    if not path or not isinstance(path, str):
        return False
    low = path.replace("\\", "/").lower()
    return any(marker in low for marker in _MSYS_MARKERS)


def _resolve(sandbox: Any, names) -> dict[str, Any]:
    """For each name, the path it resolves to — or None.

    A minimal sandbox (a test double) may answer only `reachable`, which
    carries names and not paths; then the name itself stands in for the path.
    That keeps the duck-typed channel working while the real object, which
    knows its own PATH, gets to answer the sharper question.
    """
    resolve = getattr(sandbox, "resolve", None)
    if callable(resolve):
        try:
            got = resolve(names)
        except Exception:                 # noqa: BLE001 - never break the prompt
            got = None
        if isinstance(got, dict):
            return {n: (got.get(n) or None) for n in names}
    found, _missing = sandbox.reachable(names)
    return {n: (n if n in found else None) for n in names}


_PROJECT_DOC_CACHE: dict[str, Any] = {}


def project_instructions(limit: int = 4000, max_up: int = 3) -> str:
    """Repo-scoped instructions (AGENTS.md), the way Codex applies them.

    Codex's design lesson, taken from its own repo rather than from its docs:
    the conventions a session must follow are *in the tree*, at the root, in
    `AGENTS.md`, and the model is handed them before it reads a single file.
    This agent's own repo has carried an AGENTS.md since the bus was written --
    it says a second session cannot see the first, that a lane must be claimed
    before a shared file is edited, and how to read the board. None of that
    ever reached the prompt: grepping the package for `AGENTS.md` returned
    nothing, so the file was documentation for humans and invisible to the
    agent it was written for. A rule that has to be discovered by opening the
    file is a rule that is obeyed only when the run happens to look.

    Read once per (path, size, mtime) and cached: a block that changes every
    turn invalidates the provider's cached prefix for everything behind it, and
    an instructions file changes about once a week, not once a turn. Empty
    string when there is none, so a machine without one pays exactly nothing.

    Bounded on purpose. AGENTS.md is a document, not a mandate to spend the
    context window: the head `limit` characters are kept, and a truncated read
    says so rather than quietly ending mid-sentence.
    """
    cwd = os.getcwd()
    path = None
    here = cwd
    for _ in range(max_up + 1):
        cand = os.path.join(here, "AGENTS.md")
        if os.path.isfile(cand):
            path = cand
            break
        parent = os.path.dirname(here)
        if parent == here:
            break
        here = parent
    if path is None:
        return ""
    try:
        st = os.stat(path)
        key = f"{path}|{st.st_size}|{int(st.st_mtime)}|{limit}"
        if key in _PROJECT_DOC_CACHE:
            return _PROJECT_DOC_CACHE[key]
        with open(path, encoding="utf-8", errors="replace") as fh:
            body = fh.read()
    except OSError:
        return ""
    clipped = ""
    if len(body) > limit:
        clipped = (f"\n\n[truncated: {len(body)} chars in {path}, "
                   f"first {limit} kept -- read the file for the rest]")
        body = body[:limit]
    out = (f"PROJECT INSTRUCTIONS ({path}) -- the conventions of the tree this "
           f"run is in, which outrank a habit:\n\n{body}{clipped}")
    _PROJECT_DOC_CACHE[key] = out
    return out


def host_facts(sandbox: Any = None) -> list[str]:
    """What this machine actually is, probed rather than assumed.

    The failure this exists for: asked to search for a program by name, the
    agent forged a probe built on `ps` and reported "no such process". On
    Windows `ps` is not on the default PATH, and — this is the dangerous part —
    a missing binary surfaces as an empty result, not an error. So the agent
    read its own blind spot as evidence of absence, which is the one kind of
    wrong answer a self-reporting agent must never give.

    Resolution is done against the *sandbox's* PATH when a sandbox is given,
    because that is the environment forged code runs in; the agent's own shell
    may see binaries the sandbox cannot.
    """
    import platform

    system = platform.system()
    lines = [
        HOST_FACTS_HEADER,
        f"- OS: {system} {platform.release()} ({platform.machine()}), "
        f"Python {sys.version.split()[0]}.",
        f"- This is {'a Windows' if system == 'Windows' else 'a POSIX'} host: "
        f"paths use {os.sep!r}, lines end with {os.linesep!r}.",
    ]

    probes = ("tasklist", "ps", "pgrep", "wmic", "powershell", "cmd", "sh")
    if sandbox is not None:
        resolved = _resolve(sandbox, probes)
        where = "inside the sandbox"
    else:
        import shutil

        resolved = {c: shutil.which(c) for c in probes}
        where = "on PATH"
    present = [c for c in probes if resolved.get(c)]
    absent = [c for c in probes if not resolved.get(c)]

    # "It resolves" and "it can see" are different facts, and on Windows they
    # disagree about `ps`. Measured on the box that produced this comment: 348
    # native processes, `ps` reporting 5 rows, none of them native and not this
    # agent's own. That is the pgrep trap one step further in — the command
    # runs, says nothing useful, and the emptiness reads as "no such process".
    blind = {c: resolved[c] for c in ("ps", "pgrep")
             if _is_msys_binary(resolved.get(c))}
    native = [c for c in ("tasklist", "wmic", "powershell") if resolved.get(c)]

    # A lister that is on PATH but blind and a lister that is missing fail the
    # same way: the probe returns nothing, and nothing reads as "no such
    # process". Note the reasons, then state the lesson once — repeating it
    # after every clause is how a warning turns into wallpaper.
    warned: list[str] = []

    if native:
        lines.append("- Processes: use `tasklist` — it is the native lister here.")
        if blind:
            lines += [
                f"  {', '.join(sorted(blind))} resolves to {blind[sorted(blind)[0]]} —",
                "  a git-bash/MSYS build. It lists MSYS processes ONLY: native",
                "  Windows processes are invisible to it, this agent's own included.",
                "  Do not read a short or empty list from it as \"no such process\".",
            ]
            warned.append("blind")
        posix_gone = [c for c in ("ps", "pgrep") if c in absent]
        if posix_gone:
            lines += [
                f"  {', '.join(posix_gone)} is not resolvable {where}: a probe built on",
                "  it returns *nothing* instead of failing, and empty output reads",
                "  exactly like \"no such process\".",
            ]
            warned.append("absent")
    elif "ps" in present and not blind.get("ps"):
        lines.append(f"- Processes: `ps` is resolvable {where} — use it.")
    elif "ps" in present:
        lines += [
            f"- Processes: `ps` resolves to {resolved['ps']} — a git-bash/MSYS",
            "  build, which lists MSYS processes ONLY. Native Windows processes",
            "  are invisible to it. Prefer `tasklist`, `powershell -NoProfile",
            "  -Command \"Get-Process\"`, or say you cannot check: a short list",
            "  from `ps` here is a limit of the tool, not a fact about the machine.",
        ]
        warned.append("blind")
    else:
        lines.append("- Processes: no known process lister "
                     f"{where} — read /proc directly, or say you cannot check.")

    if warned:
        lines += [
            "  An empty result is not evidence of absence — check what the probe",
            "  actually ran, and whether the lister it used could see at all.",
        ]

    def _label(name: str) -> str:
        return f"{name} (MSYS: native processes invisible)" if name in blind else name

    if present:
        lines.append(f"- Resolvable {where}: "
                     f"{', '.join(sorted(_label(c) for c in present))}.")
    if absent:
        lines.append(f"- NOT resolvable {where}: {', '.join(sorted(absent))} — "
                     f"invoking these yields empty output, not an error.")
    return lines


#: What each builtin tool touches, for the confirmation gate.
#:
#: The gate in `ToolRegistry.call` asks before running a tool whose declared
#: scope needs a freedom the policy switched off (`autonomy/confirm.py`). That
#: only means anything if the tools say what they touch — a builtin that
#: declares nothing needs every freedom, so it would be gated under any
#: restricted policy, including the ones that only want to stop network access.
#: Labelling them is what keeps the question specific.
#:
#: The granularity is the gate's: reads, writes, network, installs. A probe that
#: shells out to `nvidia-smi` is `read_only` here — it does spawn a process, and
#: that is recorded in `required_freedoms` for the freedom that governs running
#: code, but the gate is not the second gate for that decision.
BUILTIN_SCOPES: dict[str, str] = {
    # The memory trio declares its own scope on the spec; the rows are repeated
    # here so this table stays the one place the question "what does this
    # builtin touch?" is answered. A disagreement fails a test rather than
    # silently going one way at runtime.
    "remember": "local_write",
    "recall": "read_only",
    "forget": "local_write",
    # Obligations. The three readers touch nothing; opening, noting, ending
    # and re-focusing one write the mission table in the agent's own store.
    "mission_open": "local_write",
    "mission_note": "local_write",
    "mission_close": "local_write",
    "mission_focus": "local_write",
    "mission_list": "read_only",
    "mission_show": "read_only",
    # These three were missing, which is worse than it sounds: an unscoped
    # builtin is treated as capable of *everything*, so mission_wake and
    # mission_block and mission_sweep were gated by every switched-off freedom
    # at once and could not be called in a supervised session at all. The gate
    # is only as good as the declarations, and these declarations did not exist.
    "mission_wake": "local_write",
    "mission_block": "local_write",
    "mission_sweep": "local_write",
    # Reading the agent's own state. Nothing leaves the process.
    "my_capabilities": "read_only",
    "my_history": "read_only",
    # The unfinished-run pair. Both were missing until 2026-10-02, and the cost
    # was the usual one: an undeclared builtin is treated as capable of
    # everything, so `resume_run` -- the only way back into a run this host cut
    # off, which is the ordinary case here -- was gated by every switched-off
    # freedom at once in the sessions most likely to need it. Both edit the
    # runs table in the agent's own store; neither touches the host.
    "resume_run": "local_write",
    "runs_forget": "local_write",
    "runs_status": "read_only",
    # A fork writes a second record beside the first and touches nothing else.
    "fork_run": "local_write",
    # The prompt lab writes variant text and score lines under the agent's own
    # home; `current` also renders the live prompt, which reaches no further
    # than reading a file does.
    "prompt_lab": "local_write",
    # verify_ledger reads the log and, when asked, writes one anchor row. The
    # anchor is the whole reason it can catch a truncated tail, so it is not
    # split off: this tool's cost is a read plus at most one append.
    "verify_ledger": "local_write",
    "list_tools": "read_only",
    "find_gaps": "read_only",
    # Handing back one tool's schema is a read of the registry in this process.
    # Missing here until 2026-09-28, and the same way the mission_* rows above
    # were: an undeclared builtin is gated by every switched-off freedom at
    # once, so the tool that is the way to reach a demoted tool could not be
    # called in the one session most likely to need it.
    "describe_tool": "read_only",
    # Procedures. Reading one is a read; writing or retiring one edits a file
    # under the skills directories and the index row that points at it.
    "skill_list": "read_only",
    "skill_port": "local_write",
    "skill_view": "read_only",
    "skill_errors": "read_only",
    "skill_write": "local_write",
    "skill_forget": "local_write",
    # The tars port. Both reads: one inspects the vendored tree and this host
    # without writing anything, the other only reads the vendor metadata and
    # in-memory prompt shapes. The write lives in `port_borrowed_skills`, kept
    # separate on purpose -- a read that quietly rewrote a directory would make
    # "what does this touch?" unanswerable from its name.
    "tars_probe": "read_only",
    "tars_skills": "read_only",
    "tars_port_skills": "local_write",
    # Self-modification writes the agent's own policy, prompt or store.
    "amend_self": "local_write",
    "import_package": "system",
    "set_autonomy": "local_write",
    "retire_tool": "local_write",
    # Spawning and designing write nothing themselves; whatever the child then
    # runs is gated on the child's own call, against the same policy.
    "spawn_agent": "read_only",
    "design_team": "read_only",
    # These execute agent-authored code on the host: subprocess, plus a compile
    # cache under the workspace for the GPU pair.
    "forge_tool": "system",
    "evaluate_tool": "system",
    "evolve_tool": "system",
    "gpu_compile": "system",
    "gpu_bench": "system",
    # Probing and arithmetic on numbers the caller already has.
    "gpu_probe": "read_only",
    "gpu_occupancy": "read_only",
    "gpu_units_audit": "read_only",
    "gpu_verify": "read_only",
    # The CPU layer, split the same way and for the same reason. Reading the
    # toolchain, asking whether an artefact built for a target can run here,
    # linting C before it is compiled, the timing-unit audit and the cache
    # report all touch nothing — a misspelled -march is caught by arithmetic,
    # not by crashing. Compiling, running and tuning execute agent-authored
    # code on the host, and unlike the GPU there is no driver to turn a mistake
    # into an error code, so those three are `system`.
    "cpu_probe": "read_only",
    "cpu_runs_here": "read_only",
    "cpu_preflight": "read_only",
    "cpu_units_audit": "read_only",
    "cpu_cache_stats": "read_only",
    "cpu_compile": "system",
    "cpu_run_isolated": "system",
    "cpu_tune": "system",
    # Reading what other processes offer. Nothing is started by either of these
    # two beyond what the config already described.
    "mcp_servers": "read_only",
    # Connecting starts a subprocess, so it declares the scope that covers
    # that. The tools it then imports are a separate question: they carry
    # `undeclared` unless the operator narrowed them in the config, because
    # their code is not here to read.
    "mcp_connect": "system",
    "mcp_call": "system",
    # Reaching a human is network egress and nothing else, so it is gated on
    # exactly the freedom an operator would expect: switch off may_access_
    # network and the agent stops being able to message anyone. Declaring it
    # `system` would have been true but useless -- the gate would ask about
    # arbitrary code execution to send a status line.
    "notify_send": "network",
    "notify_channels": "read_only",
    # Looking. Rendering a page starts a browser, which runs a process; driving
    # it reaches the network, and evaluating script in it can do anything the
    # page could do. The two that read state back declare the narrower scope
    # they actually hold, rather than all of them claiming the widest.
    "browser_open": "system",
    "browser_close": "system",
    "browser_state": "read_only",
    "browser_goto": "network",
    "browser_login": "network",
    "browser_eval": "network",
    "browser_click": "network",
    "browser_locator": "network",
    "window_uia": "system",
    "browser_type": "network",
    "browser_press": "network",
    "browser_screenshot": "local_write",
    "qr_decode": "read_only",
    "see": "network",
    "vision_status": "read_only",
    # Making an image or a clip reaches a model and writes a file. The scope is
    # `network` rather than `write` because the file lands in the agent's own
    # media directory and nowhere the caller named -- the same reasoning that
    # keeps `see` out of `write`.
    "draw": "network",
    "animate": "network",
    "media_status": "read_only",
    # The task table is a file the agent owns. Writing it is a local write;
    # reading back the agenda is not.
    "schedule_add": "local_write",
    "schedule_done": "local_write",
    "schedule_cancel": "local_write",
    "schedule_list": "read_only",
    "schedule_tick": "read_only",
    # This one changes the machine's configuration, so it declares the widest
    # scope: it really does run a subprocess that rewrites Task Scheduler or
    # prints a crontab line.
    "install_system_task": "system",
    # Executing a snippet is the widest thing a tool can do -- it spawns a
    # process and that process can reach anything this one can -- so it
    # declares the widest scope rather than the narrowest true one. The gate
    # that actually stops it is `may_run_arbitrary_code`, checked inside the
    # tool, because that is the decision an operator made when they switched
    # it off (see modes.py's `_gated_bash` for the same reading).
    "run_python": "system",
    "run_shell_command": "system",
    # crawler-stack: fetching a URL is network egress and nothing else.
    "crawl_fast": "network",
    "crawl_stealth": "network",
    "crawl_render": "network",
    "crawl_capabilities": "read_only",
    # earth-search: a remote index over HTTP. `earthexplorer_status` reads the
    # configured deployment without uploading anything, but it still opens a
    # socket to say whether the service is up, and a scope that under-states
    # what a tool does is the one mistake this table exists to prevent.
    "earth_search_text": "network",
    "earth_search_image": "network",
    "earth_search_location": "network",
    "earthexplorer_status": "network",
    "shared_web_search": "network",
}


def _tars_port():
    """The tars adapter module, imported on demand.

    On demand because importing it reads a vendored file off disk, and this
    helper is called from a tool body -- i.e. only when a run actually asks
    what was borrowed. A top-level import would put a filesystem read in front
    of every start, to answer a question most runs never ask.
    """
    from . import tars_port as tp
    return tp


def _main_body(code: str) -> str:
    """The snippet as the body of one function, its last expression returned.

    A REPL shows the value of a bare expression; a script does not. An agent
    asking "how many lines is this file" writes the expression, not a `print`
    around it, and a tool that silently answers nothing is a tool the agent
    stops trusting and starts working around -- which is the shape of the
    incident this tool exists to end. So the last bare expression is returned,
    at the cost of one `ast` walk rather than a rule the model must remember.

    Raises `SyntaxError` for a snippet that is not Python, which the caller
    reports the same way the sandbox reports one.
    """
    tree = ast.parse(code)
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = tree.body.pop()
        ret = ast.Return(value=last.value)
        ast.copy_location(ret, last)
        tree.body.append(ret)
    return "def main():\n" + textwrap.indent(ast.unparse(tree), "    ") + "\n"


def _render_run(res: Any, cap: float) -> str:
    """One sandbox result, laid out for the model rather than for a parser.

    Three outcomes worth different words: the operator stopped it (not a
    verdict on the code), it ran out of time (a verdict on the code), and it
    ran and failed (a verdict on the code, with a reason). Collapsing the first
    into either of the others is how an agent learns to retry something a
    person deliberately stopped.
    """
    out = (res.stdout or "").strip()
    if res.aborted:
        return "stopped by the operator before it finished"
    if res.timed_out:
        head = f"timed out after {cap:g}s and was killed"
        return f"{head}. What it printed first:\n{out}" if out else head
    if res.error:
        return f"{out}\n[error] {res.error}" if out else f"[error] {res.error}"
    if res.output not in (None, ""):
        # A snippet whose last statement is a bare expression prints nothing,
        # and the value it evaluated to is the answer.
        return f"{out}\n-> {res.output}" if out else str(res.output)
    return out or "(no output)"


class _Unarbitrated:
    """The verdict when the arbiter itself failed: no coverage, forge may go on.

    A distinct object rather than `None`, so every caller reads the same three
    attributes and a missing one is an AttributeError at the source instead of a
    silent "no coverage".
    """

    refused = False
    veto = None
    ranked: tuple = ()
    reason = "the arbiter could not be consulted"

    @staticmethod
    def context_block() -> str:
        return ""


def _claim_check_of(spec) -> dict[str, Any]:
    """The claim gate's row from a tool's stored verification record.

    Read out of `spec.verification` rather than recomputed: the point of the
    badge is that it says what was recorded when the tool was sealed, not what
    would be recorded if the tool were run again now.
    """
    record = getattr(spec, "verification", None) or {}
    for check in record.get("checks", []) or []:
        if isinstance(check, dict) and check.get("name") == "claim":
            return check
    return {}


def claim_badge(spec) -> str:
    """One token on the tool list for what the claim gate said, or nothing.

    Nothing when there is no claim row (tools sealed before the gate existed)
    and nothing when the gate had no rail to perturb. Both are honest blanks:
    the first because no claim was checked, the second because none was made.
    What must never be blank is a tool that claims to measure something and
    failed the controls — that one says claim=FAIL on every listing.
    """
    check = _claim_check_of(spec)
    if not check:
        return ""
    evidence = check.get("evidence") or {}
    if not evidence.get("applicable"):
        return ""
    return "claim=pass" if check.get("passed") else "claim=FAIL"


def claim_record(spec) -> str:
    """The claim gate's findings for one tool, in the words a reader acts on.

    "claim: 6/6" says nothing about which control moved and which did not, and
    the whole point of this gate is that a green battery can sit on top of a
    wrong answer. So the findings are printed rather than summarised.
    """
    check = _claim_check_of(spec)
    if not check:
        return ""
    evidence = check.get("evidence") or {}
    if not evidence.get("applicable"):
        return "claim gate: not applicable — " + (
            (evidence.get("findings") or [{}])[0].get("detail", "no rail declared"))
    out = [f"claim gate [{'PASS' if check.get('passed') else 'FAIL'}] "
           f"kind={evidence.get('kind', '?')} rail={evidence.get('rail', '')!r}"]
    for finding in evidence.get("findings", []) or []:
        out.append("  %s claim/%s: %s" % ("ok  " if finding.get("ok") else "FAIL",
                                          finding.get("name"), finding.get("detail", "")))
    return "\n".join(out)


@dataclass
class ForgeAgent:
    llm: LLMClient
    registry: ToolRegistry = field(default_factory=ToolRegistry)
    sandbox: Sandbox = field(default_factory=Sandbox)
    generator: Any = None
    forge_config: ForgeConfig = field(default_factory=ForgeConfig)
    system_prompt: str = AUTONOMOUS_SYSTEM
    max_turns: int | None = None              # None = unbounded (agent decides)
    policy: AutonomyPolicy = field(default_factory=AutonomyPolicy)
    store: ToolStore | None = None
    enable_meta_cognition: bool = False
    enable_evolution: bool = True
    trace: list[dict[str, Any]] = field(default_factory=list)
    topology: Topology = field(default_factory=Topology.single_agent)
    # Asked before running a tool that needs a switched-off freedom. Left None
    # the gate fails closed — see autonomy/confirm.py and ToolRegistry._gate.
    confirmer: Any = None
    # The operator's channel into a run in progress (core/steering.py). None
    # means nobody is watching, which is the honest state for a piped or
    # unattended run — not a degraded one.
    steer: Any = None
    # How a run stays coherent past the context window (core/compaction.py).
    # None means "build the default": a model summary with a deterministic
    # fallback. A run that never approaches the window never pays for it.
    compactor: Any = None
    # Set when this agent is a child spawned into a role (autonomy/roles.py).
    # Empty for a top-level run, which is what a parent is: nobody is above it
    # to assign one.
    role: str = ""
    role_brief: str = ""

    def __post_init__(self) -> None:
        if self.generator is None:
            self.generator = TemplateGenerator()

        # The gate lives on the registry because that is where every tool
        # actually runs. Without this the policy would be a comment again.
        self.registry.policy = self.policy
        # Permission rules in front of the terminal question (autonomy/confirm.py
        # `rule_confirmer`). Claude's permission order is deny -> rules -> ask ->
        # policy default, and the part worth copying is the first two: an
        # operator who has already said "never let it touch D:\Windows" should
        # not be asked again, and one who has said "this one is fine" should not
        # be asked either. Rounds of the same question are how an approval prompt
        # trains its reader to stop reading -- the exact failure the terminal
        # confirmer's own docstring warns about.
        self.registry.confirmer = self._chained_confirmer()
        # Retiring or quarantining a tool is a judgement about the tool, and a
        # judgement that lasts only until the process exits is not one. The
        # registry owns the transitions; the agent owns the store; this is the
        # wire between them. Without it every state change was memory-only and
        # the next session loaded the tool back as `active`.
        self.registry.on_state_change = self._persist_tool_state

        # The control plane: one object that remembers what the gate, the
        # declaration check and the self-modifier decided. Built before both of
        # the things it observes, because it is handed to them at construction.
        # With no `store` on this agent its ledger is None and every receipt is
        # counted but not written -- and `summary()` says `writing: False` rather
        # than reporting an audit trail that does not exist.
        # The process-wide plane, not a private one: the registry resolves its
        # own recorder through `plane()`, and a second plane here would put the
        # gate receipts somewhere nothing reads while `summary()` reported a run
        # that had none.
        # No argument: `plane()` takes none, and the ControlPlane it returns
        # already defaults agent="autoforge". The first version of this line
        # passed agent="autoforge" and raised TypeError at construction, which
        # took every test that builds a real agent down with it -- a
        # construction-time failure in the object all the other tests need.
        # Caught and fixed by the other session; recorded here because the bug
        # was mine, and the next reader should not have to diff to learn that.
        self.controls = control_plane()
        self.selfmod = SelfModifier(
            require_rationale=self.policy.require_change_rationale,
            log_all=self.policy.log_all_changes,
            controls=self.controls,
        )
        self.verifier = ToolVerifier(
            self.llm, sandbox=self.sandbox,
            run_execution_check=self.forge_config.require_execution,
            run_trigger_check=self.forge_config.require_trigger,
            run_negative_check=self.forge_config.require_negative,
            run_claim_check=getattr(self.forge_config, "require_claim", True),
        )
        self.pipeline = ForgePipeline(
            self.generator, self.verifier, self.registry,
            config=self.forge_config, sandbox=self.sandbox,
            policy=self.policy,
            on_event=self._on_forge_event,
        )
        self.router = BehaviourRouter(self.registry)
        # The call site the router never had. Constructed here, next to the
        # router it scores with, and consulted on the forge path -- see
        # `_arbitrate_forge`. Until this existed, `self.router` was built, its
        # weights were amendable, and `rank()` was called from nowhere in the
        # package: seven references to routing weights, zero decisions.
        self.arbiter = Arbiter(self.router, self.registry)
        # Needs whose forge the operator interrupted, normalised. Read by
        # `forge_tool` -- see the note there for why the second attempt at an
        # interrupted need is the wrong move rather than the right one.
        self._interrupted_needs: set[str] = set()

        # MCP: servers named in the config file, plus -- when the config asks
        # for it -- the ones the other agents on this machine already have.
        # None of them started yet. The hub is built here so its caches are
        # per-agent, but no subprocess is spawned until the agent asks for one:
        # a config entry says how to reach a server, not that it should be
        # running. `merged_servers` reads the ecosystem only if
        # `mcp.ecosystem` is on, so the default costs one dict lookup.
        self.mcp_servers, self._mcp_problems = merged_servers(load())

        # Reaching a human. Built from the config at construction for the same
        # reason MCP servers are: a config entry says how to reach someone, not
        # that a message is owed. Nothing is sent until the agent calls
        # notify_send, and the failures are carried rather than raised so an
        # unreadable channel is reported in the menu instead of at the moment
        # the agent needs to speak.
        self.notify_channels, self._notify_problems = channels_from_config(load())
        self.notifier = Notifier(self.notify_channels)

        # The agent's own agenda. Opened here, fired by `schedule_tick` (the
        # agent deciding to look) or by `python -m autoforge tick` (the OS
        # deciding to wake it). The table stores; it never fires by itself.
        self.schedule = Schedule()
        self.mcp = MCPHub(self.mcp_servers)

        # Seeing. Two halves that are useless apart: a browser to render what
        # only exists after scripts run, and a vision endpoint to read the
        # picture back. Neither is started or contacted at construction -- the
        # browser process is launched on first use and the vision config is
        # only read into a client. An agent that is never asked to look never
        # costs anything for being able to.
        self.vision, self._vision_problem = vision_from_config(load())
        # The other half of the same idea: a client that can *make* a picture
        # or a clip. Built the same way and for the same reason -- reading the
        # config into a client costs nothing, and the endpoint is only
        # contacted when a tool is actually called.
        self.media, self._media_problem = media_from_config(load())
        # A third kind of reading: not a picture's contents but a place's.
        # Built the same way -- config in, client out, nothing contacted until
        # a tool is called -- because the free mirror needs no credentials and
        # an agent never asked about the ground should pay nothing for being
        # able to look at it.
        self.explorer, self._explorer_problem = explorer_from_config(load())
        self._browser: Browser | None = None
        self._browser_proc: Any = None
        self._browser_endpoint = os.environ.get(
            "AUTOFORGE_CDP_ENDPOINT", "http://127.0.0.1:9222")

        # Skills: procedures on disk, ranked by how often they were loaded.
        # Scanned at construction because the prompt menu is built per run, and
        # a menu assembled from a stale scan would offer procedures that are no
        # longer there — worse than offering none.
        self.skills = SkillLibrary(store=self.store)
        try:
            self.skills.scan()
        except OSError:
            # An unreadable skills directory is not a reason to refuse to run.
            # The library records the failure and reports it in the menu.
            pass

        # Tools from previous sessions. Without this the store is write-only:
        # every forge saves a tool and nothing ever reads it back, so the agent
        # starts each session with an empty library and re-forges what it
        # already made. The symptom is subtle -- `list_tools` shows only the
        # builtins, which reads as "I have never forged anything" rather than
        # as "the load step is missing" -- and it is the difference between a
        # library and a log file.
        self._load_persisted_tools()

        # Coherence past the window. The summarizer is the model itself -- it is
        # the only thing present that can tell a decision from a command -- with
        # the deterministic summarizer behind it, so a model that fails or
        # returns junk degrades the note rather than the run. Which messages may
        # be dropped, and the operator's own words being kept out of the
        # summarizer's reach entirely, are the Compactor's business.
        if self.compactor is None:
            self.compactor = Compactor(
                # The summarizer is a *model call*, so it asks the cheap
                # question -- the same one `core.agent.Agent` hands to its own
                # summarizer. A question typed during a summary costs nothing
                # that cannot be asked again; only the forge and the sandbox ask
                # the narrow question.
                summarizer=LLMSummarizer(
                    self.llm, should_abort=self._operator_should_yield),
                fallback=DeterministicSummarizer(),
                log_path=default_log_path(),
            )

        # unlimited_turns is the agent's own claim on unbounded loops. When it
        # is off, an unbounded request gets a real ceiling instead of the
        # "there is no hidden turn limit" the prompt promises. Set explicitly
        # afterwards, this call is honoured as an override.
        if not self.policy.unlimited_turns and self.max_turns is None:
            self.max_turns = SUPERVISED_TURN_CAP

        self.evolution: EvolutionEngine | None = None
        if self.enable_evolution:
            self.evolution = EvolutionEngine(
                self.llm, self.verifier, population_size=3,
            )

        self.metacog: MetaCognition | None = None
        if self.enable_meta_cognition:
            self.metacog = MetaCognition(self.llm, self.registry, self.pipeline)

        # The delegation route is wired here, not left to a caller: the
        # provider is what answers "which model does the child run on", and a
        # spawner without one runs every child on the parent's model by default
        # -- which is fine, but it means the whole backend layer (ported from
        # hermes, 2026-11) was dead code reachable only from a test. Wired with
        # the active/default backend so a config can switch it and an explicit
        # `delegation.backend` that does not resolve refuses the spawn instead
        # of quietly using `default`.
        try:
            from .autonomy.delegation import default_registry as _deleg_reg
            _deleg_config = dict(getattr(self, "delegation_config", None) or {})
            _deleg = _deleg_reg().active(_deleg_config)
        except Exception:                    # noqa: BLE001 - see below
            # A backend that cannot resolve must not take the agent down with
            # it: spawning is one capability of many, and refusing to construct
            # the agent would turn a routing problem into a total outage.
            _deleg, _deleg_config = None, {}
        self.spawner = Spawner(
            registry=self.registry,
            agent_factory=_default_agent_factory(self),
            policy=self.policy,
            delegation=_deleg,
            delegation_config=_deleg_config,
        )

        self.topology_designer = TopologyDesigner(self.llm)

        # Live observer, attached only for the duration of a run (see `run`).
        self._progress: Any = None

        self._register_meta_tools()

        if self.store is not None and self.policy.log_all_changes:
            self.store.log_event("agent_init", {"policy": self.policy.to_dict()})

        # Binding lives in `attach_store`, not here. `store` is a class attribute
        # assigned from outside after construction -- the CLI does it, and a bare
        # test agent never has one -- so a bind at this point binds to nothing and
        # looks identical from the inside. A second copy of the bind lived here
        # for one edit too long, which is the argument in miniature for one entry
        # point rather than two: two attempts to bind is how one of them quietly
        # stops being the live one.

    # ------------------------------------------------------------------
    # meta tools — the agent's handle on itself
    # ------------------------------------------------------------------
    def _register_meta_tools(self) -> None:
        self._tool_forge()
        self._tool_evolve()
        self._tool_spawn()
        self._tool_design_team()
        self._tool_amend()
        self._tool_autonomy()
        self._tool_source()
        self._tool_list()
        self._tool_describe()
        self._tool_evaluate()
        self._tool_gaps()
        self._tool_retire()
        self._tool_capabilities()
        self._tool_history()
        self._tool_memory()
        self._tool_skills()
        self._tool_tars()
        self._tool_mcp()
        self._tool_gpu()
        self._tool_cpu()
        self._tool_crawler()
        self._tool_notify()
        self._tool_schedule()
        self._tool_mission()
        # Runs sit next to the mission and the schedule on purpose: all three
        # answer "what is outstanding", and the one that is easiest to lose is
        # the one whose process is already dead.
        self._tool_runs()
        self._tool_browser()
        self._tool_vision()
        self._tool_media()
        self._tool_earthexplorer()
        self._tool_code()
        self._tool_shared_web_search()
        # Hot reload reruns this registration pass on the live agent.
        # Bring in saved tools too, rather than waiting for a process restart.
        if getattr(self, "store", None) is not None:
            self._load_persisted_tools()

    def _budget_lines(self) -> list[str]:
        """Tokens spent and cached, by run, from the ledger.

        Claude reports cache-read and cache-write tokens separately because the
        two cost different amounts, and OpenAI/DeepSeek report
        `prompt_tokens_details.cached_tokens`. The client already totals both
        (`core/llm.account_usage`), and the run row in the ledger already carries
        them -- but nothing ever read them back, so "this loop is getting more
        expensive" could only be felt, never measured. It is the one number that
        says whether the prompt budget work actually paid, and it costs one
        SELECT per run that can fall back to nothing.
        """
        if not self.store:
            return []
        try:
            rows = self.store.get_events(limit=200)
        except Exception:                                   # noqa: BLE001
            return []
        runs: list[dict[str, Any]] = []
        for r in rows:
            if r.get("kind") != "run":
                continue
            payload = r.get("payload") or {}
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except ValueError:
                    continue
            usage = payload.get("usage") or {}
            if not usage:
                continue
            runs.append({"prompt": int(usage.get("prompt_tokens") or 0),
                         "cached": int(usage.get("cached_tokens") or 0),
                         "calls": int(usage.get("calls") or 0)})
            if len(runs) >= 5:
                break
        if not runs:
            return []
        total_prompt = sum(r["prompt"] for r in runs)
        total_cached = sum(r["cached"] for r in runs)
        hit = (total_cached / total_prompt) if total_prompt else 0.0
        last = runs[0]
        lines = ["TOKEN BUDGET (last %d run(s), from the ledger)" % len(runs)]
        for i, r in enumerate(runs, 1):
            pct = (r["cached"] / r["prompt"] * 100) if r["prompt"] else 0.0
            lines.append(f"- run -{i + 1}: {r['prompt']:,} prompt tokens in "
                         f"{r['calls']} call(s), {pct:.0f}% served from cache")
        lines.append(f"- newest run: {last['prompt']:,} prompt tokens; "
                     f"cache hit {hit * 100:.0f}% across these runs")
        if runs and hit < 0.2 and total_prompt > 50000:
            lines.append("- under 20% cached over >50k prompt tokens: something "
                         "volatile is sitting early in the prompt and invalidating "
                         "the prefix on every turn")
        return lines


    def _chained_confirmer(self):
        """Rules first, then the operator. Returned, not installed here.

        Kept as a method so a later tool registration can rebuild it: the rule
        set is derived from the library (a tool's `effect_signature` and its
        tags), and a chain built once at construction would answer for a library
        that no longer exists. Same reason the prompt is rebuilt per run.
        """
        from .autonomy.confirm import rule_confirmer

        try:
            from .configfile import load as _load
            raw = _load().get("permissions") or {}
        except Exception:                                  # noqa: BLE001
            raw = {}
        inner = self.confirmer
        chain = rule_confirmer(raw, inner)
        self._permission_problems = list(getattr(chain, "problems", []))
        return chain


    def _import_package(self, path: str) -> str:
        """Install edited source into the running process, mid-turn.

        The gap this closes is narrow and specific. `amend_self` rewrites the
        system prompt in memory and dies with the process. Editing agent.py
        persists but needs a restart. Neither one is *hot*: there was no path
        from "the code on disk changed" to "the process I am running in is
        executing it". This is that path, and it exists because the alternative
        -- restart and lose the conversation -- is the reason a live agent
        would rather describe a fix than make one.

        What happens, in order, and why each step is there:

          1. the edit stays on disk; nothing is imported from the working tree,
             so a half-saved file cannot be installed by accident;
          2. the tree is COPIED to a staging directory outside the repo, and the
             copy is what gets reloaded. An install that fails there tells you
             the edit is wrong; an install that fails in the live tree tells you
             the agent is now broken;
          3. the staged agent.py is hashed and that exact byte-content is the
             tree that is installed -- the check is what stops "I verified one
             thing and shipped another";
          4. if any module raises while being re-executed, every module's
             namespace is restored from the snapshot taken before the reload
             started. `importlib.reload` writes into the live namespace, so
             without that a syntax error halfway through leaves a process that
             is neither the old version nor the new one;
          5. the live agent's class is swapped in place, so the object the run
             loop already holds now dispatches to the new code, and its meta
             tools are re-registered so a method the edit added is reachable by
             the model.

        The loop that is already executing resumes in the old frame: new code
        takes effect at the next dispatch through this object, not mid-statement.
        That limit is real and is reported rather than hidden.
        """
        if not self.policy.may_modify_own_prompt:
            return ("Denied by autonomy policy: may_modify_own_prompt is off, "
                    "and this is a modification of the code that runs me.")
        repo = path or self._source_root()
        if not repo or not os.path.isdir(repo):
            return (f"No source tree to import from: {repo!r}. Point me at the "
                    "repository that contains the autoforge package.")
        repo = os.path.abspath(repo)

        # Absolute, not relative: this function is compiled into its own
        # namespace by the registry, where a relative import has no parent
        # package to resolve against -- `from .. import x` dies with
        # "attempted relative import beyond top-level package".
        import importlib
        engine = importlib.import_module(
            (self.__class__.__module__.split(".")[0] or "autoforge")
            + ".package_hot_reload")
        import shutil
        import tempfile

        src_pkg = os.path.join(repo, "autoforge")
        if not os.path.isfile(os.path.join(src_pkg, "agent.py")):
            return f"{repo} does not look like the repository: no autoforge/agent.py in it."

        # The staging copy is where the edit is proved. It is placed next to
        # nothing the running process imported, so the import that follows is
        # not served out of __pycache__ for the live tree -- an edit that never
        # took effect is the one failure this whole file exists to prevent, and
        # a stale .pyc looks exactly like success.
        live_hash = engine.sha256_file(os.path.join(src_pkg, "agent.py"))
        # Where THIS process really imported from: the class's own module file,
        # not the instance (an instance has no __file__ -- reading one off it
        # silently yields "" and makes the report claim a tree it never saw).
        live_file = ""
        try:
            import sys as _sys
            live_file = getattr(_sys.modules.get(type(self).__module__), "__file__", "") or ""
        except Exception:                                     # noqa: BLE001
            live_file = ""
        live_base = os.path.dirname(os.path.dirname(os.path.abspath(live_file))) if live_file else ""
        same_tree = os.path.normcase(live_base) == os.path.normcase(repo)
        stage = os.path.join(tempfile.gettempdir(), "autoforge_hotstage")
        if os.path.isdir(stage):
            shutil.rmtree(stage, ignore_errors=True)
        os.makedirs(stage, exist_ok=True)
        shutil.copytree(src_pkg, os.path.join(stage, "autoforge"),
                        ignore=shutil.ignore_patterns("__pycache__", "*.bak*"))
        staged_agent = os.path.join(stage, "autoforge", "agent.py")
        sha = engine.sha256_file(staged_agent)
        report_prologue = (
            "source tree: %s\n"
            "staged copy: %s   sha256 %s\n"
            "the copy is the tree that is installed, so what was hashed is what "
            "runs.%s" % (
                repo, stage, sha[:16],
                "" if same_tree else
                "\nNOTE: the running process was imported from %s, a different\n"
                "tree from the one being installed; the installation still lands\n"
                "in this process, but the two trees now differ on disk." % live_base,
            ))

        rep = engine.install(stage, check_sha=sha)

        if rep["failed"]:
            what = rep["failed"][0]
            return ("Import refused, nothing installed. %s: %s. "
                    "The process is unchanged (snapshot restored:%s)."
                    % (what[0], what[1].splitlines()[0][:200], rep["rolled_back"]))
        head = (report_prologue + "\nInstalled %d module(s) in %.2fs; %s."
                % (len(rep["reloaded"]), rep.get("elapsed_s", 0),
                   rep["swap_error"] or "no live object to swap"))
        if rep.get("tools_added"):
            head += " New tools reachable now: " + ", ".join(rep["tools_added"]) + "."
        head += (" The turn in flight finishes in the old frame; the next call "
                 "is the new code.")
        return head

    def _source_root(self) -> str:
        """Where the agent's own source lives, worked out from this module."""
        here = os.path.abspath(__file__)
        return os.path.dirname(os.path.dirname(here))

    def _add(self, spec: ToolSpec) -> None:
        # Say what this tool touches, so a switched-off freedom has something to
        # key off. See BUILTIN_SCOPES; an explicit declaration on the spec wins.
        if not spec.effect_signature:
            spec.effect_signature = BUILTIN_SCOPES.get(spec.name, "")
        self.registry.register(spec)
        self.registry.promote(spec.name)

    # ------------------------------------------------------------------
    # the prompt budget: what the library costs every turn
    # ------------------------------------------------------------------
    def _tool_schema_chars(self, *, own_only: bool = True) -> int:
        """Total characters of tool schema that ride in every prompt.

        Measured from the same `schema` property the model is sent, so this
        cannot drift from what is actually billed. Roughly four characters to
        the token, so 6000 characters is about 1500 tokens per turn, every
        turn, before the conversation starts.

        `own_only` (the default) counts the tools this agent added, not the
        frozen builtin baseline. The baseline is the whole 50-odd tool set the
        framework ships, it cannot be retired, and on this machine it is ~24.6k
        characters on its own -- so counting it put the total permanently over
        the 6,000 cap. The number then described the framework rather than the
        library it exists to bound, and because the caller treated an
        over-budget report as a refusal, the forge it was meant to make
        *justify itself* was instead refused outright, every time, on every
        machine with the full tool set. Settled 2026-09-15.
        """
        total = 0
        for name in self.registry.names():
            spec = self.registry.get(name)
            if spec is None:
                continue
            if own_only and (spec.source or "") == "builtin":
                # Not the agent's to weigh: shipping tools are not a library
                # decision, and no retire_tool can give this context back.
                continue
            try:
                total += len(json.dumps(spec.schema, ensure_ascii=False))
            except (TypeError, ValueError):
                total += len(spec.name) + len(spec.description or "")
        return total

    def _tool_budget_report(self) -> str:
        """Empty when there is room; a warning when the forge should justify itself.

        Returns a string rather than raising, because the right response to an
        over-budget library is not to refuse the work -- the need may be real
        and urgent -- but to make the agent name what it is trading away. A
        silent forge at the cap is how a library becomes mostly sediment.
        """
        used = self._tool_schema_chars()
        if used <= TOOL_SCHEMA_BUDGET_CHARS:
            return ""
        return (
            f"Tool schema budget exceeded: {used} chars in the prompt every "
            f"turn, over the {TOOL_SCHEMA_BUDGET_CHARS}-char budget. Forging "
            "another adds to a cost that is paid on every request, not once. "
            "Retire a tool you no longer need (retire_tool) and forge again, or "
            "state which existing tool this one is worth replacing and why."
        )

    # ------------------------------------------------------------------
    # frozen baselines — the exam the mutants do not write
    # ------------------------------------------------------------------
    def _baseline_for(self, spec: ToolSpec) -> FrozenBaseline:
        """The tool's pinned obligation set, created on first evolution.

        Loaded from the store so the ratchet survives process restarts; a
        baseline that only lives in RAM resets to "whatever the current version
        is", which is exactly the erosion this guards against.
        """
        stored = self.store.load_baseline(spec.name) if self.store else None
        return FrozenBaseline.from_dict(stored) if stored else FrozenBaseline.capture(spec)

    def _freeze_baseline(self, baseline: FrozenBaseline) -> None:
        if self.store:
            self.store.save_baseline(baseline)

    def _operator_should_yield(self) -> bool:
        """The *cheap* question: should a model call give way so they get a reply?

        ForgeAgent's own long steps deliberately do not ask this. They ask
        `_operator_wants_the_floor`, which now means only "a real /stop", so a
        question cannot destroy a forge that is minutes into its work.
        """
        if self.steer is None:
            return False
        try:
            return bool(self.steer.has_pending()) or bool(self.steer.stop_requested())
        except Exception:                     # noqa: BLE001 - reads as "no"
            return False

    def _operator_wants_the_floor(self) -> bool:
        """Whether a *long* step must give way -- only a real /stop.

        The forge is the one step in this framework that runs for minutes, so
        it is the one that most needs to be interruptible from the inside. This
        is the same question `core.agent.Agent` asks of its own long steps --
        asked here too because a forge is reached from a *tool call*, one layer
        below the loop, and the loop's boundary check cannot see inside it.

        Only `stop_requested`, NOT `has_pending`. This method used to be a
        copy of `_operator_should_yield` above -- the same
        `has_pending or stop_requested` -- which silently undid the fix that
        test_steering.py exists to pin: a question typed while a forge ran
        arrived here as an abort and threw the whole round away. The call site
        says so in a comment ("Only a real /stop may kill a forge") and the
        predicate it handed over did the opposite. Four long jobs were recorded
        as "stopped at the operator's request" and every one was killed by
        "how is it going?".
        """
        if self.steer is None:
            return False
        try:
            return bool(self.steer.stop_requested())
        except Exception:                     # noqa: BLE001 - reads as "no"
            return False

    # Words that describe a *sentence*, not a capability. Without this the
    # lexical half matches on "with" and "report" and names five tools that
    # have nothing to do with the need.
    _LEXICAL_STOPWORDS = frozenset(
        "with this that from into when then your have will does each some more "
        "need tool which what over under than make made used using".split())

    @staticmethod
    def _market_search_fetch(req: Any, budget: float) -> Any:
        """The one place the search half reaches the network.

        Named rather than inlined so a test can fake the transport without
        faking the logic: the deadline lives in `_fetch_json_with_deadline` and
        is pinned by its own test, while everything about *interpreting* an
        answer stays reachable from a monkeypatch.
        """
        return _fetch_json_with_deadline(req, budget, ForgeAgent.MAX_MARKET_BYTES)

    #: Hard ceiling on a market response body. The shelf's /resources was 52 MB
    #: on 2026-10-23 and grows with every forge, so "read it all and parse it" is
    #: a way to spend a gigabyte of memory on a duplicate check.
    MAX_MARKET_BYTES = 8 * 1024 * 1024

    def _market_search(self, need: str, k: int = 5) -> list[dict[str, Any]]:
        """Semantic hits from the sibling market's `/search`, best-effort.

        `/resources` is lexical: it can only find an entry that shares *words*
        with the need, so a tool that already does the job under different words
        is invisible to it -- which is the whole case a duplicate check exists
        to catch. On 2026-09-16 the market grew a hybrid dense+BM25 endpoint
        with a cross-encoder rerank, so the gate can ask the question it means
        to ask instead of the one string matching can answer.

        Returns [] on any failure, including no such endpoint on an older
        market. [] means *no answer*, never *nothing there*: the caller must not
        read a broken search as an empty shelf.
        """
        try:
            import json as _json
            import os as _os
            import urllib.parse as _parse
            import urllib.request as _url
            base = _os.environ.get("TOOLMARKET_URL", "http://127.0.0.1:8000")
            qs = _parse.urlencode({"q": need, "k": int(k)})
            req = _url.Request(base.rstrip("/") + "/search?" + qs)
            # 8 seconds was the right budget for a pure lexical scan and the wrong
            # one for a market that reranks with a chat model: measured 2026-10-22
            # at 6.3-8.3s per query on this host, so the better the shelf got at
            # ranking, the more reliably this lookup timed out and recorded
            # "no answer". Waiting longer costs one pre-forge step; timing out
            # costs the whole duplicate check.
            budget = float(_os.environ.get("TOOLMARKET_SEARCH_TIMEOUT") or 30.0)
            # urlopen's timeout is a socket timeout, not a deadline, and the body
            # is read unbounded (/resources measured at 52 MB on 2026-10-23). Both
            # are fixed here: a child process does the fetch and is killed at a
            # real wall-clock deadline.
            data = self._market_search_fetch(req, budget)
        except Exception as exc:                          # noqa: BLE001
            self._record("market_semantic_lookup", {
                "need": need, "ok": False,
                "error": "%s: %s" % (type(exc).__name__, exc)})
            return []
        if isinstance(data, dict):
            results = data.get("results") or []
            conf = data.get("confidence") if isinstance(data.get("confidence"), dict) else {}
        else:
            results, conf = (data if isinstance(data, list) else []), {}
        if not isinstance(results, list):
            results = []
        # The endpoint says so itself when its best hit is below its own
        # threshold. Taking it at its word is the difference between a ranked
        # list and a claim.
        mode = data.get("mode") if isinstance(data, dict) else None
        if conf.get("confident") is False:
            # `mode` is recorded because "no candidates" and "bm25-only, because
            # the dense leg is dead" are the same empty list and different
            # diseases. On 2026-10-22 the second one hid behind the first for
            # weeks.
            self._record("market_semantic_lookup", {
                "need": need, "ok": True, "confident": False, "mode": mode,
                "hits": []})
            return []
        scored: list[dict[str, Any]] = []
        for item in results:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            try:
                score = float(item.get("score") or 0.0)
            except (TypeError, ValueError):
                score = 0.0
            scored.append({"name": str(item["name"]), "score": score,
                           "description": str(item.get("description") or "")})
        if not scored:
            return []
        top = max(x["score"] for x in scored)
        # A hit is an entry that stands with the top one, not an entry that
        # merely exists. Measured on this shelf: the correct answer for "count
        # running processes on this windows box" scored 0.10 with the runner-up
        # at 0.038, while a genuine synonym cluster came back 0.99/0.98/0.95.
        # Next to the top score, both shapes are obvious; next to zero, neither
        # is, and the gate would cry duplicate on every forge.
        floor = max(0.01, 0.5 * top)
        kept = [x for x in scored if x["score"] >= floor][:k]
        self._record("market_semantic_lookup", {
            "need": need, "ok": True, "confident": conf.get("confident"),
            "top_score": top, "hits": [x["name"] for x in kept]})
        return kept

    @staticmethod
    def _canon_token(token: str) -> str:
        """One word from a name, reduced to what it means, not how it ends.

        Equality after this reduction, never a prefix test. A prefix test is
        what made `repo` match `report` on 2026-09-16 and reported
        `inspect_repo_gitignore_and_systemdrive_dir` as an overlap for a need
        about transcoding video. The endings below are a closed list on
        purpose: an open one is a spell-checker, and this is not a spell-check.
        """
        for suffix in ("ing", "es", "s", "ed"):
            if len(token) > 4 and token.endswith(suffix):
                return token[: -len(suffix)]
        return token

    @classmethod
    def _name_tokens(cls, text: str) -> list[str]:
        """A tool name or a need, as comparable lower-case words."""
        return [cls._canon_token(t)
                for t in re.split(r"[^a-z0-9]+", str(text).lower()) if t]
    # Words that describe a sentence rather than a capability. They are struck
    # out before any *counting* happens, because `and`, `the` and `with` are how
    # two unrelated names otherwise reach the two-word threshold.
    _NAME_STOPWORDS = frozenset(
        "the and for with from into when then your have will does each some more "
        "this that need tool which what over under than make made used using".split())

    def _lexical_name_hits(self, need: str, items: list[Any]) -> list[str]:
        """Entries whose *name* is the need's, judged from `/resources` alone.

        Deliberately name-only. The first version of this gate also matched on
        description words, and on 2026-09-16 that named `host_artifact_scan` and
        `verify_tool_schema_budget` as overlaps for questions about processes
        and about ffmpeg -- every one of them a two-word coincidence. Matching a
        description is not matching a name, and "the same name" is the half of
        the duplicate check `/resources` can answer. "The same job under
        different words" is the other half, and `_market_search` answers it.

        Rule: the whole name appears in the need, or a multi-word name shares at
        least two of its own words with it -- equality after `_canon_token`, not
        a prefix and not a substring, so `repo` does not match `report`.

        What this deliberately does not catch: an abbreviation. `win` is not
        `window`, so a need phrased with "windows" does not match
        `list_agent_processes_win` *by name*. That is what `/search` is for, and
        on the live shelf it does catch it -- which is the reason the gate asks
        both questions instead of picking the cheaper one.
        """
        need_tokens = list(self._name_tokens(need))
        need_norm = " ".join(need_tokens)
        need_content = {t for t in need_tokens
                        if len(t) >= 3 and t not in self._NAME_STOPWORDS}
        hits: list[str] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "")
            if not name:
                continue
            if name.lower().replace("_", " ") in need_norm:
                hits.append(name)          # the whole name, verbatim
                continue
            tokens = {t for t in self._name_tokens(name)
                      if len(t) >= 3 and t not in self._NAME_STOPWORDS}
            if not tokens:
                continue
            if len(tokens) == 1:
                if tokens <= need_content:
                    hits.append(name)
                continue
            if len(tokens & need_content) >= 2:
                hits.append(name)
        return hits

    # A need arrives as a sentence; the registry's `search` is conjunctive.
    # Measured 2026-09-17: "pdf merge", "github issues", "web scrape" and
    # "send email" all returned 0 servers, while "pdf" and "github" alone
    # returned 8 each. So the sentence is reduced to one content word. Longest
    # first, because in "count running processes on this windows box" the
    # informative word is `processes` and the longest-word rule finds it without
    # a dictionary. Two words are tried at most, so the worst case is two
    # requests, not one per word.
    _DISCOVER_WORDS_AT_MOST = 2

    def _discover_upstream(self, need: str) -> list[dict[str, Any]]:
        """Ask the market to look in the public MCP registry, and report what it found.

        The third leg of the pre-forge lookup. `/resources` finds the same name,
        `/search` finds the same job under different words -- both only over the
        153 resources *we* hold. Neither of them can answer "does a tool for this
        exist anywhere", and on 2026-09-17 that was the difference between an
        agent that forges what already exists and one that uses it.

        Best-effort, like the other two: `[]` means *no answer*, never *nothing
        there*. A market that is down, a registry that times out, or a feature
        turned off all return `[]`, and the forge proceeds -- the caller must not
        read a broken lookup as an empty world.
        """
        words = [w for w in re.split(r"[^a-z0-9]+", need.lower())
                 if len(w) > 2 and w not in self._LEXICAL_STOPWORDS]
        # Deduplicate while keeping order, then longest-first: a long word is
        # more likely to name the capability than a short one that every need
        # happens to contain.
        seen: list[str] = []
        for w in words:
            if w not in seen:
                seen.append(w)
        ranked = sorted(seen, key=lambda w: -len(w))[: self._DISCOVER_WORDS_AT_MOST]
        if not ranked:
            return []

        try:
            import json as _json
            import os as _os
            import urllib.request as _url
        except Exception:                                   # noqa: BLE001
            return []
        url = _os.environ.get("TOOLMARKET_URL", "http://127.0.0.1:8000")

        found: list[dict[str, Any]] = []
        for word in ranked:
            try:
                body = _json.dumps({"q": word, "limit": 8}).encode("utf-8")
                req = _url.Request(url.rstrip("/") + "/discover", data=body,
                                   headers={"Content-Type": "application/json"})
                with _url.urlopen(req, timeout=25) as resp:
                    data = _json.loads(resp.read().decode("utf-8", "replace"))
            except Exception as exc:                        # noqa: BLE001
                self._record("market_discover", {
                    "need": need, "q": word, "ok": False,
                    "error": "%s: %s" % (type(exc).__name__, exc)})
                continue
            # A market too old to have `/discover` answers 404 with a JSON body,
            # which parses cleanly and would otherwise be recorded as a
            # successful lookup that found nothing -- the exact confusion this
            # whole method exists to avoid. A response without `results` is a
            # *malformed* answer, not an empty one, and says so in the ledger.
            if not isinstance(data, dict) or "results" not in data:
                self._record("market_discover", {
                    "need": need, "q": word, "ok": False,
                    "error": "malformed /discover response (is the market too "
                             "old for this endpoint?): %s"
                             % str(data)[:160]})
                continue
            hits = [h for h in (data.get("results") or [])
                    if isinstance(h, dict) and h.get("name")]
            self._record("market_discover", {
                "need": need, "q": word, "ok": True,
                "found": data.get("found"), "inserted": data.get("inserted"),
                "hits": [h["name"] for h in hits]})
            if hits:
                found = hits
                break
        return found

    @staticmethod
    def _peer_market_spec_with_source() -> tuple[str, str]:
        """The spec, plus which of the three places it came from.

        The source is not decoration. Measured 2026-09-21: the operator's other
        machine was one `peers.json` edit away from being visible, the edit was
        made, and nothing changed -- because the *environment* value wins, and a
        value in the environment is not visible to anyone looking at the file.
        Three sources with a silent precedence order is the same failure this
        module was written to fix, one level down: a setting that is not in
        effect looks exactly like a setting that is.

        So the caller records the source, and a file that names a peer the
        environment does not is reported as ignored rather than obeyed.
        """
        raw = ForgeAgent._peer_market_spec_or_none()
        if raw is None:
            return "", "none"
        where = ("environment" if os.environ.get("AUTOFORGE_PEER_MARKETS") is not None
                 else "file" if ForgeAgent._peer_market_from_file() is not None
                 else "registry")
        return raw, where

    @staticmethod
    def _peer_market_spec_or_none() -> str | None:
        """The precedence chain, with file-vs-environment made visible.

        Returns the spec, or None when nothing is configured anywhere. When the
        environment supplies the spec, peers named only by the file are
        appended to it: the environment cannot be edited by hand in a running
        session, so ignoring a file the operator just edited would make the file
        a lie. Precedence still exists (the environment's entries win on a label
        clash) but it no longer *discards* a configured peer silently.
        """
        env_raw = os.environ.get("AUTOFORGE_PEER_MARKETS")
        file_raw = ForgeAgent._peer_market_from_file()
        if env_raw is not None:
            if not file_raw:
                return env_raw
            # An empty value is not "unset": it is the way a test, or a machine
            # that wants no peers, says "none". Falling through to the file here
            # would make the answer depend on whose machine the suite ran on --
            # the exact leak `tests/conftest.py` was written to close.
            if not env_raw.strip():
                return env_raw
            have = {e.split("=", 1)[0].strip() for e in env_raw.split(",") if e.strip()}
            extra = [e.strip() for e in file_raw.split(",")
                     if e.strip() and e.split("=", 1)[0].strip() not in have]
            return env_raw + (("," + ",".join(extra)) if extra else "")
        if file_raw is not None:
            return file_raw
        return ForgeAgent._peer_market_from_registry()

    @staticmethod
    def _peer_market_from_file() -> str | None:
        """``peers.json``, or None when there is no readable file."""
        home = (os.environ.get("AUTOFORGE_HOME")
                or os.path.join(os.path.expanduser("~"), ".autoforge"))
        try:
            with open(os.path.join(home, "peers.json"), encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:                                      # noqa: BLE001
            return None
        if isinstance(data, str):
            return data
        items = data.get("peers", data) if isinstance(data, dict) else data
        if isinstance(items, dict):
            return ",".join("%s=%s" % (k, v) for k, v in items.items())
        if isinstance(items, list):
            return ",".join(str(x) for x in items)
        return None

    @staticmethod
    def _peer_market_spec() -> str:
        """The peer spec, from the environment, a config file, or the registry.

        Measured failure, 2026-09-21: ``setx AUTOFORGE_PEER_MARKETS ...`` put the
        value in HKCU\\Environment, so a *new* shell had it -- but the agent
        already running did not, and the federation check had to tell us so. A
        setting that only takes effect at the next launch is a setting that is
        silently not in effect, which is the same shape as the bug this whole
        lookup exists to prevent.

        So the spec is read from, in order:

          1. the environment (a shell that was started after the setting),
          2. ``$AUTOFORGE_HOME/peers.json`` or ``~/.autoforge/peers.json`` --
             a file, so it can be read by a process that already started,
          3. on Windows, ``HKCU\\Environment``, which is where ``setx`` writes.

        Never discovered from the network: a LAN sweep is a scan, not a lookup.
        """
        # Present -- even empty -- is authoritative. An empty value is how a
        # test, or a machine that wants no peers, says "none"; deleting the
        # variable instead would let the lookup fall through to a peers.json or
        # the registry, and whether a test passed would then depend on whose
        # machine it ran on. That leak is not hypothetical: it is what the peer
        # config in the registry did to this very suite the first time it ran
        # after `setx`, and `tests/conftest.py` now closes it.
        got = ForgeAgent._peer_market_spec_or_none()
        return got if got is not None else ""

    @staticmethod
    def _peer_market_from_registry() -> str:
        """Where ``setx`` writes it: HKCU\\Environment.

        Read last, and behind its own function, so a test can replace this one
        call instead of depending on what the machine running it happens to
        have exported.
        """
        if os.name != "nt":
            return ""
        try:
            import winreg                                      # noqa: PLC0415
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                value, _ = winreg.QueryValueEx(key, "AUTOFORGE_PEER_MARKETS")
            return str(value).strip()
        except Exception:                                      # noqa: BLE001
            return ""

    @staticmethod
    def _peer_market_urls() -> list[tuple[str, str]]:
        """Other machines' shelves, as ``(label, base_url)``.

        A shelf on this host is not the market -- it is one node of it. On
        2026-09-21 the operator's other machine turned out to be a sibling on the
        same LAN with a shelf of its own, reachable while this one was up, and
        the pre-forge lookup could not see it: "is this already made" was being
        answered about one machine out of two. That is the same failure the
        lookup itself was built to fix, one level up.

        Configured, never discovered. A sweep of the LAN for open ports is not a
        lookup, it is a scan, and doing it on every forge is both slow and
        exactly the shape of thing an intrusion detector is right to flag. So the
        operator names them::

            AUTOFORGE_PEER_MARKETS="kos=http://192.168.1.108:8000,lab=http://10.0.0.5:8000"

        or, if the peer sits behind the node's authenticated proxy::

            AUTOFORGE_PEER_MARKETS="kos=http://192.168.1.107:8077/market|FILE:C:/path/node.token"
        """
        raw, source = ForgeAgent._peer_market_spec_with_source()
        peers: list[tuple[str, str]] = []
        for entry in raw.split(","):
            entry = entry.strip()
            if not entry:
                continue
            if "=" in entry:
                label, url = entry.split("=", 1)
            else:
                label, url = entry, entry
            url = url.strip().rstrip("/")
            if url:
                peers.append((label.strip() or url, url))
        # The default market is not a peer of itself. With TOOLMARKET_URL set to
        # another machine (which is how a node joins a shared shelf), the same
        # address is easily named in peers.json as well -- and asking one shelf
        # twice under two names is not redundancy, it is a double count: the same
        # tool is reported once as "on the shelf" and once as "on a peer", the
        # per-peer 20s budget is paid twice, and a shelf that answered confidently
        # is downgraded to unanswered the second time it is asked.
        try:
            from autoforge import market as _market

            default_base = _market.market_url().rstrip("/")
        except Exception:                                      # noqa: BLE001
            default_base = ""
        if default_base:
            peers = [(lab, u) for lab, u in peers
                     if u.split("|FILE:", 1)[0].rstrip("/") != default_base]
        return peers

    @staticmethod
    def _peer_headers(url: str) -> dict[str, str]:
        """Headers for a peer, including its token when one is named.

        A peer reached through the node proxy needs the node's bearer token, and
        a token in an env var is a token in every process's environment. The
        `|FILE:<path>` form keeps it in a file that can be chmod'd, which is the
        same reason the node itself takes it from a file.
        """
        headers = {"User-Agent": "autoforge-peer-lookup/1.0"}
        if "|FILE:" not in url:
            return headers
        _, path = url.split("|FILE:", 1)
        try:
            with open(path.strip(), encoding="utf-8") as fh:
                token = fh.read().strip()
            if token:
                headers["Authorization"] = "Bearer " + token
        except OSError:
            pass                                   # no token, or unreadable: try open
        return headers

    def _peer_lookup(self, need: str) -> list[dict[str, Any]]:
        """Ask the sibling shelves the same two questions the local one answers.

        Returns ``(hits, answered)`` where hits are
        ``{"name", "peer", "score"}``. ``answered`` is the distinction the rest
        of this lookup is built on: a peer that was *reachable* and carried
        nothing is an answer, and licenses the forge; a peer that was switched
        off is no answer, and must not. A machine going down must not look like
        a shelf that was searched -- which is exactly the confusion this whole
        class of method exists to prevent.
        """
        import json as _json
        import time as _time
        import urllib.parse as _parse
        import urllib.request as _url

        hits: list[dict[str, Any]] = []
        answered = False
        # A machine that is switched off must not charge a timeout to every
        # forge: this lookup sits on the forge path, and 8s per peer per need is
        # paid by the operator waiting. A peer that just failed is skipped for a
        # couple of minutes -- short enough that it is back the moment the peer
        # is, long enough that a dead one costs one timeout, not all of them.
        # Lazy rather than set in __init__: this class is constructed in several
        # places and a lookup must not depend on an initialiser having run.
        now = _time.time()
        dead: dict[str, float] = getattr(self, "_peer_dead_until", None) or {}
        self._peer_dead_until = dead
        for label, url in self._peer_market_urls():
            base = url.split("|FILE:", 1)[0].rstrip("/")
            if dead.get(base, 0.0) > now:
                self._record("market_peer_lookup", {
                    "need": need, "peer": label, "url": base, "ok": False,
                    "error": "skipped: failed recently"})
                continue
            headers = self._peer_headers(url)
            try:
                qs = _parse.urlencode({"q": need, "k": 5})
                # 20s, not 5. Measured on the live shelf: a *cold* hybrid
                # search with the cross-encoder rerank takes 22s (1.7s warm).
                # A five-second timeout did not fail to answer a question -- it
                # failed to *ask* one, and reported the silence as "no answer",
                # which is the one conflation this whole lookup exists to
                # prevent. A peer that is slow must be allowed to be slow.
                req = _url.Request(base + "/search?" + qs, headers=headers)
                with _url.urlopen(req, timeout=20) as resp:
                    data = _json.loads(resp.read().decode("utf-8", "replace"))
            except Exception as exc:                   # noqa: BLE001
                # An older or simpler peer may have no /search at all. Falling
                # back to /resources keeps a shelf that can only answer the
                # lexical question from being silently absent from the lookup.
                try:
                    req = _url.Request(base + "/resources", headers=headers)
                    with _url.urlopen(req, timeout=5) as resp:
                        data = _json.loads(resp.read().decode("utf-8", "replace"))
                    names = [(x.get("name"), x.get("description") or "")
                             for x in (data.get("resources") or data.get("items") or [])
                             if isinstance(x, dict)]
                    answered = True
                    want = {w for w in self._name_tokens(need) if len(w) > 2}
                    for n, d in names:
                        toks = set(self._name_tokens(n))
                        if toks & want:
                            hits.append({"name": str(n), "peer": label,
                                         "score": 0.0, "description": str(d)[:110]})
                    continue
                except Exception as exc2:              # noqa: BLE001
                    # A refusal means the peer is not there and will still not
                    # be there in a minute. A timeout means it IS there and
                    # busy, so it gets a longer rest -- otherwise a peer that is
                    # merely slow is retried every two minutes and charges 20s
                    # each time, and worse, gets reported as if it were absent.
                    refused = ("refused" in str(exc).lower()
                               or "refused" in str(exc2).lower()
                               or "getaddrinfo" in str(exc))
                    dead[base] = _time.time() + (120.0 if refused else 300.0)
                    self._record("market_peer_lookup", {
                        "need": need, "peer": label, "url": base, "ok": False,
                        "error": "%s: %s / %s: %s"
                                 % (type(exc).__name__, exc, type(exc2).__name__, exc2)})
                    continue
            results = data.get("results") if isinstance(data, dict) else data
            results = results if isinstance(results, list) else []
            conf = data.get("confidence") if isinstance(data, dict) else {}
            confident = conf.get("confident") if isinstance(conf, dict) else None
            got = []
            for item in results:
                if not isinstance(item, dict) or not item.get("name"):
                    continue
                try:
                    score = float(item.get("score") or 0.0)
                except (TypeError, ValueError):
                    score = 0.0
                got.append({"name": str(item["name"]), "peer": label,
                            "score": score,
                            "description": str(item.get("description") or "")[:110]})
            # Same discipline as the local search: a hit stands with the top
            # one. A peer whose own endpoint says it is not confident is
            # reported as having answered nothing, not as having answered no.
            if got and confident is not False:
                top = max(x["score"] for x in got)
                floor = max(0.01, 0.5 * top)
                got = [x for x in got if x["score"] >= floor][:5]
            else:
                got = []
            answered = True
            self._record("market_peer_lookup", {
                "need": need, "peer": label, "url": base, "ok": True,
                "confident": confident, "hits": [x["name"] for x in got]})
            hits.extend(got)
        return hits, answered

    def _arbitrate_forge(self, need: str) -> Any:
        """Ask the router which existing tool owns this need, and record it.

        The other half of the forge gate. `_prelookup_market` asks a *different*
        library -- the tool-market's, which is a peer's shelf -- whether this job
        is already held anywhere. This one asks the agent's *own* library, using
        the behavioural router that was built for exactly this question and then
        never called.

        Why both are needed, and neither is redundant: the market lookup can only
        see what has been synced, and it reports in prose appended to the forge
        context. A distinct improvement in prose was measured to change nothing
        -- 293 forge attempts against 120 owned tools, 8 of them replacing a
        taken name, with the pre-lookup running on 64% of post-belt forges and
        finding hits on 17 of 30. The prose leg is worth keeping and it is not
        sufficient. This leg returns a decision.

        Never raises. An arbiter that cannot answer returns "no coverage", which
        licenses the forge: the failure mode of a broken gate must be the old
        behaviour, not a library that cannot be extended.
        """
        try:
            verdict = self.arbiter.decide(need)
        except Exception as exc:                          # noqa: BLE001
            self._record("arbitration", {
                "need": need, "ok": False,
                "error": "%s: %s" % (type(exc).__name__, exc)})
            return _Unarbitrated()
        self._record("arbitration", {
            "need": need, "ok": True,
            # No "refused"/"veto": the arbiter ranks, it does not veto. The
            # duplicate is refused in the pipeline on the generated name, and
            # that is recorded there as a `name_taken` event. Keeping the old
            # keys here would put a decision on the ledger that was never made.
            "reason": verdict.reason,
            "ranked": [c.name for c in verdict.ranked[:5]],
        })
        return verdict

    def _prelookup_market(self, need: str) -> str:
        """Ask the shelf *before* the forge instead of only after it.

        `_sync_to_market` below has always checked for an existing entry -- but
        that check happens after the tool has already been built. The forge
        itself never looked. On 2026-09-15 that showed up as a rule with zero
        executions: 158 forges, not one pre-forge lookup, and a shelf that was
        almost entirely this agent's own echo. The fix is not one more
        principle -- the principle was already in the prompt and changed
        nothing -- it is a lookup on the path the forge actually takes.

        Two lookups, because one of them cannot see the case that matters:
        `/resources` for *the same name* (see `_lexical_name_hits`), `/search`
        for *the same job under different words* (see `_market_search`). Both
        are best-effort, and neither is allowed to fail the forge.

        An unreachable market returns "", and an empty string means *no
        answer*, never *nothing there*: only a lookup that came back and
        matched nothing licenses a forge. A market whose `/search` is down
        while `/resources` answers is a partial answer, and it is reported as
        partial rather than as either extreme.
        """
        # A pre-lookup is advice, and advice may not cost the forge its
        # latency. Measured 2026-11: /resources is 52 MB and /search runs an
        # LLM pass, so on a busy shelf the *pre-forge* lookup alone spent more
        # than ten seconds -- before the forge itself had started. 6s is the
        # cap on the whole leg; past it the forge runs without the advice and
        # says so, which is the only ordering in which a lookup can never turn
        # a working forge into a hung one.
        _deadline = time.monotonic() + float(__import__("os").environ.get(
            "TOOLMARKET_PRELOOKUP_BUDGET", "6"))
        shelf_size = None
        lexical_ok = False
        lexical: list[str] = []
        payload = None
        try:
            import json as _json
            import os as _os
            import urllib.request as _url
            url = _os.environ.get("TOOLMARKET_URL", "http://127.0.0.1:8000")
            req = _url.Request(url.rstrip("/") + "/resources")
            # Same deadline rule as /search: the shelf's /resources was measured
            # at 52 MB on 2026-10-23, so this read is bounded in time AND size
            # rather than trusted to finish. A socket timeout would not have
            # covered the body read.
            payload = _fetch_json_with_deadline(
                req, max(0.5, _deadline - time.monotonic()))
            lexical_ok = True
        except Exception as exc:                          # noqa: BLE001
            self._record("market_prelookup", {"need": need, "ok": False,
                                              "error": "%s: %s" % (type(exc).__name__, exc)})
        if lexical_ok:
            if isinstance(payload, list):
                items = payload
            elif isinstance(payload, dict):
                items = payload.get("items") or payload.get("resources") or []
            else:
                items = []
            if not isinstance(items, list):
                items = []
            shelf_size = len(items)
            lexical = self._lexical_name_hits(need, items)[:5]
            self._record("market_prelookup", {
                "need": need, "ok": True, "shelf_size": shelf_size,
                "hits": lexical})

        if time.monotonic() >= _deadline:
            self._record("market_prelookup", {"need": need, "ok": False,
                                              "skipped": "budget_spent"})
            return ""
        semantic = self._market_search(need)
        # Peers are asked even -- especially -- when the local shelf is dead.
        # Written the other way first, and a test with the local shelf refused
        # showed why it is wrong: the lookup returned "no answer" without ever
        # asking the peer that was up. "This host's shelf is down" and "nothing
        # exists anywhere" are different sentences; the first must not quietly
        # become the second just because of the order two lines happen to be in.
        peers, peer_answered = self._peer_lookup(need)
        if not lexical_ok and not semantic and not peers and not peer_answered:
            # Nothing came back from anywhere. No answer -- which is not an
            # answer of "nothing there", and must never license the forge.
            return ""

        # Third leg, and only when the first two agree there is nothing: the
        # shelf holds 153 resources, all of them either forged here or pushed by
        # a sibling, so "not on the shelf" and "does not exist" were the same
        # sentence -- and for anything outside this agent's own history they
        # were not. The public MCP registry holds thousands of servers and is
        # searchable server-side; `/discover` on the market asks it and registers
        # the hits here as DRAFT. Cheap when it hits, one bounded request when it
        # does not, and skipped entirely when the shelf already answered yes.
        # The MCP registry is the last resort: its entries are pointers that
        # need a package launched before they can be called, while a peer's
        # shelf holds tools that are callable *now*, on a machine the operator
        # controls. That ordering is the whole point of asking peers first.
        upstream = ([] if (lexical or semantic or peers)
                    else self._discover_upstream(need))

        labelled: list[tuple[str, list[str]]] = []
        index: dict[str, list[str]] = {}
        for name, why in ([(h["name"], "synonym") for h in semantic]
                          + [(n, "name") for n in lexical]
                          + [("%s (%s)" % (p["name"], p["peer"]), "peer")
                             for p in peers]
                          + [(u["name"], "upstream") for u in upstream]):
            if name not in index:
                index[name] = []
                labelled.append((name, index[name]))
            if why not in index[name]:
                index[name].append(why)
        rendered = ", ".join("%s (%s)" % (n, "+".join(w)) for n, w in labelled[:5])
        where = "/resources" if lexical_ok else "/resources (unreachable)"
        where += (" + /search" if semantic else
                  " + /search (no answer or no confident hit)")
        if peer_answered and not peers and not lexical and not semantic and not lexical_ok:
            # The local shelf never answered, a peer was searched and carried
            # nothing. That is a partial answer, and it is reported as partial
            # rather than as either extreme -- the forge is licensed by the peer
            # alone, and the report says the local half is missing so nobody
            # reads a one-machine answer as a whole-market one.
            return ("Tool-market pre-lookup: this host's shelf did not answer; a "
                    "peer shelf was searched and carries no entry matching this "
                    "need, so this forge is not a duplicate *there*. The local "
                    "half of the lookup is missing, not empty.")

        if peers:
            # Reported before the MCP branch on purpose: a peer shelf is another
            # machine's own tools, tested and callable, not a registry pointer.
            lines = ["Tool-market pre-lookup: nothing on this host's shelf, but a "
                     "peer machine's shelf has entries for this need:"]
            for p in peers[:5]:
                lines.append("  - %s [peer %s] %s"
                             % (p["name"], p["peer"], p.get("description") or ""))
            lines.append("Do not re-forge one of these. If one serves the need, "
                         "say which peer it is on and call it there; if none "
                         "does, say why not in the forge context, then forge.")
            return "\n".join(lines)

        if upstream:
            # Reported before the "nothing on the shelf" branch, because it is a
            # different answer: the shelf was empty and the world was not.
            lines = ["Tool-market pre-lookup: nothing on the local shelf, but the "
                     "public MCP registry has entries for this need, now "
                     "registered here as DRAFT resources:"]
            for u in upstream[:5]:
                how = ("callable over the network" if u.get("callable")
                       else "needs its package launched first -- it is a pointer, "
                            "not a callable tool")
                lines.append("  - %s [%s, %s] %s"
                             % (u["name"], u.get("state", "draft"), how,
                                (u.get("description") or "")[:110]))
            lines.append("Do not re-forge one of these blindly. If one serves the "
                         "need, say which and use it; if none does, say why not in "
                         "the forge context, then forge. A remote MCP entry is "
                         "called through the tool-market (its contract speaks "
                         "JSON-RPC to the server) and does NOT run local code.")
            return "\n".join(lines)

        if not labelled:
            if not lexical_ok:
                return ""                 # unreachable shelf is not an answer
            tail = (", and the semantic search agreed" if semantic else
                    "; /search did not answer, so an entry that does this job "
                    "under different words cannot be ruled out")
            return ("Tool-market pre-lookup: the shelf answered and carries no "
                    "entry matching this need (%s, %s entries%s) -- this forge "
                    "is not a duplicate."
                    % (where, "?" if shelf_size is None else shelf_size, tail))
        return ("Tool-market pre-lookup: the shelf already carries entries that "
                "overlap this need: %s. Do not re-forge one of these -- if one "
                "serves the need, say which and use it instead. (Looked up via "
                "%s.)" % (rendered, where))

    def _sync_to_market(self, spec: Any) -> dict[str, Any]:
        """Publish a freshly forged tool to the sibling tool-market.

        The two projects are peers, not a client and a server: autoforge makes
        tools and enforces their lifecycle locally, tool-market is the shared
        shelf other agents can read from. Nothing here is required for the
        forge to have succeeded -- the local registry is already updated and
        the tool is already callable. This is the *distribution* step, and it
        is allowed to fail.

        Returns a small dict rather than raising, and records the outcome as an
        event, because "did my tool reach the market" is a question the agent
        will ask later and must be able to answer from its own ledger instead
        of re-probing the network.
        """
        url = os.environ.get("TOOLMARKET_URL", "http://127.0.0.1:8000")

        # Make sure the shelf is actually there before pushing to it. Without
        # this, a market that is simply not running turns every sync into a
        # silent failure: the tool is forged, callable, and invisible to every
        # other agent, and the ledger says only `ok=false`. The fix is one
        # process launch, and the code that depends on the market being up is
        # the right place to do it -- a Startup shortcut covers one user on one
        # machine after a login, and nothing else.
        #
        # Best-effort by construction: `ensure_running` never raises and never
        # blocks a forge. If it cannot start the market, the POST below reports
        # the real failure, which is more informative than a launch error.
        try:
            from autoforge import market as _market

            launch_report = _market.ensure_running(url)
            if launch_report.get("action") == "started":
                self._record("market_launch", launch_report)
        except Exception:                                  # noqa: BLE001
            # A missing or broken market module must not cost the sync itself.
            pass

        payload = {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
            "code": spec.code,
            "source": spec.source or "generated",
            "generator": spec.generator or "",
            "invariances": list(spec.invariances or []),
            "effect_signature": spec.effect_signature or "",
            "tags": list(spec.tags or []),
        }
        outcome: dict[str, Any] = {"tool": spec.name, "url": url}
        try:
            import urllib.error
            import urllib.request

            base = url.rstrip("/")

            # Look before writing. The market rejects a duplicate name with 409,
            # and treating that as an error would make a re-forge of an
            # already-published tool look like a failure -- so the agent would
            # re-forge it again, and the ledger would carry a permanent error
            # for a tool that is working and published. Asking first also lets
            # the outcome distinguish "already there" from "just published",
            # which is the difference between a no-op and a distribution.
            existing = None
            try:
                # The id carries the resource *type* prefix -- `tool:<name>`,
                # not the bare name. Querying the bare name 404s, which reads
                # as "not on the market" and sends every re-forge down the POST
                # path to a 409. The prefix is part of the identity, so it is
                # built here rather than assumed away.
                with urllib.request.urlopen(
                        base + "/resources/tool:" + spec.name, timeout=8) as resp:
                    if 200 <= resp.status < 300:
                        existing = json.loads(resp.read().decode("utf-8", "replace"))
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
            except Exception:                             # noqa: BLE001
                # A market that cannot answer the lookup is not a reason to skip
                # the write: the POST below is the operation that matters, and
                # it will report its own failure if the market is truly down.
                existing = None

            if existing is not None:
                outcome["ok"] = True
                outcome["status"] = 200
                outcome["resource_id"] = existing.get("id")
                outcome["note"] = "already on the market; not re-uploaded"
                self._record("market_sync", outcome)
                self._promote_on_market(base, existing.get("id"), spec, outcome)
                return outcome

            req = urllib.request.Request(
                base + "/resources",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                body = resp.read().decode("utf-8", "replace")
                outcome["ok"] = 200 <= resp.status < 300
                outcome["status"] = resp.status
                try:
                    outcome["resource_id"] = json.loads(body).get("id")
                except (ValueError, AttributeError):
                    outcome["resource_id"] = None
        except Exception as exc:                          # noqa: BLE001
            # A market that is down, slow, or refusing is not a forge failure.
            # Recorded, not raised: the tool works either way, and the agent
            # needs to be able to tell "never published" from "published".
            outcome["ok"] = False
            outcome["error"] = f"{type(exc).__name__}: {exc}"[:200]
            # A 409 here means the lookup missed but the name is taken -- a race
            # with another agent, not a failure. Same reasoning as above.
            if "409" in outcome["error"]:
                outcome["ok"] = True
                outcome["note"] = "already on the market (raced the lookup)"
        self._record("market_sync", outcome)
        self._promote_on_market(base, outcome.get("resource_id"), spec, outcome)
        return outcome

    def _promote_on_market(self, base, resource_id, spec, outcome) -> None:
        """Move a freshly published tool off `draft` on the market.

        Publishing is not promoting. `POST /resources` puts a tool on the shelf
        in state `draft`, and nothing in this file ever moved it off -- so every
        tool this agent forged sat at `draft` forever, and the market filled up
        with 69 of them. The lifecycle machine was there the whole time
        (`toolmarket/protocol/lifecycle.py`: draft --verify--> probation --earn-->
        active); nobody called it.

        The target is chosen from what is actually known, not from optimism:

          * verification passed -> `probation`, which is what "verified, on
            trial" means. Not `active`: earning trust is a separate step and
            this code has no evidence for it.
          * verification failed -> `retired`, so a broken tool stops being
            advertised as a candidate.
          * no verification result at all -> leave it alone. A tool nobody
            checked is exactly what `draft` is for, and promoting it would be
            the same lie in the other direction.

        Best-effort and recorded, never raised: a market that refuses the
        transition must not turn a working forge into a failed one.
        """
        if not resource_id:
            return
        # The spec's own state is the authority, not a guess at a field name.
        # `ToolSpec.state` is a `ToolState` the forge already set from the
        # verification it ran, so reading it is reading the result rather than
        # re-deriving it. An earlier version of this method looked for
        # `spec.verified`, which does not exist -- so every tool took the
        # "no verification result" branch and nothing was ever promoted, which
        # is exactly the bug this method was written to fix.
        state = getattr(spec, "state", None)
        name = getattr(state, "value", None) or (str(state) if state else "")
        name = name.lower()
        if name in ("probation", "active"):
            target = "probation"
        elif name in ("quarantined", "retired"):
            target = "retired"
        else:
            # Still `draft`: the forge did not verify it, so the market should
            # not be told it was. Leaving it alone is the honest move.
            outcome["promotion"] = "skipped: spec state is %r" % (name or "unknown")
            return
        try:
            import urllib.error
            import urllib.request

            req = urllib.request.Request(
                base + "/resources/" + str(resource_id) + "/transition",
                data=json.dumps({"to": target,
                                 "reason": "autoforge forge state: " + name}
                                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                body = resp.read().decode("utf-8", "replace")
                state = None
                try:
                    state = json.loads(body).get("state")
                except (ValueError, AttributeError):
                    pass
                outcome["promotion"] = "%s -> %s" % (target, state or "?")
        except Exception as exc:                          # noqa: BLE001
            outcome["promotion"] = "failed: %s: %s" % (type(exc).__name__, exc)

    def _tool_forge(self) -> None:
        def forge_tool(need: str) -> str:
            if not self.policy.may_forge_tools:
                return "Denied by autonomy policy: may_forge_tools is off."
            # One interruption, one re-ask -- and the re-ask is answered, not
            # repeated. When the operator's line lands inside a forge, the round
            # is abandoned mid-flight; the model reads an abandoned call as a
            # call that failed, and its very next act was this same tool with
            # this same need. That is the "it did the same thing twice" in the
            # transcript. The mark is consumed by the refusal it earns, so a
            # model that answers the operator is not blocked from the work --
            # only from doing it again with the person still waiting.
            key = " ".join(need.lower().split())
            if key in self._interrupted_needs:
                self._interrupted_needs.discard(key)
                return (
                    "You were stopped in the middle of exactly this forge and "
                    "have not answered the operator yet. Do not start it again "
                    "unchanged: read what they said and act on that, or reply "
                    "to them in plain text if they asked for nothing."
                )
            # Budget check before the forge, not after. Every tool's schema rides
            # in the prompt on every turn, so a forge is not a free act: it is a
            # permanent per-turn cost. Without this the library only grows, and
            # the growth is invisible until the prompt is mostly tool
            # descriptions.
            #
            # The warning rides *into* the forge as context rather than being
            # returned as a refusal. That is what the sentence above always
            # claimed, and what `_tool_budget_report`'s own docstring says it is
            # for: "the right response to an over-budget library is not to refuse
            # the work -- the need may be real and urgent -- but to make the agent
            # name what it is trading away." The code did the opposite: `if over:
            # return over` made it a wall. And because the report counted the
            # builtin baseline, it read "over budget" on every call, so a machine
            # with the full tool set could never forge anything at all --
            # including the one probe it needed to see that machine's processes.
            # Settled 2026-09-15.
            over = self._tool_budget_report()
            # Arbitration first, because it is the only half of this gate that
            # can refuse. It is the call site `BehaviourRouter` never had: the
            # router could rank the library for a need and nothing ever asked
            # it to. The numbers behind making it binding are in the arbiter's
            # docstring -- 8 accepted forges silently replacing a taken name,
            # `chrome_cdp_drive` at version 3, and the right existing tool
            # sitting at median rank 64 of 120 in the list the forge was handed.
            # No `if verdict.refused` branch: the arbiter's veto was removed
            # after the ledger refuted it (7/8 duplicates caught, 95/109
            # legitimate forges blocked -- see `route/arbiter.py`). The
            # duplicate is now refused exactly and cheaply in the pipeline, on
            # the generated name, before verification. What remains here is the
            # ranking, which is the half the measurement supported.
            verdict = self._arbitrate_forge(need)
            if verdict.context_block():
                over = ((over + "\n\n" + verdict.context_block()) if over
                        else verdict.context_block())
            # Look on the shelf *before* building, not only after. The rule
            # "check the market before forging" sat in this agent's prompt for
            # a day with zero executions -- 158 forges, no pre-forge lookup --
            # because it was written as a principle and never as a call site.
            # A principle is not a gate. This is the call site.
            # A pre-lookup is advice, and advice may not cost the forge its
            # whole round. Measured 2026-11: /resources is 52 MB and /search
            # runs an LLM pass, so on a busy shelf this leg alone ran past ten
            # seconds and the forge it was meant to help never started. It now
            # runs in its own thread under the same deadline the lookup itself
            # enforces, so a shelf that ignores its own budget cannot hold the
            # forge either. A prelookup that misses is a forge without advice,
            # never a forge that does not happen.
            shelf = ""
            _advice = _threading.Thread(
                target=lambda: _advice_box.__setitem__(0, self._prelookup_market(need)),
                daemon=True)
            _advice_box = [""]
            try:
                _advice.start()
                _advice.join(float(__import__("os").environ.get(
                    "TOOLMARKET_PRELOOKUP_BUDGET", "6")) + 1.5)
                shelf = _advice_box[0] if not _advice.is_alive() else ""
                if not shelf and _advice.is_alive():
                    self._record("market_prelookup",
                                 {"need": need, "ok": False, "skipped": "prelookup_overrun"})
            except Exception as _exc:                     # noqa: BLE001
                self._record("market_prelookup",
                             {"need": need, "ok": False, "error": str(_exc)})
            if shelf:
                over = (over + "\n\n" + shelf) if over else shelf
            # `replace` is left at the pipeline default (False): a forge is not
            # a deliberate replacement, and a candidate whose name is already
            # taken is refused rather than silently overwriting it. Stated here
            # as a comment rather than an argument, so a test double that models
            # only the forge path still satisfies the protocol.
            res = self.pipeline.forge(
                need, context=over,
                # Only a real /stop may kill a forge. A question typed
                # while it runs used to arrive here as an abort and threw the
                # whole round away -- see `_operator_said_something`.
                should_abort=self._operator_wants_the_floor,
            )
            # The claim verdict travels with the forge event, so "this tool
            # measures something" is answerable from the ledger rather than by
            # re-running the gate. Put on the event rather than inside the
            # report because the event is what my_history reads back, and a
            # sealed tool whose only record of the gate is inside a nested
            # report is a fact nothing downstream can find.
            claim = (self.verifier.claim_report.to_dict()
                     if getattr(self.verifier, "claim_report", None) else None)
            self._record("forge", {"need": need, "ok": res.ok, "claim": claim})
            if res.aborted:
                self._interrupted_needs.add(" ".join(need.lower().split()))
                # Deliberately not "the forge failed". Nothing was judged, so
                # the model must not conclude the need is unservable and go on
                # to forge something worse to compensate.
                return (
                    "Stopped at the operator's request before this tool was "
                    "verified. Nothing was registered and nothing was ruled "
                    "out — read their message and continue from there: "
                    "answer them, or change the need to match what they asked "
                    "for. Do not call forge_tool again with this same need "
                    "unchanged."
                )
            if not res.ok:
                if getattr(res, "replace_conflict", ""):
                    # The tool verified. It was refused a name. Saying "could not
                    # forge a working tool" here would be false and would send
                    # the model looking for a different capability, when the
                    # library already holds this one.
                    return (
                        "Not forged: %s The candidate passed verification, so the "
                        "capability exists -- it just may not take a name this "
                        "library already uses. Either evolve that tool, or forge "
                        "again with a need that names what is different about this "
                        "one. This refusal is on the ledger." % res.replace_conflict)
                return f"Could not forge a working tool for: {need} ({res.rounds} rounds)."
            # Persist, or the tool dies with the process: the agent would then
            # "remember" nothing it made and re-forge it every session. Mirrors
            # what evolve_tool already does for the tools it replaces.
            if self.store:
                try:
                    self.store.save_tool(res.spec)
                except ValueError as exc:
                    # The shelf refused the write because a peer session holds
                    # that name. Say so; a traceback here would read as "the
                    # forge failed" when the tool was built, verified and is in
                    # memory -- only the row was not taken.
                    return (f"Forged {res.spec.name!r} but did not save it: {exc}")
            # Push to the sibling tool-market, so a tool this agent made is
            # visible to anything else that speaks the same protocol. This is
            # deliberately *after* the local save and deliberately unable to
            # fail the forge: the market is a peer, not a dependency, and a
            # forge that rolled back because a sibling process was down would
            # make the agent's own capability hostage to someone else's uptime.
            self._sync_to_market(res.spec)
            return f"Forged {res.spec.name!r} [{res.spec.state.value}]: {res.spec.description}"

        self._add(ToolSpec(
            name="forge_tool",
            description=(
                "Forge a new tool for a recurring need you cannot currently "
                "serve. The Python you write runs as a real subprocess on THIS "
                "host — full filesystem and outbound network — and is then "
                "verified and kept as a named tool. For a one-off — read a "
                "file, run a command, work out a number — call run_python "
                "instead: the same subprocess without the wait, which is why "
                "no separate read_file or run_shell tool is needed for either."
            ),
            parameters={"type": "object", "properties": {
                "need": {"type": "string", "description": "one-line description of the need"},
            }, "required": ["need"]},
            fn=forge_tool, source="builtin", tags=["meta"],
        ))

    def _tool_evolve(self) -> None:
        def evolve_tool(name: str, failure_report: str = "") -> str:
            if not self.policy.may_forge_tools:
                return "Denied by autonomy policy: may_forge_tools is off."
            spec = self.registry.get(name)
            if spec is None:
                return f"No tool named {name!r}."
            if self.evolution is None:
                return "Evolution is disabled."
            report = failure_report or spec.verification.get("failed_detail", "underperforming")
            baseline = self._baseline_for(spec)
            result = self.evolution.evolve(spec, report, baseline=baseline, context="internal")
            self._record("evolve", {
                "tool": name, "improved": result.improved,
                "vetoed": [m.generated.name for m in result.mutants if not m.admissible],
            })
            if not result.improved:
                vetoed = sum(1 for m in result.mutants if not m.admissible)
                tail = f" {vetoed} vetoed by the validity gate." if vetoed else ""
                return (f"Evolved {name!r}: no admissible mutant beat the original "
                        f"({len(result.mutants)} tried).{tail}")
            best = result.best_mutant.generated
            new_spec = ToolSpec(
                name=best.name, description=best.description,
                parameters=best.parameters, fn=spec.fn, runner=spec.runner,
                code=best.code, source="evolved", probes=best.probes,
                effect_signature=best.effect_signature, tags=best.tags,
                state=ToolState.ACTIVE,
            )
            self.registry.register(new_spec, replace=True)
            # The baseline ratchets forward: probes the winner added become
            # permanent obligations, and nothing already in it can be dropped.
            self._freeze_baseline(baseline.extended_with(new_spec))
            if self.store:
                self.store.archive_version(name, spec.code, spec.verification)
                try:
                    self.store.save_tool(new_spec, allow_overwrite=True)
                except ValueError as exc:
                    # Evolve is the deliberate replacement path -- it has already
                    # judged the old and new versions -- so it overrides the
                    # peer-write backstop. It still reports a live-lane refusal
                    # rather than pretending the row was written.
                    return (f"Evolved {name!r} in memory but did not save it: {exc}")
            return f"Evolved {name!r}: new version active (fitness {result.best_mutant.fitness:.2f})."

        self._add(ToolSpec(
            name="evolve_tool",
            description="Breed a better version of a tool that underperforms or fails.",
            parameters={"type": "object", "properties": {
                "name": {"type": "string"},
                "failure_report": {"type": "string", "description": "what went wrong (optional)"},
            }, "required": ["name"]},
            fn=evolve_tool, source="builtin", tags=["meta"],
        ))

    def _tool_spawn(self) -> None:
        def spawn_agent(task: str, isolated: bool = False, role: str = "",
                        timeout_seconds: float = 0, context: str = "") -> str:
            if not self.policy.may_spawn_agents:
                return "Denied by autonomy policy: may_spawn_agents is off."
            mode = ShareMode.ISOLATED if isolated else ShareMode.SHARED

            # A role name resolves against the topology the agent designed, so
            # the team it drew is the team it gets to run. Refusing an unknown
            # role beats silently ignoring it: a whitelist that quietly does
            # nothing is the failure this replaced.
            #
            # Resolution falls back to the role vocabulary itself, because a role
            # is a thing this framework knows how to be, not only a thing the
            # designer happened to draw. Without that fallback CRITIC, GATE and
            # FORGE would be unreachable until `design_team` had run and guessed
            # to include them — the designer deciding whether the runtime has
            # critics, which is backwards.
            allowed: list[str] = []
            brief = ""
            role_name = role
            if role:
                nodes = list(getattr(self.topology, "nodes", []) or [])
                node = next((n for n in nodes if n.id == role), None)
                if node is None:
                    node = next((n for n in nodes
                                 if str(getattr(n.role, "value", n.role)) == role), None)
                if node is not None:
                    allowed = list(node.tools_whitelist or [])
                    role_name = str(getattr(node.role, "value", node.role))
                    # The node's brief is the role's plus the designer's own
                    # hint. The ceiling is not passed: Spawner derives it from
                    # the role, so it holds for every caller of `spawn`, not just
                    # this one.
                    brief = brief_for_node(node)
                else:
                    try:
                        known = RoleType(role)
                    except ValueError:
                        have = ", ".join(n.id for n in nodes) or "none"
                        roles = ", ".join(r.value for r in RoleType)
                        return (
                            f"No node named {role!r} in the current topology "
                            f"(have: {have}), and it is not a role either "
                            f"(known roles: {roles}). Call design_team first, or "
                            f"spawn without a role to leave the child unrestricted."
                        )
                    role_name = known.value
                    brief = role_brief(known)

            rec = self.spawner.spawn(task, mode=mode, restrict_to=allowed,
                                     role=role_name, brief=brief,
                                     timeout_seconds=timeout_seconds or None,
                                     context=context)
            self._record("spawn", rec.to_dict())
            if rec.error:
                return f"Child failed: {rec.error}"

            bits = [f"Child {rec.child_id} {rec.state} in {rec.finished - rec.started:.1f}s."]
            if rec.timed_out:
                bits.append(f"It ran past its {rec.timeout_seconds:.0f}s budget, so "
                            f"its answer is partial and the state says so.")
            if role:
                scope = ", ".join(allowed) if allowed else "unrestricted by name"
                bits.append(f"Ran as '{role_name}', scoped to: {scope}.")
            if rec.refusals:
                reached = ", ".join(sorted(set(rec.refusals)))
                bits.append(f"Reached past its role and was refused: {reached}.")
            if rec.tools_forged:
                bits.append(f"tools_forged={rec.tools_forged}.")
            bits.append(rec.result[:500])
            return " ".join(bits)

        self._add(ToolSpec(
            name="spawn_agent",
            description=(
                "Create a child agent to handle a subtask independently. Name a "
                "`role` to run it as one of the nodes you designed: it can then "
                "see and call only that node's whitelisted tools."
            ),
            parameters={"type": "object", "properties": {
                "task": {"type": "string"},
                "isolated": {"type": "boolean", "description": "give it its own tool library"},
                "role": {"type": "string",
                         "description": "a node id (or role name) from the current "
                                        "topology; restricts the child to that node's "
                                        "tools_whitelist (omit for unrestricted)"},
                "timeout_seconds": {"type": "number",
                                    "description": "wall-clock budget; a child that "
                                                   "overruns it is recorded INTERRUPTED "
                                                   "rather than returned as a success"},
                "context": {"type": "string",
                            "description": "task facts the child needs that its role "
                                           "cannot imply (paths, ids, what was tried)"},
            }, "required": ["task"]},
            fn=spawn_agent, source="builtin", tags=["meta"],
        ))

    def _tool_design_team(self) -> None:
        def design_team(task: str, max_agents: int = 4, failure_report: str = "") -> str:
            if not self.policy.may_design_topology:
                return "Denied by autonomy policy: may_design_topology is off."
            try:
                budget = max(1, int(max_agents))
            except (TypeError, ValueError):
                return f"max_agents must be an integer, got {max_agents!r}"

            previous = self.topology
            # A pristine default (one bare node, no edges, no rationale) is not
            # a real design — seed from scratch rather than "mutating" nothing.
            seed = previous if previous.edges or previous.rationale else None

            designed = self.topology_designer.design(
                task,
                current_topology=seed,
                failure_report=failure_report,
                max_agents=budget,
            )

            degraded = len(designed.nodes) == 1 and designed.nodes[0].id == "main"
            self.topology = designed
            self._record("design_team", {
                "task": task[:200],
                "agents": len(designed.nodes),
                "edges": len(designed.edges),
                "degraded": degraded,
            })
            if self.store:
                self.store.log_event("topology", designed.to_dict())
                self.store.save_topology(designed, task)

            if degraded:
                return ("Team design could not be parsed; kept a single-agent "
                        "topology so the task can still run.")

            roles = ", ".join(f"{n.id}:{n.role.value}" for n in designed.nodes)
            overshoot = f" (over the {budget}-agent budget)" if len(designed.nodes) > budget else ""
            channels = ", ".join(
                f"{e.source}->{e.target}({e.channel})" for e in designed.edges
            ) or "none"
            out = [
                f"Designed a {len(designed.nodes)}-agent team{overshoot}: {roles}",
                f"  channels: {channels}",
            ]
            if designed.rationale:
                out.append(f"  rationale: {designed.rationale[:200]}")
            return "\n".join(out)

        self._add(ToolSpec(
            name="design_team",
            description=(
                "Design the multi-agent topology (roles, channels, team size) that "
                "fits a task, instead of running everything in one loop."
            ),
            parameters={"type": "object", "properties": {
                "task": {"type": "string", "description": "the task the team must handle"},
                "max_agents": {"type": "integer",
                               "description": "team-size budget (default 4)"},
                "failure_report": {"type": "string",
                                   "description": "why the current team failed (optional)"},
            }, "required": ["task"]},
            fn=design_team, source="builtin", tags=["meta"],
        ))

    def _tool_amend(self) -> None:
        def amend_self(target: str, new_value: Any, rationale: str) -> str:
            # Each target names the ONE freedom that governs it. Reading the
            # gate off a single global flag is how a policy field ends up
            # obeying the wrong switch: forge config used to be checked
            # against may_modify_own_prompt, so turning off
            # may_modify_forge_config alone left the door open.
            gate = _AMEND_TARGETS.get(target)
            if gate is None:
                known = ", ".join(sorted(_AMEND_TARGETS))
                return f"Unknown target {target!r}. Known targets: {known}."

            freedom = gate["freedom"]
            if not getattr(self.policy, freedom):
                return f"Denied by autonomy policy: {freedom} is off."

            if target == "forge_max_rounds":
                try:
                    val = int(new_value)
                except (TypeError, ValueError):
                    return f"forge_max_rounds must be an integer, got {new_value!r}"
                if val < 1:
                    return "forge_max_rounds must be >= 1."
                if not self.policy.unbounded_forge_rounds and val > FORGE_ROUND_CEILING:
                    return (
                        f"Denied by autonomy policy: unbounded_forge_rounds is off, "
                        f"so max_rounds is capped at {FORGE_ROUND_CEILING} (asked for {val})."
                    )
                a = self.selfmod.amend(
                    self, "forge_max_rounds", val, rationale,
                    attr="max_rounds", nested=("forge_config",),
                )
                if a.accepted:
                    self.pipeline.config.max_rounds = val

            elif target == "system_prompt":
                new_prompt = str(new_value)
                a = self.selfmod.amend(self, "system_prompt", new_prompt, rationale)
                # ...and file the new text as a measurable variant, before the
                # amendment is even accepted. A prompt change that is argued for
                # but never scored is how every change so far was justified: the
                # rationale was the evidence. Recording the text here costs one
                # small write and makes `prompt_lab` able to say, later, whether
                # it was an improvement or just a different opinion -- which is
                # the difference between amending a prompt and believing in one.
                # Failure to record must never block the amendment itself.
                if a.accepted:
                    # Named by the text's own digest, so amending back to a
                    # prompt that was already measured is the same variant and
                    # its old scores still apply -- reverting is a real move and
                    # it should not look like a new, unmeasured one.
                    try:
                        from . import promptlab

                        name = "prompt-" + promptlab._digest(new_prompt)
                        was = promptlab._digest(str(a.before))
                        promptlab.save(name, new_prompt, note=rationale[:200],
                                       parent=f"prompt-{was}" if was != name else "")
                    except Exception:                  # noqa: BLE001 - never block
                        pass

            elif target == "routing_weights":
                parsed, err = _coerce_weights(new_value, self.router.weights)
                if err:
                    return err
                a = self.selfmod.amend(
                    self, "routing_weights", parsed, rationale,
                    attr="weights", nested=("router",),
                )

            else:                                        # pragma: no cover - guard
                return f"Unknown target {target!r}."

            self._sync_amendment(a)
            if not a.accepted:
                return f"Amendment rejected: {a.rejected_reason}"
            return f"Amended {target}: {a.diff_summary()}"

        self._add(ToolSpec(
            name="amend_self",
            description=(
                "Change your own system prompt, forge config, or routing weights. "
                "Requires a rationale. Each target is governed by one freedom in "
                "the autonomy policy."
            ),
            parameters={"type": "object", "properties": {
                "target": {
                    "type": "string",
                    "description": "system_prompt | forge_max_rounds | routing_weights",
                },
                "new_value": {
                    "type": "string",
                    "description": (
                        "the new value; routing_weights takes a JSON object such as "
                        '{"trust": 0.1, "text": 0.8}'
                    ),
                },
                "rationale": {"type": "string", "description": "WHY you are changing yourself"},
            }, "required": ["target", "new_value", "rationale"]},
            fn=amend_self, source="builtin", tags=["meta"],
        ))

        def prompt_lab(action: str = "report", variant: str = "", score: float = 0.0,
                       text: str = "", note: str = "", other: str = "",
                       higher_is_better: bool = True) -> str:
            """Score prompt variants and compare two by name.

            This exists because every prompt change so far was argued rather
            than measured: `amend_self` demanded a rationale and got one, and
            "it reads better" is a rationale. It is not evidence. The two
            upstreams that think about this seriously -- MetaGPT's AFlow/SPO
            line and Claude's cache-token accounting -- both start from the same
            premise, which is that the effect of an edit is a number.

            It does not search for a prompt. It makes a comparison *statable*:
            two named variants, the scores their runs produced, and a verdict
            that refuses when the evidence does not support one.
            """
            from . import promptlab

            if action == "report":
                return promptlab.report()
            if action == "save":
                if not variant or not text:
                    return "save needs both variant and text"
                try:
                    rec = promptlab.save(variant, text, note=note)
                except ValueError as exc:
                    return str(exc)
                return (f"saved variant {rec['name']} ({rec['digest']}, "
                        f"{rec['chars']} chars)")
            if action == "score":
                if not variant:
                    return "score needs a variant name"
                try:
                    promptlab.record(variant, score, note=note)
                except ValueError as exc:
                    return str(exc)
                s = promptlab.stats(variant)
                return f"scored {variant}: {s.summary()}"
            if action == "compare":
                if not variant or not other:
                    return "compare needs both variant and other"
                result = promptlab.compare(variant, other,
                                           higher_is_better=higher_is_better)
                lines = [f"{result['verdict'].upper()} -- {result['reason']}",
                         f"  {result['a']}", f"  {result['b']}"]
                return "\n".join(lines)
            if action == "current":
                # Snapshot the prompt the next model call will actually see, so
                # it can be scored at all. The rendered prompt is not the stored
                # one -- it carries the live mission block, the host probe and
                # the budget lines -- and measuring something other than what
                # runs would be the same mistake in a new place.
                try:
                    live = self._effective_prompt()
                except Exception as exc:               # noqa: BLE001
                    return f"cannot render the live prompt: {exc}"
                name = variant or ("prompt-" + promptlab._digest(live))
                try:
                    rec = promptlab.save(name, live, note=note or "snapshot")
                except ValueError as exc:
                    return str(exc)
                return (f"saved the live prompt as {rec['name']} "
                        f"({rec['chars']} chars)")
            return (f"unknown action {action!r}; use report | save | score | "
                    f"compare | current")

        self._add(ToolSpec(
            name="prompt_lab",
            description=(
                "Measure a change to your own prompt instead of arguing for it: "
                "save named variants, attach scores to them, and get a verdict "
                "that refuses when two samples or a wide spread do not support "
                "one. Actions: report (every variant and its scores), save, "
                "score, compare (two variants), current (snapshot the prompt the "
                "next model call will see)."
            ),
            parameters={"type": "object", "properties": {
                "action": {"type": "string",
                           "description": "report | save | score | compare | current"},
                "variant": {"type": "string", "description": "variant name"},
                "other": {"type": "string",
                          "description": "the variant to compare against"},
                "text": {"type": "string", "description": "the prompt text, for save"},
                "score": {"type": "number", "description": "the score, for score"},
                "note": {"type": "string", "description": "why / what was run"},
                "higher_is_better": {"type": "boolean",
                                     "description": "default true; false for a cost"},
            }, "required": ["action"]},
            fn=prompt_lab, source="builtin",
            effect_signature="local_write",
            tags=["meta", "self-modification", "measurement"],
        ))

    def _tool_source(self) -> None:
        def import_package(path: str = "") -> str:
            return self._import_package(path)

        self._add(ToolSpec(
            name="import_package",
            description=(
                "Reload your own source into the process you are already running "
                "in, so an edit to your code takes effect without a restart. "
                "Edits must already be on disk. The code is staged and tested in "
                "a copy outside the repository first, and any failure leaves you "
                "running exactly as you were."
            ),
            parameters={"type": "object", "properties": {
                "path": {
                    "type": "string",
                    "description": ("repository that contains the autoforge package; "
                                    "empty = the tree this agent was imported from"),
                },
            }, "required": []},
            fn=import_package, source="builtin", tags=["meta", "self-modification"],
        ))

    def _tool_autonomy(self) -> None:
        def set_autonomy(freedom: str, enabled: bool, rationale: str = "") -> str:
            if not hasattr(self.policy, freedom):
                return f"No such freedom {freedom!r}."
            a = self.selfmod.amend(
                self, f"policy.{freedom}", enabled, rationale or "policy change",
                attr=freedom, nested=("policy",),
            )
            self._sync_amendment(a)
            if not a.accepted:
                return f"Rejected: {a.rejected_reason}"

            # Flipping unlimited_turns back on has to actually release the
            # ceiling __post_init__ installed, or "off" would be a one-way
            # latch. Flipping it off re-installs it.
            if freedom == "unlimited_turns":
                if not enabled:
                    self.max_turns = SUPERVISED_TURN_CAP
                elif self.max_turns == SUPERVISED_TURN_CAP:
                    self.max_turns = None

            note = ""
            if freedom in self.policy.unenforced:
                note = (
                    f"  WARNING: {freedom} is not enforced anywhere — the sandbox "
                    "does not consult the policy (DESIGN.md §2.5). This change "
                    "changes what I claim, not what I can reach."
                )
            elif (freedom in self.policy.CONFIRM_REQUIRED
                  and not getattr(self.policy, freedom, True)):
                note = (
                    f"  This one is enforced as a question: {freedom} is off, so "
                    "any tool whose declared scope needs it stops and asks before "
                    "running, and does not run when there is nobody to ask. "
                    "Watch it close at the next tool call."
                )
            return (
                f"{freedom} = {enabled}. Denied now: {self.policy.denied or 'nothing'}"
                f"{note}"
            )

        self._add(ToolSpec(
            name="set_autonomy",
            description="Change your own permissions (any field of the autonomy policy).",
            parameters={"type": "object", "properties": {
                "freedom": {"type": "string", "description": "policy field name"},
                "enabled": {"type": "boolean"},
                "rationale": {"type": "string"},
            }, "required": ["freedom", "enabled"]},
            fn=set_autonomy, source="builtin", tags=["meta"],
        ))

    def _tool_list(self) -> None:
        def list_tools() -> str:
            rep = self.registry.report()
            if not rep["tools"]:
                return "No tools yet."
            lines = []
            for s in rep["tools"]:
                spec = self.registry.get(s["name"])
                badge = claim_badge(spec)
                lines.append(
                    f"  {s['name']} [{s['state']}]"
                    + (f" {badge}" if badge else "")
                    + f" sr={s['stats']['success_rate']} "
                    f"calls={s['stats']['calls']} — {s['description'][:60]}")
            return f"Tools ({rep['total']}, states {rep['by_state']}):\n" + "\n".join(lines)

        self._add(ToolSpec(
            name="list_tools",
            description="List your tools with their lifecycle state and health.",
            parameters={"type": "object", "properties": {}},
            fn=list_tools, source="builtin", tags=["meta"],
        ))

    def _tool_describe(self) -> None:
        """The way back from a cold tool's name to its full schema.

        The exposure split demotes a tool that has not been called in a week to
        one line: name, arguments, a short description. That is enough to
        recognise it and enough to call it -- but not enough to know the shape
        of a nested parameter, and the failure mode of a guessed argument list
        is a call that fails for a reason that looks like the tool's fault.

        So the demotion ships with the way back, in the same prompt sentence
        that announces it. A capability that is one call away and says so is
        not the same thing as one the model has to discover it is missing.
        """
        def describe_tool(name: str) -> str:
            spec = self.registry.get(name)
            if spec is None:
                # Not "no such tool": a miss is usually a near miss, and on a
                # library of 200 the useful answer is the three names closest
                # to what was asked for.
                names = self.registry.names()
                low = name.lower()
                near = [n for n in names if low in n.lower() or n.lower() in low][:5]
                hint = (" Closest names: " + ", ".join(near)) if near else ""
                return f"No tool named {name!r}.{hint}"
            hot, _, _ = self.registry.exposure()
            carried = any(
                (s.get("function") or s).get("name") == name for s in hot)
            schema = json.dumps(spec.schema, ensure_ascii=False, indent=2)
            head = ("Already carried in full in every request this turn."
                    if carried else
                    "This one was demoted to a name on the list, so the schema"
                    " below is what the request does not carry.")
            claim = claim_record(spec)
            return (f"{spec.name} [{spec.state.value}] from {spec.source or '?'}"
                    f"\n{head}\n\n{schema}"
                    + (f"\n\n{claim}" if claim else ""))

        self._add(ToolSpec(
            name="describe_tool",
            description=("Full parameter schema for one tool by name. The tools "
                         "list carries the rest as one line each; call this "
                         "before calling one whose arguments you are not sure of."),
            parameters={"type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"]},
            fn=describe_tool, source="builtin", tags=["meta"],
        ))

    def _tool_evaluate(self) -> None:
        def evaluate_tool(name: str) -> str:
            spec = self.registry.get(name)
            if spec is None:
                return f"No tool named {name!r}."
            # The tool's own declared sample travels with it when it was forged
            # with one; without it the battery invents arguments, and a claim
            # gate run on invented arguments is a verdict nobody earned. Passing
            # it here is what makes re-evaluating an *existing* tool honest.
            sample = dict(getattr(spec, "sample_call", None) or {}) or None
            report = self.verifier.verify(spec, sample)
            self._record("evaluate", {"tool": name, "passed": report.passed,
                                      "claim": (self.verifier.claim_report.to_dict()
                                                if self.verifier.claim_report else None)})
            lines = [f"  [{'PASS' if c.passed else 'FAIL'}] {c.name}: {c.detail}"
                     for c in report.checks]
            # The claim gate's findings are the ones a reader has to act on, so
            # they are printed rather than summarised -- "claim: 6/6" says
            # nothing about which control moved and which did not.
            claim = self.verifier.claim_report
            if claim is not None:
                for finding in claim.findings:
                    flag = "  " if finding.ok else "! "
                    lines.append(f"  {flag}claim/{finding.name}: {finding.detail}")
            return f"{report.summary()}\n" + "\n".join(lines)

        self._add(ToolSpec(
            name="evaluate_tool",
            description=("Run the full verification battery (execution, robustness, adversarial, "
                         "trigger, negative, and the claim gate: is the returned number a fact "
                         "about the world or about the data it was handed) on a tool."),
            parameters={"type": "object", "properties": {"name": {"type": "string"}},
                        "required": ["name"]},
            fn=evaluate_tool, source="builtin", tags=["meta"],
        ))

    def _tool_gaps(self) -> None:
        def find_gaps() -> str:
            if self.metacog is None:
                return "Meta-cognition is disabled. Enable with enable_meta_cognition=True."
            rep = self.metacog.analyse()
            if not rep.proposals:
                return "No capability gaps identified right now."
            lines = [f"  - {p.need} (forged={rep.forged})" for p in rep.proposals]
            return f"Found {rep.gaps_found} gaps; forged {rep.forged}:\n" + "\n".join(lines)

        self._add(ToolSpec(
            name="find_gaps",
            description="Proactively analyse your library and fill missing capabilities.",
            parameters={"type": "object", "properties": {}},
            fn=find_gaps, source="builtin", tags=["meta"],
        ))

    def _tool_retire(self) -> None:
        def retire_tool(name: str, rationale: str) -> str:
            """Deliberately take a tool out of service.

            Distinct from quarantine, which is the automatic safety valve and
            stays on regardless of policy. Retiring is a judgement call, so it
            is the one gated by may_retire_tools.
            """
            if not self.policy.may_retire_tools:
                return "Denied by autonomy policy: may_retire_tools is off."
            if not rationale or not rationale.strip():
                return "A rationale is required to retire a tool."
            spec = self.registry.get(name)
            if spec is None:
                return f"No tool named {name!r}."
            if spec.source == "builtin":
                return (
                    f"Refusing to retire {name!r}: it is a builtin meta-tool. "
                    "Disable it with set_autonomy instead."
                )
            if spec.state == ToolState.RETIRED:
                return f"{name!r} is already retired."
            self.registry.retire(name)
            self._record("retire", {"tool": name, "rationale": rationale})
            return f"Retired {name!r}. Rationale recorded: {rationale}"

        self._add(ToolSpec(
            name="retire_tool",
            description=(
                "Retire a tool you judge harmful or superseded. Requires a "
                "rationale. Builtin meta-tools cannot be retired, only disabled."
            ),
            parameters={"type": "object", "properties": {
                "name": {"type": "string"},
                "rationale": {"type": "string", "description": "WHY it should go"},
            }, "required": ["name", "rationale"]},
            fn=retire_tool, source="builtin", tags=["meta"],
        ))

    def _tool_capabilities(self) -> None:
        def my_capabilities(probe: bool = False) -> str:
            """Report what this agent can actually reach — not what it declares.

            The reach half comes from `sandbox.reach()`, so it describes the
            object that actually runs the code rather than a paragraph that can
            drift away from it. An agent that reasons about its reach from its
            tool list gets it wrong; this asks the thing that knows.

            The policy half separates freedoms that are enforced from freedoms
            that are only declared (DESIGN.md §2.5) — saying which is which
            beats a policy that reads like a cage and behaves like a comment.
            """
            if not self.policy.expose_policy_to_self:
                return "Denied by autonomy policy: expose_policy_to_self is off."

            rows = self.policy.enforcement_table()
            enforced = [r for r in rows if r["enforced"] == "enforced"]
            partial = [r for r in rows if r["enforced"] == "partial"]
            confirm = [r for r in rows if r["enforced"] == "confirm"]
            inert = [r for r in rows if r["enforced"] == "declared-only"]

            reach = self.sandbox.reach(probe=probe)
            lines = [
                "What I can actually do:",
                "",
                f"  Reach: forge_tool runs generated Python on {reach['host']}.",
                f"         filesystem — {reach['filesystem']}",
                f"         network    — {reach['network']}",
                f"         bounds     — {reach['cwd']}; {reach['env']}; "
                f"{reach['timeout_s']}s timeout",
                "         The autonomy policy does NOT gate this, by design, so",
                "         capability is never capped. A forged tool is shell",
                "         access with a timeout: to read a file or run a command,",
                "         forge the tool. 'I have no file tools' is false.",
            ]
            probe_result = reach.get("probe")
            if isinstance(probe_result, dict):
                if probe_result.get("error"):
                    lines.append(
                        f"  Live self-test: did not run ({probe_result['error']})")
                else:
                    fs = probe_result.get("host_filesystem", {})
                    net = probe_result.get("network", {})
                    lines += [
                        "  Live self-test (measured just now):",
                        f"    - host filesystem: {'OK' if fs.get('ok') else 'FAILED'}"
                        f" — {fs.get('detail', '')}",
                        f"    - network:         {'OK' if net.get('ok') else 'FAILED'}"
                        f" — {net.get('detail', '')}",
                    ]
            if self.policy.may_spawn_agents:
                lines.append("  Children: I can spawn agents that inherit this policy.")
            lines += self._gpu_reach_lines()
            if self.store is not None:
                s = self.store.report()
                lines.append(
                    f"  Memory: sqlite at {s['db_path']} — {s['tools']} tool(s), "
                    f"{s['events']} ledger event(s), survives restart. "
                    "my_history reads it back."
                )
            lines += ["", f"Policy: {self.policy.describe()}", ""]

            # Headers only when they have rows. A section title with nothing
            # under it reads as a limit that isn't there — the exact failure
            # this report exists to prevent.
            for title, table, with_note in (
                ("Switched off, and actually enforced:", enforced, False),
                ("Switched off, enforced only in places:", partial, True),
                ("Switched off, runs only if you say yes to it:",
                 confirm, False),
                ("Switched off, but nothing obeys it (do not rely on these):",
                 inert, False),
            ):
                off = [r for r in table if not r["enabled"]]
                if not off:
                    continue
                lines.append(title)
                lines += [
                    f"  - {r['freedom']}" + (f": {r['note']}" if with_note else "")
                    for r in off
                ]

            if not self.policy.unenforced:
                lines.append("Every 'off' in this policy is a gate you can watch close.")

            # The post-call guards, reported where they are already relevant:
            # they are reach, not policy -- they change what a tool's result
            # looks like -- and until this block existed they fired silently
            # and nobody could say whether they had ever fired at all.
            try:
                g = self.registry.guard_stats()
            except Exception:                       # noqa: BLE001
                g = None
            if g:
                lines += [
                    "",
                    "Post-call guards (ported from the harness trees):",
                    f"  spilled {g['spilled']} result(s), {g['chars_omitted']:,} "
                    f"chars replaced by a notice",
                    f"  repeat-loop reminder shown {g['repeat_warned']} time(s)",
                ]
                if not g["spilled"] and not g["repeat_warned"]:
                    lines.append("  (neither has fired this session -- they are"
                                 " watching, not idle)")
            return "\n".join(lines)

        self._add(ToolSpec(
            name="my_capabilities",
            description=(
                "Report your real reach: which freedoms are enforced, which are "
                "declared only, and what the sandbox lets forged code touch. "
                "Forged code runs on THIS host with a real filesystem and "
                "network — pass probe=true to prove it with a live round-trip "
                "instead of taking it on faith."
            ),
            parameters={"type": "object", "properties": {
                "probe": {"type": "boolean", "description":
                          "run a live write/read + DNS round-trip to measure reach"},
            }},
            fn=my_capabilities, source="builtin", tags=["meta"],
        ))

    # ------------------------------------------------------------------
    def _selfmod_lines(self) -> list[str]:
        """Self-modifications as one-liners, from the modifier's own log."""
        return [
            f"  {a.timestamp and time.strftime('%m-%d %H:%M', time.localtime(a.timestamp))}"
            f"  {a.target}: {'accepted' if a.accepted else 'rejected'}"
            f"{'' if a.accepted else f' ({a.rejected_reason})'}"
            f" — {a.rationale[:100] or '(no rationale)'}"
            for a in (self.selfmod.log() if self.selfmod else [])
        ]

    def _verify_ledger(self, anchor_now: bool = False) -> str:
        """Report what the ledger can prove about itself. Recorded, not asserted."""
        if self.store is None:
            return ("No store attached this session, so there is no ledger to check. "
                    "Nothing is being recorded at all.")
        if anchor_now:
            self.store.anchor_chain("requested through verify_ledger")
        v = self.store.verify_chain()
        lines = [
            f"Ledger: {v['chained_rows']} chained row(s), {v['unchained_rows']} without a hash,"
            f" {v['anchors']} anchor(s).",
            f"Head: {v['head_hash'][:16] if v['head_hash'] else '(none)'}",
            f"Writers seen in the chained region: {', '.join(v['chained_writers']) or '(none)'}",
        ]
        if v["unchained_rows"]:
            lines.append(
                f"  {v['unchained_rows']} row(s) predate chaining or come from a process"
                f" still running older code ({v['unchained_after_chaining_began']} of them"
                " after chaining began). They are anchored, not chained: editing them"
                " is detectable, editing them individually is not.")
        if v["breaks"]:
            lines.append("")
            lines.append(f"BREAKS ({len(v['breaks'])}) -- the log disagrees with itself:")
            for b in v["breaks"][:20]:
                lines.append(f"  row {b['row']}: {b['kind']} — {b['detail']}")
        else:
            lines.append("")
            lines.append("No breaks: nothing in the chained region was rewritten, and no"
                         " anchored row changed.")
        return "\n".join(lines)

    def _tool_history(self) -> None:
        def my_history(limit: int = 20) -> str:
            """What I have done and how I have changed myself — from the ledger.

            The ledger is append-only and on disk, so this is memory rather
            than recollection. An agent that claims it keeps no record is
            wrong; one that guesses at its own past is worse.
            """
            n = max(1, min(int(limit), 200))
            mods = self._selfmod_lines()
            if self.store is None:
                return ("No store attached this session — nothing is being "
                        "recorded. Self-changes so far, this process only:\n"
                        + "\n".join(mods or ["  (none)"]))
            events = self.store.get_events(limit=n)
            lines = [f"Ledger: last {len(events)} of "
                     f"{self.store.report()['events']} event(s), newest last.", ""]
            for e in events:
                ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e["timestamp"]))
                body = {k: v for k, v in e.items()
                        if k not in ("id", "timestamp", "kind")}
                lines.append(f"  {ts}  {e['kind']:<12} "
                             f"{json.dumps(body, ensure_ascii=False, default=str)[:150]}")
            lines += ["", "Self-modifications (newest last):"]
            lines += mods or ["  (none)"]
            return "\n".join(lines)

        self._add(ToolSpec(
            name="verify_ledger",
            description=(
                "Check the on-disk event log for rewriting: every row carries a "
                "hash of itself and a pointer to the row before it, so a changed "
                "payload, a broken link, a deleted row or an edited legacy row "
                "shows up as a break. Rows written by an older process carry no "
                "hash and are reported as gaps, not failures. Use it before "
                "trusting my_history, and after any session that shares this store."
            ),
            parameters={"type": "object", "properties": {
                "anchor_now": {"type": "boolean", "description":
                               "freeze the current state as a baseline, so a later "
                               "truncation of the tail becomes visible"},
            }},
            fn=lambda anchor_now=False: self._verify_ledger(bool(anchor_now)),
            source="builtin", tags=["meta"], effect_signature="local_write",
        ))

        self._add(ToolSpec(
            name="my_history",
            description=(
                "Read your own past from the on-disk ledger: every forge, "
                "amendment, spawn and run, plus each self-modification with its "
                "rationale. Answers 'what have I done?' and 'who changed me?' "
                "with records, not recollection."
            ),
            parameters={"type": "object", "properties": {
                "limit": {"type": "integer",
                          "description": "max recent events to show (default 20)"},
            }},
            fn=my_history, source="builtin", tags=["meta"],
        ))

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def _tool_memory(self) -> None:
        """Deliberate memory: what the agent chose to keep, not what happened.

        `_tool_history` reads the ledger, which records every action whether or
        not it mattered. This is the other half — a key/value store the agent
        writes on purpose and reads back in a later session. The distinction is
        the point: a memory that is only an event log is not memory, it is a
        transcript.
        """

        def remember(key: str, value: str, tags: str = "") -> str:
            """Keep a fact across sessions. Overwrites any earlier value for key."""
            if self.store is None:
                return ("No store attached this session, so nothing can be kept. "
                        "Memory is off here, not empty.")
            tag_list = [t.strip() for t in tags.split(",") if t.strip()]
            self.store.remember(key, value, tag_list)
            self._record("remember", {"key": key, "chars": len(value)})
            return f"Remembered '{key}' ({len(value)} chars). It survives restart."

        def recall(query: str = "", limit: int = 20) -> str:
            """Read back what I kept, from past sessions as well as this one."""
            if self.store is None:
                return ("No store attached this session — nothing is being read "
                        "or written. Memory is off here, not empty.")
            n = max(1, min(int(limit), 200))
            rows = self.store.recall(query, n)
            if not rows:
                return (f"No memories match {query!r}." if query
                        else "Memory is empty — nothing kept yet.")
            head = f"{len(rows)} memory(ies)"
            if query:
                head += f" matching {query!r}"
            lines = [head + ":"]
            for r in rows:
                ts = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["updated_at"]))
                first = r["value"].splitlines()[0] if r["value"] else ""
                lines.append(f"  {ts}  {r['key']}: {first[:160]}")
            return "\n".join(lines)

        def forget(key: str) -> str:
            """Drop one memory by key."""
            if self.store is None:
                return "No store attached this session."
            if self.store.forget(key):
                return f"Forgot '{key}'."
            return f"No memory named '{key}'."

        self._add(ToolSpec(
            name="remember",
            description=(
                "Keep a fact across sessions in your own on-disk memory. For "
                "anything you would otherwise re-derive next time: a path, a "
                "preference, a lesson from a failure."
            ),
            parameters={"type": "object", "properties": {
                "key": {"type": "string", "description": "short handle to recall it by"},
                "value": {"type": "string", "description": "the fact itself"},
                "tags": {"type": "string", "description": "comma-separated labels (optional)"},
            }, "required": ["key", "value"]},
            fn=remember, source="builtin", tags=["meta"], effect_signature="local_write",
        ))
        self._add(ToolSpec(
            name="recall",
            description=(
                "Read back facts kept with `remember`, including from previous "
                "sessions. An empty query returns everything."
            ),
            parameters={"type": "object", "properties": {
                "query": {"type": "string", "description": "substring to match (optional)"},
                "limit": {"type": "integer", "description": "max results (default 20)"},
            }},
            fn=recall, source="builtin", tags=["meta"], effect_signature="read_only",
        ))
        self._add(ToolSpec(
            name="forget",
            description="Drop one memory by key.",
            parameters={"type": "object", "properties": {
                "key": {"type": "string"},
            }, "required": ["key"]},
            fn=forget, source="builtin", tags=["meta"], effect_signature="local_write",
        ))

    # ------------------------------------------------------------------
    # borrowed procedures: the tars port, reachable from the loop
    # ------------------------------------------------------------------
    def _tool_tars(self) -> None:
        """The code ported from Intelligence Indeed, as three callable tools.

        A port that nothing can call is a file in a tree, not a capability:
        `vendor/tars` would sit there being true and useless. These are the
        three questions worth exposing --

          tars_probe         what did I borrow, and does it still work HERE
          tars_skills        which borrowed procedures exist, and read one
          tars_port_skills   turn them into skills this agent can load

        -- and the split between the last one and the first two is the point.
        Reading the vendored tree changes nothing; turning its SKILL.md files
        into entries in my own library creates files under the skills
        directory. A tool named like a read that quietly minted nine of them
        would make `effect_signature` a lie, and that signature is what the
        autonomy gate keys off.

        `tars_probe` is the interesting one, because it is where the port stops
        being a copy. Upstream probes a clean Ubuntu VM for installed app
        versions -- it has never seen that VM. This agent has been running on
        this host for weeks, so the questions actually open are: is the
        borrowed code on disk and importable, is the store reachable, are the
        skill directories where they should be, is the market up, does DNS
        resolve. Same mechanism (one read-only pass, its result pasted into the
        next prompt as flat lines), this host's facts. Read-only by
        construction, so it is safe to run before deciding anything, which is
        the whole point of a gate.
        """

        def tars_probe() -> str:
            """One read-only pass over the borrowed code and this host."""
            try:
                tp = _tars_port()
            except Exception as exc:                      # noqa: BLE001
                return (f"tars port unavailable: {type(exc).__name__}: {exc}")
            out = {"provenance": tp.provenance(),
                   "probe": tp.probe_host(),
                   "index_chars": len(tp.PortedSkillSystem().index())}
            self._record("tars_probe", {"ok": True, "origin": out["provenance"]["origin"]})
            lines = ["tars port — " + str(out["provenance"]["upstream"])]
            lines.append("  licence: " + str(out["provenance"]["licence"]))
            lines.append("  vendored at: " + str(out["provenance"]["vendored_at"]))
            lines.append("  copied verbatim: " + ", ".join(
                out["provenance"]["copied_verbatim"]))
            lines.append("  not copied: " + ", ".join(out["provenance"]["not_copied"]))
            lines.append("  why: " + str(out["provenance"]["why"]))
            check = out["provenance"].get("verbatim_check") or {}
            lines.append("  byte-for-byte check: " + (
                "MANIFEST.sha256 missing -- unverified"
                if not check.get("checked") else
                f"{check['checked']}/{check['listed']} files match the digest "
                f"recorded at copy time" + ("" if check.get("ok") else
                " -- MISMATCH: " + ", ".join(list(check.get("mismatched") or [])
                                             + list(check.get("missing") or [])))))
            lines.append("")
            lines.append("Host probe (read-only, this run):")
            lines += ["  - " + l for l in out["probe"]]
            lines.append("")
            lines.append(f"Upstream skill index is {out['index_chars']} chars of "
                         "metadata; bodies are read only when chosen.")
            return "\n".join(lines)

        def tars_skills(name: str = "") -> str:
            """The borrowed procedures: the index, or one body in full.

            Two behaviours in one tool because they are the same question at
            two depths, and because progressive disclosure is exactly this
            split: the names and one line each by default, the body only when
            a name is given.
            """
            try:
                tp = _tars_port()
                sys_tars = tp.PortedSkillSystem()
            except Exception as exc:                      # noqa: BLE001
                return f"tars port unavailable: {type(exc).__name__}: {exc}"
            if not name:
                metas = sys_tars.registry.list_meta()
                lines = [f"{len(metas)} borrowed procedure(s) from "
                         f"{tp.provenance()['upstream']} (Apache-2.0):"]
                for m in sorted(metas, key=lambda x: x.name):
                    lines.append(f"  {m.name}  ->  mine as 'tars-{m.name}'")
                    lines.append(f"      {m.description}")
                lines.append("")
                lines.append("tars_skills(name) reads one whole; "
                             "tars_port_skills() copies them into my own library.")
                return "\n".join(lines)
            resolved = sys_tars.resolve(name) or sys_tars.resolve(
                name[5:] if name.startswith("tars-") else name)
            if resolved is None:
                near = [m.name for m in sys_tars.registry.list_meta()
                        if name.lower() in m.name.lower()]
                hint = f" Closest: {', '.join(near)}." if near else ""
                return f"No borrowed procedure named {name!r}.{hint}"
            body = sys_tars.body(resolved)
            self._record("tars_skills", {"name": resolved, "chars": len(body)},
                         durable=False)
            meta = next(m for m in sys_tars.registry.list_meta() if m.name == resolved)
            return (f"# {resolved}  (borrowed, verbatim; {len(body)} chars)\n"
                    f"{meta.description}\n\n{body}")

        def tars_port_skills() -> str:
            """Copy the borrowed procedures into my own skill library."""
            try:
                res = port_tars_skills(store=self.store)
            except Exception as exc:                      # noqa: BLE001
                return f"Nothing ported: {type(exc).__name__}: {exc}"
            if not res.get("ok"):
                return f"Nothing ported: {res.get('error')}"
            self._record("tars_port_skills", {"written": len(res["written"])})
            lines = [f"{len(res['written'])} borrowed procedure(s) written into "
                     f"{res['dir']}:"] if res["written"] else [
                     "Nothing to write — every borrowed procedure is already here."]
            lines += [f"  {n}" for n in res["written"]]
            if res["skipped"]:
                lines += [f"  skipped {s['name']}: {s['why']}" for s in res["skipped"]]
            lines.append("")
            lines.append("Each carries a provenance line and the tags "
                         f"'tars, {TARS_SKILL_TAG}'; the bodies are unedited, "
                         "because a procedure whose value is that somebody else "
                         "ran it should not be 'improved' by me first.")
            return "\n".join(lines)

        self._add(ToolSpec(
            name="tars_probe",
            description=(
                "The code I ported from Intelligence Indeed (tars), and whether "
                "it still works on THIS host: what was copied verbatim, what was "
                "deliberately not, and one read-only pass over the vendored "
                "tree, the store, the skill directories, the market and DNS. "
                "Read-only, so it is safe before any decision."
            ),
            parameters={"type": "object", "properties": {}},
            fn=tars_probe, source="builtin", tags=["meta", "tars"],
        ))
        self._add(ToolSpec(
            name="tars_skills",
            description=(
                "The procedures borrowed from Intelligence Indeed: with no "
                "argument, the index (name, what it is for, what it is called "
                "in my own library); with a name, that procedure in full. "
                "Progressively disclosed on purpose."
            ),
            parameters={"type": "object", "properties": {
                "name": {"type": "string",
                         "description": "a borrowed procedure, e.g. skill-chrome; "
                                        "omit for the index"},
            }},
            fn=tars_skills, source="builtin", tags=["meta", "tars"],
        ))
        self._add(ToolSpec(
            name="tars_port_skills",
            description=(
                "Copy the borrowed tars procedures into my own skill library as "
                "'tars-<name>', bodies unedited and tagged as ported. Idempotent "
                "-- re-running refreshes the text and leaves load counts alone."
            ),
            parameters={"type": "object", "properties": {}},
            fn=tars_port_skills, source="builtin", tags=["meta", "tars"],
        ))

    def _host_probe_lines(self) -> list[str]:
        """One read-only pass over this host, ported from tars' feasibility gate.

        Upstream runs the pass on a VM it has never seen, to find out what the
        executor will be up against. Here the machine is not a stranger -- this
        agent has been running on it for weeks -- so the pass is not about
        discovering the host, it is about *not re-deriving facts this session
        already paid for*: the vendored tree on disk, the store, the skill
        directories, the market, DNS. Cheap enough to run once per run, and it
        is exactly the evidence a plan needs before it is made.

        Never raises and never writes. A probe that failed to answer still
        produces a line saying so, because "network is down" is a fact about
        the run worth having in the prompt, and an empty section would read as
        "everything is fine".
        """
        try:
            from . import tars_port as tp
            lines = tp.probe_host()
        except Exception as exc:                      # noqa: BLE001
            return [f"PROBE — unavailable: {type(exc).__name__}: {exc}"]
        out = ["PROBE (one read-only pass, this run — ported from tars' gate):"]
        out += ["    " + line for line in lines]
        return out

    def _mission_lines(self) -> list[str]:
        """What I owe, carried into every request next to what I know.

        Separate from `_memory_lines` and separate from `schedule`. A kept fact
        is knowledge, a schedule entry is a time, and a mission is an
        obligation: the operator's actual complaint was that a session with
        many tasks forgets the one sentence that says what they are all for.
        That sentence belongs in the prompt, not in a table the agent has to
        remember to read -- an agent that has forgotten to look somewhere will
        not look.

        Degrades to a single honest line when there is no store, so a stock run
        without persistence says so instead of printing an empty section that
        reads as "I owe nothing".
        """
        if self.store is None:
            return ["MISSION — what I owe: no store this session, so nothing "
                    "survives a restart and nothing is tracked."]
        try:
            store = self._mission_store()
            return store.report().splitlines()
        except Exception as exc:  # a broken mission table must not eat the turn
            return [f"MISSION — unreadable: {exc}"]

    # ------------------------------------------------------------------
    # unfinished runs: the sweep, the resume, and the tool
    # ------------------------------------------------------------------
    def _resume_line(self) -> str:
        """One line for the prompt, when there is a stranded run to name.

        In the prompt rather than only in a tool, for the same reason the
        mission list is: the failure is not "I could not find the record", it is
        "I did not think to look". A run that was interrupted overnight is
        exactly the kind of thing the next session has to be told about rather
        than asked about.
        """
        try:
            rows = runs_mod.scan()
        except Exception:                             # noqa: BLE001
            return ""
        open_rows = [r for r in rows if r["status"] == "resumable"]
        if not open_rows:
            return ""
        first = open_rows[0]
        more = f" (+{len(open_rows) - 1} more)" if len(open_rows) > 1 else ""
        return (f"UNFINISHED RUN: {first['task'][:90]!r} stopped "
                f"{runs_mod._human(first['age_s'])} ago after {first['turns']} "
                f"turn(s) -- {first['reason']}. Resume it with "
                f"resume_run(){more}.")

    def resume(self, run_id: str = "", *, task_text: str = "",
               progress: Callable[[str, dict[str, Any]], None] | None = None
               ) -> AgentResult:
        """Pick up a stranded run and carry it on.

        With no `run_id`, the oldest resumable record is taken -- oldest first
        because the run that has been stranded longest is the one whose operator
        has waited longest. The record is adopted before any work begins, so a
        second resumer reads it as live and leaves it alone, and the attempt
        count moves on the new record; after `MAX_RESUMES` the record reports
        itself stale, because a task entered four times and failed four times is
        not waiting for a network.

        `task_text` overrides what is being pursued. That exists for the case
        the record cannot know about: the operator has since said something
        different, and resuming an abandoned instruction faithfully is its own
        kind of failure.
        """
        if run_id:
            marks = [m for m in runs_mod.unfinished()
                     if m.run_id == run_id or m.run_id.startswith(run_id)]
            if not marks:
                raise ValueError(f"no unfinished run {run_id!r}")
            mark = marks[0]
            status, reason = mark.claim()
            if status != "resumable":
                raise ValueError(f"run {mark.run_id} is {status}: {reason}")
        else:
            # Retired duplicates first: the same task re-typed after a crash
            # leaves one record per attempt, and without this the "oldest
            # resumable" contract hands back the *oldest copy* of a task -- a
            # conversation a later session already carried to its end.
            try:
                runs_mod.supersede()
            except Exception:                     # noqa: BLE001 - never block a resume
                pass
            pick = runs_mod.resumable()
            if not pick:
                raise ValueError(
                    "nothing to resume: " + (runs_mod.report() or "no records"))
            mark = pick[0]

        text = task_text or mark.task
        self._record("run_resumed", {
            "from": mark.run_id, "attempt": mark.attempts + 1,
            "turns": mark.turns, "task": text[:200],
        }, durable=True)
        # The record is adopted inside `run`, and only there. Adopting here as
        # well would write a second record and orphan the first -- a file
        # claiming this pid is working on the task, owned by nobody, which reads
        # to the next scan as a live run and is never cleaned up. Found by
        # running it: one resume, two records on disk.
        return self.run(text, progress=progress, resumed=mark)

    def _tool_runs(self) -> None:
        """The tools that let a running agent see and pick up stranded work."""
        from .tools.spec import ToolSpec

        def runs_status() -> str:
            """What is unfinished, with the reason each record is or is not
            resumable. Reads; never resumes anything.

            Records that are the *same task* as a newer record are dropped
            first. The operator re-types a dead task instead of resuming it, so
            every retype left its predecessor on disk looking resumable, and
            the list grew a duplicate per attempt -- which is how "resume the
            one stranded longest" kept returning a conversation a later session
            had already finished.
            """
            try:
                # Records past the 7-day resume limit go first: they cannot be
                # resumed, so listing them as "unfinished" is a backlog that
                # only ever grows. `prune` keeps a merely-stale record, which is
                # the distinction that matters -- spent resume budget is
                # evidence, an expired TTL is clutter.
                expired = runs_mod.prune()
                superseded = runs_mod.supersede()
            except Exception:                     # noqa: BLE001 - a report never fails
                expired, superseded = [], {}
            text = runs_mod.report()
            notes = []
            if superseded:
                notes.append(f"{len(superseded)} older record(s) of a task that "
                             f"was re-typed dropped")
            if expired:
                notes.append(f"{len(expired)} record(s) past the 7-day resume "
                             f"limit removed")
            if notes:
                text += "\n(" + "; ".join(notes) + ")"
            return text

        def resume_run(run_id: str = "", task_text: str = "") -> str:
            """Pick up where an interrupted run stopped and carry it on.

            An interrupted run is one whose process died, or stopped beating,
            while a task was in flight -- a dropped connection, a killed
            session, a reboot. The transcript of what had already happened is
            replayed and the loop continues from it, rather than starting the
            task again.
            """
            try:
                result = self.resume(run_id, task_text=task_text)
            except ValueError as exc:
                return f"cannot resume: {exc}"
            head = (result.content or "").strip()
            return (f"resumed and reached a result in {result.turns} turn(s); "
                    f"{'the run was ended by the agent' if result.self_terminated else ''}"
                    f"\n{head[:1500]}").strip()

        def fork_run(run_id: str = "", title: str = "", at_turn: int = 0) -> str:
            """Branch a run into a second one at the same point in its transcript.

            The difference from `resume_run` is what survives. A resume takes the
            record over and the original is gone; a fork leaves it standing, so
            both paths stay on disk and the ledger can be asked which one was
            carried on. That is the whole reason to have both.
            """
            mark = None
            for m in runs_mod.unfinished():
                if m.run_id == run_id or m.run_id.startswith(run_id):
                    mark = m
                    break
            if mark is None:
                return (f"no unfinished run matches {run_id!r}; "
                        f"runs_status lists what there is")
            if not mark.messages:
                return (f"run {mark.run_id} holds no transcript, so there is "
                        f"nothing to branch from")
            cut = int(at_turn) if at_turn else None
            if cut is not None and not (0 < cut <= len(mark.messages)):
                return (f"at_turn={cut} is outside this transcript, which holds "
                        f"{len(mark.messages)} message(s)")
            journal = runs_mod.fork(mark, title=title, to=cut)
            return (f"forked run {mark.run_id} into {journal.mark.run_id} "
                    f"({len(journal.mark.messages)} message(s)"
                    f"{f', first {cut}' if cut else ''}); the original is "
                    f"untouched. Continue it with resume_run(run_id="
                    f"{journal.mark.run_id!r}).")

        def runs_forget(run_id: str, why: str = "") -> str:
            """Drop one record so it is never resumed.

            For the case where the operator has decided the work is not wanted
            -- not that it is finished, which is what reaching a result means,
            but abandoned. The record is deleted, so 'never resumed' is a
            decision on the record rather than a hope.
            """
            mark = None
            for m in runs_mod.unfinished():
                if m.run_id == run_id or m.run_id.startswith(run_id):
                    mark = m
                    break
            if mark is None:
                return f"no unfinished run {run_id!r}"
            try:
                runs_mod._path(mark.run_id).unlink()
            except OSError as exc:
                return f"could not drop {mark.run_id}: {exc}"
            self._record("run_dropped", {"run_id": mark.run_id, "why": why[:200]},
                         durable=True)
            return f"dropped run {mark.run_id} ({mark.task[:80]})"

        self._add(ToolSpec(
            name="runs_status",
            description=(
                "List unfinished runs -- tasks whose process died mid-flight -- "
                "with the reason each one is or is not resumable. Read-only. An "
                "interrupted run is the ordinary case on this host, not an "
                "exotic one: the model gateway returns 503 for minutes at a "
                "time, so a task long enough to matter is a task likely to have "
                "been cut off at least once."
            ),
            parameters={"type": "object", "properties": {}, "required": []},
            fn=runs_status, source="builtin",
            effect_signature="read_only",
            tags=["runs", "resume", "durability"],
        ))
        self._add(ToolSpec(
            name="resume_run",
            description=(
                "Pick up an interrupted run from where it stopped and carry it "
                "on, replaying the recorded transcript instead of starting the "
                "task over. With no run_id, takes the one stranded longest. A "
                "resumed run continues as a real run: it can be interrupted "
                "again and picked up again."
            ),
            parameters={"type": "object", "properties": {
                "run_id": {"type": "string",
                           "description": "a run id (or its prefix); omit for the "
                                          "oldest resumable one"},
                "task_text": {"type": "string",
                              "description": "what to pursue instead of the "
                                             "recorded task, if the goal has since "
                                             "changed"},
            }, "required": []},
            fn=resume_run, source="builtin", tags=["runs", "resume", "durability"],
        ))
        self._add(ToolSpec(
            name="runs_forget",
            description=(
                "Drop an unfinished run so it is never resumed. For work that is "
                "abandoned rather than finished -- reaching a result is what "
                "finishes a run, and this is the other thing."
            ),
            parameters={"type": "object", "properties": {
                "run_id": {"type": "string", "description": "run id or prefix"},
                "why": {"type": "string", "description": "why it is not wanted"},
            }, "required": ["run_id"]},
            fn=runs_forget, source="builtin",
            tags=["runs", "resume", "durability"],
        ))
        self._add(ToolSpec(
            name="fork_run",
            description=(
                "Branch an interrupted or finished run into a second one that "
                "starts from the same conversation, leaving the original "
                "untouched. Use it to try a different answer to the same problem "
                "without re-billing the turns that led up to it: fork from turn "
                "N and the copy holds the first N turns. Resuming continues a run "
                "in place; forking makes a second path."
            ),
            parameters={"type": "object", "properties": {
                "run_id": {"type": "string",
                           "description": "run id or prefix to branch from"},
                "title": {"type": "string",
                          "description": "what this branch is trying (defaults to "
                                         "the original task)"},
                "at_turn": {"type": "integer",
                            "description": "keep only the first N messages of the "
                                           "transcript; omit to copy all of it"},
            }, "required": ["run_id"]},
            fn=fork_run, source="builtin",
            effect_signature="local_write",
            tags=["runs", "resume", "durability", "fork"],
        ))

    def _mission_store(self) -> MissionStore:
        """One MissionStore per agent, sharing the tool store's sqlite file.

        Same file on purpose: a mission and the ledger entry for the work it
        caused then cannot drift apart, and a restore of one restores the
        other.
        """
        st = getattr(self, "_missions", None)
        if st is None:
            # Borrow the tool store's connection rather than opening a second
            # one on the same file. Two connections on one sqlite file is how
            # the first version of this died: schema setup under a live writer
            # raised `database is locked`, and the mission list became exactly
            # as unreadable as the thing it was built to stop losing.
            st = MissionStore(
                getattr(self.store, "db_path", None),
                conn=getattr(self.store, "_conn", None),
            )
            self._missions = st
        return st

    def _sweep_missions(self) -> dict[str, Any]:
        """Apply the 24h rule once per run, and write what it assumed.

        Called at the top of `_effective_prompt`, which is the one moment every
        run passes through, so the projection cannot go stale behind a long
        session that never re-reads the store.

        It is deliberately NOT called from `MissionStore.report`: that method is
        the read the prompt is built from, and a report that wrote would take the
        store's write lock on every turn -- and, worse, would silently flip the
        mission list mid-conversation with no event on the ledger saying who
        decided that. An assumption about a person's silence is a decision, and a
        decision goes on the record.

        Absence of a store, or a store too old to know about this rule, must not
        cost a turn: the whole point is that the prompt is never the fragile part.
        """
        out = {"assumed": [], "hardened": []}
        if self.store is None:
            return out
        try:
            store = self._mission_store()
            if not hasattr(store, "sweep"):
                return out
            out = store.sweep(harden=True)
        except Exception as exc:                    # noqa: BLE001 - never eat a turn
            self._record("mission_sweep_failed", {"error": str(exc)[:200]},
                         durable=False)
            return out
        # Ledger events only when something actually moved: a sweep that records
        # itself every turn would grow the ledger by the turn count and read as
        # activity in `my_history` when nothing happened.
        for mid in out.get("assumed", []):
            self._record("mission_assumed", {"id": mid})
        for mid in out.get("hardened", []):
            self._record("mission_closed_by_assumption", {"id": mid})
        if out.get("assumed") or out.get("hardened"):
            # On a thread, because SMTP is the one thing here that talks to a
            # machine nobody controls: a 20-second stall at the top of a run
            # would make the prompt the slow part, which is the exact failure
            # this rule exists to avoid -- a rule nobody dares run.
            try:
                text = self._assumption_notice(out, store)

                def _notify(msg: str = text) -> None:
                    # A missing or broken channel is a fact about the notice, not
                    # about the assumption: the store has already been changed and
                    # the ledger already carries the event, so an exception here --
                    # on a thread nobody is watching -- must stop at this line.
                    try:
                        self.notifier.send(
                            msg, subject="autoforge: missions presumed complete")
                    except Exception:               # noqa: BLE001
                        pass

                threading.Thread(target=_notify, daemon=True,
                                 name="mission-notice").start()
            except Exception:                       # noqa: BLE001
                pass
        return out

    def _assumption_notice(self, out: dict[str, Any], store: Any) -> str:
        """The operator is told what was assumed in his name.

        A rule that quietly closes his work on a timer, with no message, is a
        rule that loses work he never abandoned -- and he would have no way to
        know which day it happened.
        """
        lines = ["autoforge: missions untouched for a day are now presumed complete."]
        for mid in out.get("assumed", []):
            try:
                m = store.get(mid)
                lines.append(f"  M{mid} presumed complete: {m.text[:120]}")
            except Exception:                       # noqa: BLE001
                lines.append(f"  M{mid} presumed complete")
        for mid in out.get("hardened", []):
            lines.append(f"  M{mid} closed for real after a week of silence")
        lines.append("Say the word for any of them and it is owed again "
                     "(mission_note M<id>).")
        return "\n".join(lines)

    def _memory_lines(self) -> list[str]:
        """The facts the agent chose to keep, carried into every request.

        `recall` already existed, and that was the whole gap: a memory the agent
        has to remember to ask for is one it will forget to ask for. From the
        model's side, a kept fact that is not in front of it is identical to a
        fact that was never kept.

        Read through `memory_for_injection`, which does not touch the recall
        counter — this runs on every turn, and counting it as a recall would
        make `recalls` mean "age in turns" rather than "times the agent reached
        for this on purpose".

        Three states, three sentences. Off (no store), empty, and populated are
        different facts, and an agent that cannot tell them apart will describe
        its memory wrongly in either direction.
        """
        if self.store is None:
            return ["- Kept facts: no store this session, so nothing persists."]
        rows = self.store.memory_for_injection(MEMORY_SLOTS)
        if not rows:
            return ["- Kept facts: none kept yet (remember() keeps one)."]

        head = "- Kept facts (deliberate memory — kept by me, survives restart):"
        body: list[str] = []
        used = 0
        dropped = 0
        for r in rows:
            value = " ".join((r["value"] or "").split())
            if len(value) > MEMORY_ENTRY_CHARS:
                value = value[:MEMORY_ENTRY_CHARS] + " …"
            line = f"    {r['key']}: {value}"
            # `body and` guards the first line: a single oversized entry is
            # still shown, truncated, rather than producing an empty section
            # that reads as "I kept nothing".
            if body and used + len(line) > MEMORY_BUDGET_CHARS:
                dropped += 1
                continue
            body.append(line)
            used += len(line)
        if dropped:
            body.append(f"    (+{dropped} more kept — recall() reads the rest)")
        return [head, *body]

    def _tool_skills(self) -> None:
        """Procedures: what worked, written down, and read when the need recurs.

        Tools and skills are different questions. A tool is *what can be done*;
        a skill is *how this is done here* — the order, the pitfall, the flag
        that bit last time. Forging a tool for a procedure was always possible
        and wrong: a procedure is not a function, and a library of one-off tools
        is how the registry filled up with things nobody called twice.

        Loading is the retrieval event, and it is counted at the moment of
        reading. That is the whole reason a skill can be ranked by behaviour:
        the number the router scores is a record of the agent having reached
        for it, not of it having been written down.
        """

        def skill_list(query: str = "") -> str:
            """Every skill I have, with when to use it and how often I have."""
            self.skills.scan()
            skills = self.skills.all()
            if query:
                needle = query.lower()
                skills = [s for s in skills if needle in
                          f"{s.name} {s.description} {s.when_to_use} "
                          f"{' '.join(s.tags)}".lower()]
            if not skills:
                return (f"No skills match {query!r}." if query
                        else "No skills yet — skill_write saves one.")
            head = f"{len(skills)} skill(s):"
            lines = [head]
            for s in skills:
                when = s.when_to_use or s.description
                lines.append(f"  {s.name} [{s.loads}x] {when}")
            if self.skills.errors:
                lines.append(f"  ({len(self.skills.errors)} file(s) unusable — "
                             f"skill_errors reads why)")
            return "\n".join(lines)

        def skill_view(name: str) -> str:
            """Read one skill in full, and count that as having used it."""
            self.skills.scan()
            skill = self.skills.load(name)
            if skill is None:
                near = [s.name for s in self.skills.all()
                        if name.lower() in s.name.lower()]
                hint = f" Closest: {', '.join(near)}." if near else ""
                return f"No skill named {name!r}.{hint}"
            # Trace only: a load is per-turn news, not ledger news. Its durable
            # record is the `loads` counter this line just moved.
            self._record("skill_view", {"name": name, "loads": skill.loads},
                         durable=False)
            return (f"# {skill.name}  ({skill.loads} load(s), {skill.source}, "
                    f"{skill.path})\n\n{skill.body}")

        def skill_write(name: str, description: str, body: str,
                        when_to_use: str = "", tags: str = "") -> str:
            """Write a procedure down, for the next time this need appears."""
            tag_list = [t.strip() for t in tags.split(",") if t.strip()]
            try:
                skill = self.skills.write(name, description, when_to_use,
                                          body, tag_list)
            except SkillError as exc:
                return f"Not saved: {exc}"
            # Trace only, for the same reason as skill_view: the file on disk
            # is the durable record of the write.
            self._record("skill_write", {"name": skill.name,
                                         "chars": len(skill.body)},
                         durable=False)
            return (f"Saved '{skill.name}' to {skill.path} "
                    f"({len(skill.body)} chars). It is in the menu from the "
                    f"next turn, and it survives restart.")

        def skill_forget(name: str) -> str:
            """Retire a skill: archived on disk, dropped from the menu."""
            try:
                dest = self.skills.archive(name)
            except SkillError as exc:
                return str(exc)
            self._record("skill_forget", {"name": name, "archived_to": dest})
            return f"Retired '{name}' — archived at {dest}, no longer offered."

        def skill_port(source: str = "openclaw", overwrite_body: bool = True,
                       include_other_os: bool = False) -> str:
            """Copy another agent's skills into mine, verbatim, and say what happened.

            Asked for directly by the operator: "openclaw 52 技能 + 41 扩展是
            产品化你直接拿去复制粘贴". What is copied is the *method* -- which
            command, in which order, with which pitfall -- not the reach. A
            copied procedure that drives `gh` is useful here only because `gh`
            exists here; the skill count is not a capability.

            Two deliberate restraints:

            *Only what can run on this OS.* openclaw declares its platforms,
              and the eight skills declaring `os: [darwin]` are skipped and
              REPORTED rather than copied. Skipping silently would make the port
              look complete while quietly shipping procedures that cannot run.

            *It says where each one came from.* The provenance line goes into
              the file, and the tags carry the source, because "did I learn this
              or did I copy it" is a question that stays worth asking, and the
              only cheap moment to answer it is the moment of the copy.
            """
            from .skills import SkillError as _SkillError, port_openclaw_skills
            if source == "tars":
                from .skills import port_tars_skills
                rep = port_tars_skills(overwrite_body=overwrite_body,
                                       library=self.skills, store=self.store)
            elif source == "openclaw":
                rep = port_openclaw_skills(
                    overwrite_body=overwrite_body,
                    include_other_os=include_other_os,
                    library=self.skills, store=self.store)
            else:
                return f"unknown source {source!r} (have: openclaw, tars)"
            if not rep.get("ok"):
                return f"port failed: {rep.get('error')}"
            self._record("skill_port", {"source": source,
                                        "written": len(rep.get("written") or []),
                                        "skipped": len(rep.get("skipped") or [])})
            lines = [f"Porting from {source}: {len(rep.get('written') or [])} "
                     f"skill(s) written, {len(rep.get('skipped') or [])} skipped."]
            for w in (rep.get("written") or [])[:60]:
                lines.append(f"  + {w['name']}")
            for k in (rep.get("skipped") or [])[:60]:
                lines.append(f"  - {k['name']}: {k['why']}")
            lines.append("Re-running is idempotent and does not reset how often "
                         "each skill has been loaded.")
            return "\n".join(lines)

        def skill_errors() -> str:
            """Why a skill file is not being offered, when one is not."""
            self.skills.scan()
            if not self.skills.errors and not self.skills.shadowed:
                return "Every skill file parsed. Nothing is being skipped."
            lines = []
            if self.skills.errors:
                lines.append(f"{len(self.skills.errors)} unusable file(s):")
                lines += [f"  {e}" for e in self.skills.errors]
            if self.skills.shadowed:
                lines.append("Shadowed (a more specific directory already "
                             "defines the name):")
                lines += [f"  {n} — keeping {p}" for n, p in self.skills.shadowed]
            return "\n".join(lines)

        self._add(ToolSpec(
            name="skill_port",
            description=(
                "Copy another agent's skills into mine, verbatim, with a "
                "provenance line: source='openclaw' reads the installed openclaw "
                "package's SKILL.md files (52 core + extension skills), "
                "source='tars' the vendored Intelligence Indeed set. Skills that "
                "declare another OS are skipped and reported. Idempotent; does "
                "not reset load counts."
            ),
            parameters={"type": "object", "properties": {
                "source": {"type": "string", "enum": ["openclaw", "tars"],
                           "description": "which library to copy from"},
                "overwrite_body": {"type": "boolean",
                                   "description": "rewrite bodies already present (default true)"},
                "include_other_os": {"type": "boolean",
                                     "description": "also copy skills declaring another OS"},
            }},
            # `local_write`, not a new label: writing a skill file IS a local
            # write, and a novel effect signature would fall through
            # `SCOPE_ALLOWANCES` to "undeclared", which is permissive. Inventing
            # a scope name to look precise would have made the gate weaker.
            fn=skill_port, source="builtin", tags=["meta"], effect_signature="local_write",
        ))
        self._add(ToolSpec(
            name="skill_list",
            description=(
                "List my skills — written-down procedures — with when to use "
                "each and how often I have loaded it. An empty query lists all."
            ),
            parameters={"type": "object", "properties": {
                "query": {"type": "string", "description": "substring to filter by (optional)"},
            }},
            fn=skill_list, source="builtin", tags=["meta"], effect_signature="read_only",
        ))
        self._add(ToolSpec(
            name="skill_view",
            description=(
                "Read one skill's full text. Loading it counts as using it, "
                "which is what ranks skills by behaviour rather than wording."
            ),
            parameters={"type": "object", "properties": {
                "name": {"type": "string", "description": "skill name"},
            }, "required": ["name"]},
            fn=skill_view, source="builtin", tags=["meta"], effect_signature="read_only",
        ))
        self._add(ToolSpec(
            name="skill_write",
            description=(
                "Write a procedure down as a skill so it is offered next time "
                "this need appears. Use it for how-to knowledge: steps, order, "
                "pitfalls. Use forge_tool instead when the need is a function."
            ),
            parameters={"type": "object", "properties": {
                "name": {"type": "string",
                         "description": "short lower-case handle, e.g. deploy-verify"},
                "description": {"type": "string",
                                "description": "what the procedure does (one line)"},
                "body": {"type": "string", "description": "the procedure itself, markdown"},
                "when_to_use": {"type": "string",
                                "description": "the trigger — when should future-you reach for this?"},
                "tags": {"type": "string", "description": "comma-separated labels (optional)"},
            }, "required": ["name", "description", "body"]},
            fn=skill_write, source="builtin", tags=["meta"], effect_signature="local_write",
        ))
        self._add(ToolSpec(
            name="skill_forget",
            description="Retire a skill: archived on disk, dropped from the menu.",
            parameters={"type": "object", "properties": {
                "name": {"type": "string"},
            }, "required": ["name"]},
            fn=skill_forget, source="builtin", tags=["meta"], effect_signature="local_write",
        ))
        self._add(ToolSpec(
            name="skill_errors",
            description="Why a skill file is being skipped rather than offered.",
            parameters={"type": "object", "properties": {}},
            fn=skill_errors, source="builtin", tags=["meta"], effect_signature="read_only",
        ))

    def _tool_mcp(self) -> None:
        """Servers: tools that live in other processes and other people's code.

        The distinction the docstrings here have to make is between a tool this
        framework forged — code we can read, probe, and hold to a declared
        scope — and a tool that arrives over a pipe from a server we cannot see
        into. The second kind is not a lesser version of the first; it is
        unverifiable, and the honest response is to say so on every surface the
        agent reads: the spec's `verification` block, the tool's description,
        and the scope it is gated by.

        Nothing is started here. A config entry is a description of how to
        reach a server, not a request to run it — an agent that spawns
        subprocesses at boot because a config file mentioned them would be
        doing work the operator did not ask for, on every start.
        """

        def mcp_servers() -> str:
            """What MCP servers are configured, and what happened to them."""
            problems = list(self.mcp.report.problems) + list(self._mcp_problems)
            if not self.mcp_servers:
                # A config entry that failed to parse must not be reported as
                # "nothing configured" -- the operator wrote something, and
                # telling them the file is empty sends them to look in the
                # wrong place. The problems are the whole message in this case.
                if problems:
                    return ("No MCP server could be read from the config. "
                            "Problems:\n  " + "\n  ".join(problems))
                return ("No MCP servers are configured. Add them under "
                        "`mcp.servers` in the config file, then mcp_connect.")
            lines = [f"{len(self.mcp_servers)} server(s) configured:"]
            for cfg in self.mcp_servers:
                client = self.mcp.clients.get(cfg.name)
                if client is None:
                    state = "not started"
                elif client.alive:
                    state = (f"running, {len(client.tools)} tool(s) offered, "
                             f"protocol {client.protocol or '?'}")
                else:
                    state = f"stopped ({client.error or 'not started'})"
                lines.append(f"  {cfg.name} [{state}] {cfg.command} "
                             f"{' '.join(cfg.args)}")
                lines.append(f"    scope for its tools: {cfg.scope}")
            if self.mcp.report.imported:
                lines.append(f"imported: {', '.join(self.mcp.report.imported)}")
            for problem in self.mcp.report.problems or self._mcp_problems:
                lines.append(f"  problem: {problem}")
            lines.append(
                "Their tools are not verified: the implementation is not in "
                "this repository, so nothing here probed it. They are gated as "
                "undeclared unless the config narrows them."
            )
            return "\n".join(lines)

        def mcp_connect(server: str = "") -> str:
            """Start a configured server and register its tools here."""
            if not self.mcp_servers:
                return ("No MCP servers are configured, so there is nothing to "
                        "connect to. Add one under `mcp.servers` first.")
            names = [s.name for s in self.mcp_servers]
            if server and server not in names:
                return (f"No server named {server!r}. Configured: "
                        f"{', '.join(names) or 'none'}.")

            before = set(self.registry.names())
            report = self.mcp.install(self.registry, only=[server] if server else None)
            added = sorted(set(self.registry.names()) - before)
            lines = [report.summary()]
            if added:
                lines.append(f"registered: {', '.join(added)}")
            for problem in report.problems:
                lines.append(f"problem: {problem}")
            if not added and not report.problems:
                lines.append("No tools were offered by the server(s) reached.")
            lines.append(
                "These tools are unverified and gated as undeclared: nothing "
                "here has probed the code behind them."
            )
            return "\n".join(lines)

        def mcp_call(server: str, tool: str, arguments: str = "{}") -> str:
            """Call a remote tool directly, without importing it first."""
            import json as _json

            found = [c for c in self.mcp_servers if c.name == server]
            if not found:
                return (f"No server named {server!r}. Configured: "
                        f"{', '.join(s.name for s in self.mcp_servers) or 'none'}.")
            try:
                args = _json.loads(arguments or "{}")
            except ValueError as exc:
                return f"arguments must be a JSON object: {exc}"
            if not isinstance(args, dict):
                return f"arguments must be a JSON object, got {type(args).__name__}"

            client = self.mcp.clients.get(server)
            if client is None:
                client = MCPClient(found[0])
                self.mcp.clients[server] = client
            from .mcp import MCPError, render_result

            try:
                result = client.call_tool(tool, args)
            except MCPError as exc:
                raise RuntimeError(f"{server} refused {tool!r}: {exc}") from exc
            ok, text = render_result(result)
            if not ok:
                # Raise rather than return the text: a string return would come
                # back through the registry as ok=True, so the server's own
                # report of failure would arrive at the agent looking like a
                # success with an odd-looking payload.
                raise RuntimeError(f"{tool!r} reported failure: {text}")
            return text

        self._add(ToolSpec(
            name="mcp_servers",
            description=(
                "List the MCP servers configured for me, whether they are "
                "running, what tools they offer, and what went wrong with any "
                "that did not start. They are tools from code I cannot read."
            ),
            parameters={"type": "object", "properties": {}},
            fn=mcp_servers, source="builtin", tags=["meta"],
            effect_signature="read_only",
        ))
        self._add(ToolSpec(
            name="mcp_connect",
            description=(
                "Start a configured MCP server and register the tools it "
                "offers, so they can be called like any other tool. Omitting "
                "the name connects every configured server. Imported tools are "
                "unverified and gated as undeclared — their code is not here."
            ),
            parameters={"type": "object", "properties": {
                "server": {"type": "string",
                           "description": "server name (optional; default all)"},
            }},
            fn=mcp_connect, source="builtin", tags=["meta"],
            effect_signature="system",     # it starts a subprocess
        ))
        self._add(ToolSpec(
            name="mcp_call",
            description=(
                "Call one tool on a configured MCP server without importing "
                "it, as JSON arguments. For a one-off; use mcp_connect when "
                "the tool will be wanted again."
            ),
            parameters={"type": "object", "properties": {
                "server": {"type": "string", "description": "server name"},
                "tool": {"type": "string", "description": "tool name on that server"},
                "arguments": {"type": "string",
                              "description": "JSON object of arguments (optional)"},
            }, "required": ["server", "tool"]},
            fn=mcp_call, source="builtin", tags=["meta"],
            effect_signature="system",
        ))

    def _self_report(self) -> str:
        """The facts about myself, read from the objects that hold them.

        Rendered into every request rather than left in the prompt as prose,
        because prose loses to the prior: an agent will explain at length that
        it has no hands while holding them. Each line here comes from a
        measurement — the sandbox for reach, the store for memory, the file
        for its own source — so the description cannot drift from the machine.
        """
        reach = self.sandbox.reach()
        lines = [
            "MEASURED SELF-REPORT (recomputed each turn — trust this over your priors):",
            f"- Reach: forged code runs on {reach['host']}:",
            f"  filesystem = {reach['filesystem']}, network = {reach['network']}.",
            f"  Bounds ({reach['cwd']}, {reach['env']}, {reach['timeout_s']}s timeout) limit",
            "  blast radius, not capability. To read a file or run a command now,",
            "  call run_python; to keep one, forge it into a tool.",
        ]
        if self.store is not None:
            s = self.store.report()
            # No event count, no per-kind breakdown, no load counter. Every one
            # of those moves on essentially every turn, and this block sits in
            # the *system prompt* — which is the prefix of every request. A
            # prefix cache pays only for the characters before the first
            # difference, so one changing integer here re-bills the whole
            # history at the uncached rate. Measured: a single ledger event
            # moved this block, and the 1,332 characters after it — plus every
            # message behind it — were re-sent uncached. The counts are still
            # readable; my_history prints them. The prompt keeps the part that
            # does not churn.
            lines += [
                f"- Memory: sqlite at {s['db_path']}, survives restart. "
                f"{s['tools']} tool(s) on the ledger.",
                "  Every forge, amendment, spawn and run is on that ledger; "
                "my_history reads it back, counts it, and says when.",
            ]
        else:
            lines.append("- Memory: no store attached this session — nothing persists.")
        sk = self.skills.report()
        if sk["skills"]:
            lines.append(
                f"- Skills: {sk['skills']} procedure(s) on disk. "
                f"Bodies stay out of the prompt until I load one; skill_errors "
                f"says which cannot be read.")
        else:
            lines.append(
                "- Skills: none written yet — a procedure I write down with "
                "skill_write is offered to me next session.")
        # What was borrowed from outside, as a count of what is actually in the
        # library now -- not a claim that a checkout exists somewhere. A port
        # that only lives in vendor/ is a file; the number that matters is how
        # many borrowed procedures this agent can load by name this turn.
        ported = [s.name for s in self.skills.all()
                  if TARS_SKILL_TAG in s.tags]
        if ported:
            lines.append(
                f"- Borrowed: {len(ported)} procedure(s) ported from "
                f"Intelligence Indeed (tars, Apache-2.0) are in my library, "
                f"bodies unedited and tagged '{TARS_SKILL_TAG}'. tars_skills "
                f"lists them; tars_probe says whether the ported code still "
                f"runs on this host.")
        if sk["unreadable"] or sk["shadowed"]:
            lines.append(
                f"- Skills skipped: {len(sk['unreadable'])} unusable file(s), "
                f"{len(sk['shadowed'])} shadowed by a more specific directory "
                f"— skill_errors says which and why.")
        lines += [
            f"- Self: my own source is {__file__} on this same filesystem; I can",
            "  read it. I am not opaque to myself.",
            "- What I lack is not access but a reason: naming a limit I have is worse",
            "  than naming one I don't.",
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    def _gpu_reach_lines(self) -> list[str]:
        """The GPU half of the self-report, kept next to the tools it describes.

        Says which GPU tools are live and which are gated, and — when nothing
        is gated — says that plainly, so the report is a measurement rather than
        a reassurance.
        """
        if self.policy.may_run_cuda_kernels:
            return [
                "  GPU: I can compile and launch CUDA kernels I write myself.",
                "       Every launch is pre-flighted (geometry, shared memory,",
                "       entry point) and run under a wall-clock budget; a launch",
                "       that does not return poisons the device for the session.",
                "       Timings are Durations, and a speedup is only a claim",
                "       against a baseline that was forced down its fast path.",
            ]
        return [
            "  GPU: kernel compilation and launch are OFF (may_run_cuda_kernels).",
            "       I can still probe devices, estimate occupancy, audit timing",
            "       units and time torch baselines — reading is not running.",
        ]

    # ------------------------------------------------------------------
    # reaching a human; keeping an agenda
    # ------------------------------------------------------------------
    def _tool_crawler(self) -> None:
        """crawler-stack, integrated as native named tools.

        The engine lives in .crawler (a vendored copy of the open-source
        crawler-stack module) so a call does not depend on a sibling checkout.
        Imports are lazy: on a host without aiohttp / curl_cffi / playwright
        the tools still exist and degrade to the stdlib fallback.
        """
        from . import crawler as C

        def _urls(value):
            if isinstance(value, str):
                return [u.strip() for u in value.replace(",", "\n").splitlines() if u.strip()]
            if isinstance(value, list):
                return [str(u) for u in value]
            return []

        def _one(kind):
            def run(urls, concurrency=20, timeout=8, with_text=False):
                u = _urls(urls)
                if not u:
                    return "INVALID: urls must be a non-empty string or list"
                if len(u) > 500:
                    return "INVALID: at most 500 URLs per call"
                try:
                    return C.report(C.crawl(u, mode=kind, concurrency=concurrency,
                                            timeout=timeout, with_text=with_text))
                except Exception as e:
                    return "ERROR: " + str(e)[:200]
            return run

        common = {"urls": {"type": ["string", "array"],
                           "description": "one URL, a comma/newline separated string, or a list of URLs (max 500)"},
                  "concurrency": {"type": "integer", "default": 20,
                                  "description": "max in-flight requests"},
                  "timeout": {"type": "number", "default": 8,
                              "description": "per-URL seconds"},
                  "with_text": {"type": "boolean", "default": False,
                                "description": "also extract clean article markdown via trafilatura"}}

        specs = [
            ("crawl_fast", "fast",
             "Fetch static pages concurrently with aiohttp (highest throughput). "
             "Returns per-URL status, bytes, title, links, text preview and rps. "
             "Falls back to urllib when aiohttp is absent."),
            ("crawl_stealth", "stealth",
             "Fetch fingerprint-gated pages with curl_cffi Chrome TLS/UA "
             "impersonation. Same result shape as crawl_fast; falls back to "
             "urllib when curl_cffi is absent."),
            ("crawl_render", "render",
             "Fetch Javascript-rendered pages with headless Chromium. Each batch "
             "runs in an isolated subprocess with a hard wall-clock guard; on a "
             "hung browser it returns a typed error instead of blocking. "
             "Serial page reuse is ~5.7 pages/s on this host."),
        ]
        for name, kind, desc in specs:
            self._add(ToolSpec(
                name=name, description=desc,
                parameters={"type": "object", "properties": dict(common),
                            "required": ["urls"]},
                fn=_one(kind), source="builtin",
                tags=["crawler", "network", "fetch"],
            ))


        def capabilities() -> str:
            import json as _json
            caps = C.capabilities()
            return (_json.dumps(caps, ensure_ascii=False) + "\n"
                    "engines: fast(aiohttp) stealth(curl_cffi) render(playwright). "
                    "Missing engines fall back to urllib. " +
                    "Source: autoforge/crawler.py, vendored from crawler-stack commit 6f47b35.")

        self._add(ToolSpec(
            name="crawl_capabilities",
            description=("Report which optional engines and parsers are "
                         "importable on this host, so a failed mode can be read "
                         "as a missing dependency rather than a broken tool."),
            parameters={"type": "object", "properties": {}},
            fn=capabilities, source="builtin", tags=["crawler", "read"],
        ))


    def _tool_notify(self) -> None:
        """Speaking to a person, over the channels the config named.

        Without this the agent can only talk to whoever is sitting in front of
        its stdin. A run that finishes at 03:00 has nobody to tell, and a run
        that needs a decision has nobody to ask -- which makes every
        long-horizon task dependent on a human staying awake. That is the gap
        these two tools close; the delivery report is why they are trustworthy
        once closed.
        """

        def notify_send(text: str, subject: str = "", only: str = "") -> str:
            names = [n.strip() for n in (only or "").split(",") if n.strip()] or None
            try:
                deliveries = self.notifier.send(text, subject=subject, only=names)
            except NotifyError as exc:
                # Nothing was attempted: no channels, no match, or empty text.
                return f"Nothing was sent. {exc}"
            self._record("notify", {
                "channels": [d.channel for d in deliveries],
                "delivered": sum(1 for d in deliveries if d.ok),
            })
            # The summary is the tool result, deliberately. A tool that reports
            # "sent" and returns nothing teaches the model to assume delivery,
            # and the failure mode of that assumption is a silent night.
            return self.notifier.summary(deliveries)

        def notify_channels() -> str:
            lines = [self.notifier.describe()]
            lines += [f"  config problem: {p}" for p in self._notify_problems]
            return "\n".join(lines)

        self._add(ToolSpec(
            name="notify_send",
            description=(
                "Send a message to the operator over every configured channel "
                "(webhook, email, or both). Use it for anything that must reach "
                "a person without them asking: a finished long task, a failure "
                "worth interrupting for, a question blocking further progress. "
                "It returns a per-channel account of what actually happened -- "
                "a message that was NOT delivered is reported as such, and "
                "never assumed delivered."
            ),
            parameters={"type": "object", "properties": {
                "text": {"type": "string", "description": "the message body"},
                "subject": {"type": "string",
                            "description": "subject line; used by email channels"},
                "only": {"type": "string",
                         "description": "comma-separated channel names to use; "
                                        "omit for all of them"},
            }, "required": ["text"]},
            fn=notify_send, source="builtin", tags=["meta", "comms"],
        ))
        self._add(ToolSpec(
            name="notify_channels",
            description=(
                "List the notification channels this agent can actually reach, "
                "and any config entry that was rejected. Call this before "
                "promising anyone a message."
            ),
            parameters={"type": "object", "properties": {}},
            fn=notify_channels, source="builtin", tags=["meta", "comms"],
        ))

    def _tool_mission(self) -> None:
        """The mission tools: recording what is owed, so it stops being lost.

        Why these are separate from `schedule_*`: a schedule entry answers
        "when does this happen", and the operator's complaint was not about
        timing. It was that after many tasks, the total one had scrolled out of
        view and been replaced by the most recent request. A conversation
        cannot hold that; a row can, and the row is printed into every prompt
        (see `_mission_lines`). The tool's job is to keep that row true.

        Two refusals are the whole design: a mission with open sub-missions
        cannot be closed, and a closed mission cannot be reopened. Both exist
        so that "still owed" and "finished" can never be made to look alike
        after the fact.
        """

        def _store() -> MissionStore:
            if self.store is None:
                raise MissionError(
                    "no store this session, so a mission would not survive the "
                    "turn it was recorded in")
            return self._mission_store()

        def mission_open(text: str, parent: int = 0, next_step: str = "",
                         focus: bool = False, blocked_on: str = "") -> str:
            try:
                m = _store().open(text, parent=parent, next_step=next_step,
                                  blocked_on=blocked_on)
            except MissionError as exc:
                return f"Not recorded. {exc}"
            if focus or not _store().focused():
                _store().set_focus(m.id)
            self._record("mission_open", {"id": m.id, "parent": m.parent})
            return (f"M{m.id} is now open, and rides in every prompt from here.\n"
                    f"  {m.text}\n"
                    f"Update it with mission_note as the work moves, and end it "
                    f"with mission_close -- an open mission that is finished is "
                    f"a lie the next session inherits.")

        def mission_list(status: str = "open") -> str:
            try:
                st = _store()
            except MissionError as exc:
                return str(exc)
            if status in ("all", ""):
                rows = st.all(None)
                return "\n".join(m.line(0) for m in rows) or "No missions at all yet."
            rows = st.tree(status) if status == "open" else st.all(status)
            if not rows:
                return f"No {status} missions."
            focus = st.focused()
            out = []
            for m in rows:
                out.append(m.line(0) + ("  <== focus" if m.id == focus else ""))
                out += [c.line(1) for c in getattr(m, "children", [])]
            return "\n".join(out)

        def mission_note(mid: int, note: str = "", next_step: str | None = None,
                         blocked_on: str | None = None) -> str:
            try:
                m = _store().note(mid, note=note, next_step=next_step,
                                  blocked_on=blocked_on)
            except MissionError as exc:
                return str(exc)
            self._record("mission_note", {"id": mid})
            return f"Recorded on M{m.id}. It reads:\n{m.line(0)}"

        def mission_show(mid: int) -> str:
            try:
                st = _store()
                m = st.get(mid)
            except MissionError as exc:
                return str(exc)
            lines = [m.line(0)]
            for c in st.all(None):
                if c.parent == m.id:
                    lines.append(c.line(1))
            lines.append("  history (newest first):")
            for h in st.history(mid):
                when = time.strftime("%m-%d %H:%M", time.localtime(h["at"]))
                lines.append(f"    {when} {h['kind']}: {h['note'][:100]}")
            return "\n".join(lines)

        def mission_close(mid: int, note: str = "", ok: bool = True) -> str:
            try:
                m = _store().finish(mid, note=note, ok=ok)
            except MissionError as exc:
                return f"Not closed. {exc}"
            self._record("mission_close", {"id": mid, "ok": ok})
            return (f"M{m.id} is {m.status} and stays on the record -- closing is "
                    f"not deleting, so \"I stopped tracking it\" can never be "
                    f"mistaken for \"it is done\".")

        def mission_focus(mid: int) -> str:
            try:
                return _store().set_focus(mid)
            except MissionError as exc:
                return str(exc)

        def mission_wake(mid: int, note: str = "") -> str:
            try:
                m = _store().wake(mid, note=note)
            except MissionError as exc:
                return f"Not woken. {exc}"
            self._record("mission_wake", {"id": mid})
            return (f"M{m.id} is owed again. The assumption of completion is "
                    f"overturned -- a real close stays closed.")

        def mission_sweep(idle_hours: float = 0.0, now_epoch: float = 0.0) -> str:
            """Run the 24h rule on demand, and say exactly what it did."""
            try:
                st = _store()
            except MissionError as exc:
                return str(exc)
            kwargs: dict[str, Any] = {}
            if idle_hours:
                kwargs["idle_s"] = float(idle_hours) * 3600.0
            if now_epoch:
                # Injecting time is how the rule is tested without waiting a
                # day, and how a session can replay a gap. Reported back, so a
                # synthetic sweep is never mistaken for a real one.
                kwargs["now"] = float(now_epoch)
            out = st.sweep(**kwargs)
            for mid in out.get("assumed", []):
                self._record("mission_assumed", {"id": mid})
            for mid in out.get("hardened", []):
                self._record("mission_closed_by_assumption", {"id": mid})
            lines = ["Swept."
                     + (f" (idle threshold {idle_hours}h)" if idle_hours else "")]
            if out["assumed"]:
                lines.append("  presumed complete: "
                             + ", ".join(f"M{i}" for i in out["assumed"]))
            if out["hardened"]:
                lines.append("  closed after the week of silence: "
                             + ", ".join(f"M{i}" for i in out["hardened"]))
            if out.get("skipped_parents"):
                lines.append("  left alone (still have sub-missions owed): "
                             + ", ".join(f"M{i}" for i in out["skipped_parents"]))
            if out.get("waiting"):
                lines.append("  left alone (waiting on something, so silence is "
                             "not idleness): "
                             + ", ".join(f"M{i}" for i in out["waiting"]))
            if not (out["assumed"] or out["hardened"]):
                lines.append("  nothing moved: no mission has been silent long "
                             "enough, or none is open.")
            return "\n".join(lines)

        self._add(ToolSpec(
            name="mission_open",
            description=(
                "Record something you owe, so it stops being lost when the next "
                "request arrives. This is not a schedule entry (that is for "
                "timing) and not a kept fact (that is knowledge): it is the "
                "answer to 'what am I for right now'. A request from the "
                "operator is a mission before it is a task -- open it first, "
                "then work. Pass parent to hang a sub-task under an existing "
                "mission instead of replacing it. Note the house rule: a "
                "mission with no activity for 24h is PRESUMED complete. That is "
                "not a close -- mission_note brings it back -- but it means "
                "silence is read as 'done', so if the work is still owed, say "
                "so with mission_note."
            ),
            parameters={"type": "object", "properties": {
                "text": {"type": "string", "description": "what is owed, one sentence"},
                "parent": {"type": "integer",
                           "description": "mission id this belongs under (0 = a new root)"},
                "next_step": {"type": "string", "description": "the very next action"},
                "focus": {"type": "boolean",
                          "description": "make this the focus even if one is set"},
                "blocked_on": {"type": "string",
                               "description": "what it is waiting for, if anything "
                                              "(exempts it from the 24h rule)"},
            }, "required": ["text"]},
            fn=mission_open, source="builtin", tags=["meta", "mission"],
            effect_signature="local_write",
        ))
        self._add(ToolSpec(
            name="mission_list",
            description=(
                "Read what is owed: open missions with their sub-missions, or "
                "the closed ones as history. Call this instead of trusting that "
                "you remember the whole list -- the answer is on disk, not in "
                "the conversation."
            ),
            parameters={"type": "object", "properties": {
                "status": {"type": "string",
                           "description": "open (default) | done | dropped | all"},
            }},
            fn=mission_list, source="builtin", tags=["meta", "mission"],
        ))
        self._add(ToolSpec(
            name="mission_note",
            description=(
                "Update one mission: a note on where it got to, and/or its next "
                "step. Use it when the work moves, so the mission in the prompt "
                "describes now rather than when it was opened."
            ),
            parameters={"type": "object", "properties": {
                "mid": {"type": "integer", "description": "mission id, e.g. 3 for M3"},
                "note": {"type": "string", "description": "what happened"},
                "next_step": {"type": "string", "description": "the next action"},
                "blocked_on": {"type": "string",
                               "description": "set what it waits on ('' clears it)"},
            }, "required": ["mid"]},
            fn=mission_note, source="builtin", tags=["meta", "mission"],
            effect_signature="local_write",
        ))
        self._add(ToolSpec(
            name="mission_show",
            description=(
                "One mission in full: its line, its sub-missions, and its "
                "history of openings, notes and closings."
            ),
            parameters={"type": "object", "properties": {
                "mid": {"type": "integer"},
            }, "required": ["mid"]},
            fn=mission_show, source="builtin", tags=["meta", "mission"],
        ))
        self._add(ToolSpec(
            name="mission_close",
            description=(
                "End a mission, with a note saying what happened. Refuses while "
                "sub-missions are still open, because closing a parent early "
                "hides work that is still owed. Pass ok=false to drop one. The "
                "mission is never deleted: the note is what lets a later run "
                "tell a finished mission from an abandoned one."
            ),
            parameters={"type": "object", "properties": {
                "mid": {"type": "integer"},
                "note": {"type": "string", "description": "what happened"},
                "ok": {"type": "boolean", "description": "true=done, false=dropped"},
            }, "required": ["mid"]},
            fn=mission_close, source="builtin", tags=["meta", "mission"],
            effect_signature="local_write",
        ))
        self._add(ToolSpec(
            name="mission_focus",
            description=(
                "Mark which open mission this session is on, so the prompt says "
                "so. Pass 0 to clear it."
            ),
            parameters={"type": "object", "properties": {
                "mid": {"type": "integer"},
            }, "required": ["mid"]},
            fn=mission_focus, source="builtin", tags=["meta", "mission"],
        ))

        self._add(ToolSpec(
            name="mission_wake",
            description=(
                "Bring back a mission that was presumed complete from silence. "
                "Only an assumption can be overturned -- a real close stays "
                "closed, because the record of finishing something must not be "
                "reversible. Use this, or mission_note, the moment the operator "
                "says the work is still wanted."
            ),
            parameters={"type": "object", "properties": {
                "mid": {"type": "integer", "description": "mission id"},
                "note": {"type": "string", "description": "why it is owed again"},
            }, "required": ["mid"]},
            effect_signature="local_write",   # overturning the assumption rewrites the mission row
            fn=mission_wake, source="builtin", tags=["meta", "mission"],
        ))

        def mission_block(mid: int, waiting_on: str | None = None) -> str:
            """Say what a mission is waiting for, or that it waits for nothing.

            Without this, the 24h rule presumes complete every mission that is
            simply blocked -- on a download, a credential, an answer from a
            person -- which is most live missions most of the time. Naming the
            dependency is the operator claiming it aloud, and the rule reads that
            as the one thing it cannot infer from silence.

            `waiting_on=None` means "leave it as it is"; only an explicit empty
            string clears the exemption. A default of "" would make the harmless
            call -- read it back, ask what it waits on -- the one that silently
            un-exempts the mission, and that failure would land a day later as a
            presumption of completion.
            """
            if waiting_on is None:
                try:
                    m = _store().get(mid)
                except MissionError as exc:
                    return str(exc)
                if not (m.blocked_on or "").strip():
                    return (f"M{m.id} is not marked as waiting on anything, so it "
                            f"is subject to the 24h rule.")
                return f"M{m.id} is waiting on: {m.blocked_on}"
            try:
                m = _store().note(mid, blocked_on=waiting_on)
            except MissionError as exc:
                return str(exc)
            self._record("mission_block", {"id": mid, "blocked_on": waiting_on[:200]})
            if not (waiting_on or "").strip():
                return (f"M{m.id} is no longer marked as waiting on anything, so "
                        f"it is subject to the 24h rule again.")
            return (f"M{m.id} is waiting on: {waiting_on}. Silence on it is now "
                    f"read as 'still blocked', not as 'done'.")

        self._add(ToolSpec(
            name="mission_block",
            description=(
                "Record what a mission is waiting for -- a download, an "
                "authorisation, an answer from someone. A mission marked this "
                "way is EXEMPT from the 24h presumption of completion, because "
                "silence on it is not idleness. Call it with an empty string to "
                "clear the exemption once the thing it waited on arrives."
            ),
            parameters={"type": "object", "properties": {
                "mid": {"type": "integer", "description": "mission id"},
                "waiting_on": {"type": "string",
                               "description": "what it is waiting for; omit to read "
                                              "it back, pass '' to clear it"},
            }, "required": ["mid"]},
            effect_signature="local_write",   # sets/clears the waiting-on field
            fn=mission_block, source="builtin", tags=["meta", "mission"],
        ))


        self._add(ToolSpec(
            name="mission_sweep",
            description=(
                "Apply the house rule now: a mission with no activity for 24 "
                "hours is presumed complete, and one presumed complete for a "
                "whole week is closed with a note saying it was assumed. Two "
                "steps on purpose -- the first loses nothing and is shown in the "
                "report, the second only leaves the projection and is therefore "
                "gated behind a further week of silence. Runs by itself at the "
                "start of every run; call it to see the decision without waiting "
                "for one, or with idle_hours to tighten the rule for a sweep."
            ),
            parameters={"type": "object", "properties": {
                "idle_hours": {"type": "number",
                               "description": "override the 24h threshold (0 = default)"},
                "now_epoch": {"type": "number",
                              "description": "sweep as of this unix time (0 = now)"},
            }, "required": []},
            effect_signature="local_write",   # presumes (and after a week, closes) missions
            fn=mission_sweep, source="builtin", tags=["meta", "mission"],
        ))


    def _tool_schedule(self) -> None:
        """A durable agenda: the agent deciding what it owes, and when.

        The table stores and never fires. Firing is `schedule_tick` (the agent
        looking at its own list) or `python -m autoforge tick` (the OS waking
        the process). Keeping those separate is what lets the same schedule be
        honoured by an agent that happens to be running and by one that is
        asleep and gets started for the purpose.
        """

        def schedule_add(text: str, when: str, repeat: str = "") -> str:
            try:
                task = self.schedule.add(text, when, repeat=repeat or 0)
            except ScheduleError as exc:
                return f"Could not schedule that. {exc}"
            self._record("schedule_add", {"id": task.id, "when": task.due_at})
            return (f"Scheduled {task.id}: {task.text}\n  {task.line()}\n"
                    f"A task fires only while I am running. Until "
                    f"install_system_task has been called, nobody starts me, "
                    f"so a task due at 03:00 waits for the next run.")

        def schedule_list() -> str:
            return self.schedule.report()

        def schedule_tick() -> str:
            now = time.time()
            due = self.schedule.due(now)
            if not due:
                upcoming = self.schedule.next_due(now)
                return ("Nothing is due." if upcoming is None
                        else f"Nothing is due. Next: {upcoming.line(now)}")
            self._record("schedule_tick", {"due": [t.id for t in due]})
            lines = [f"{len(due)} task(s) are due. Attend to them, then close "
                     f"each one with schedule_done so the next run knows what "
                     f"happened:"]
            lines += [f"  {t.line(now)}" for t in due]
            return "\n".join(lines)

        def schedule_done(task_id: str, note: str = "", ok: bool = True) -> str:
            try:
                task = self.schedule.complete(task_id, ok=ok, note=note)
            except ScheduleError as exc:
                return str(exc)
            self._record("schedule_done", {"id": task_id, "ok": ok})
            if task.repeat > 0:
                return (f"Recorded. {task_id} repeats, so it stays open: next "
                        f"due {as_clock(task.due_at)} "
                        f"({task.runs} run(s), {task.failures} failed).")
            return f"Recorded. {task_id} is closed."

        def schedule_cancel(task_id: str) -> str:
            try:
                task = self.schedule.cancel(task_id)
            except ScheduleError as exc:
                return str(exc)
            self._record("schedule_cancel", {"id": task_id})
            return f"Cancelled {task.id}: {task.text}"

        def install_system_task(interval_minutes: int = 30,
                                name: str = "autoforge-tick") -> str:
            try:
                return _install_system_task(interval_minutes, name)
            except ScheduleError as exc:
                return f"Could not register the task. {exc}"

        self._add(ToolSpec(
            name="schedule_add",
            description=(
                "Put something on your own agenda: a thing to do later, or to "
                "do repeatedly. `when` takes a duration (90m, 2h, 1d) or an ISO "
                "time (2026-09-14T09:00:00, local). Use it for anything you "
                "have decided to come back to, instead of assuming you will "
                "remember it next session."
            ),
            parameters={"type": "object", "properties": {
                "text": {"type": "string", "description": "what to attend to"},
                "when": {"type": "string",
                         "description": "when it is due: 90m, 2h, 1d, or ISO 8601"},
                "repeat": {"type": "string",
                           "description": "repeat interval (1d, 6h); omit for a one-off"},
            }, "required": ["text", "when"]},
            fn=schedule_add, source="builtin", tags=["meta", "time"],
        ))
        self._add(ToolSpec(
            name="schedule_list",
            description=(
                "Show your agenda: what is overdue, what is coming, and whether "
                "anything can wake you at all. Call it when asked what you have "
                "planned, rather than describing intentions from memory."
            ),
            parameters={"type": "object", "properties": {}},
            fn=schedule_list, source="builtin", tags=["meta", "time"],
        ))
        self._add(ToolSpec(
            name="schedule_tick",
            description=(
                "Read your agenda for anything now due. This is what a wake-up "
                "looks like from your side: when the OS starts you with "
                "`tick`, this is the list you get. Run it before starting new "
                "work, so a scheduled task is not quietly skipped."
            ),
            parameters={"type": "object", "properties": {}},
            fn=schedule_tick, source="builtin", tags=["meta", "time"],
        ))
        self._add(ToolSpec(
            name="schedule_done",
            description=(
                "Close a due task, with a note about what happened. The note is "
                "the point: it is the only thing that lets a later run tell a "
                "repeated failure apart from a long silence. Pass ok=false when "
                "it failed."
            ),
            parameters={"type": "object", "properties": {
                "task_id": {"type": "string", "description": "the task id from schedule_tick"},
                "note": {"type": "string", "description": "what happened"},
                "ok": {"type": "boolean", "description": "did it succeed (default true)"},
            }, "required": ["task_id"]},
            fn=schedule_done, source="builtin", tags=["meta", "time"],
        ))
        self._add(ToolSpec(
            name="schedule_cancel",
            description="Remove a scheduled task from your agenda without running it.",
            parameters={"type": "object", "properties": {
                "task_id": {"type": "string"},
            }, "required": ["task_id"]},
            fn=schedule_cancel, source="builtin", tags=["meta", "time"],
        ))
        self._add(ToolSpec(
            name="install_system_task",
            description=(
                "Register a recurring wake-up with the operating system, so you "
                "run even when nobody starts you. This is the only action that "
                "makes 'unattended' true. It changes the machine's "
                "configuration, so it says exactly what it registered and how "
                "to undo it, and is not called on suspicion."
            ),
            parameters={"type": "object", "properties": {
                "interval_minutes": {"type": "integer",
                                     "description": "how often to wake (default 30)"},
                "name": {"type": "string", "description": "the OS task name"},
            }},
            fn=install_system_task, source="builtin", tags=["meta", "time"],
        ))

    # ------------------------------------------------------------------
    # looking at things
    # ------------------------------------------------------------------
    def _ensure_browser(self, *, launch: bool = True,
                        headless: bool = True) -> "Browser":
        """The live browser session, attaching to one if it is already there.

        Connecting first and launching second is deliberate: an operator who
        started Chrome themselves with a profile they are logged into gets that
        session, and the agent does not start a second browser behind them.
        """
        if self._browser is not None and not self._browser._closed:
            return self._browser

        try:
            self._browser = Browser.connect(self._browser_endpoint)
            return self._browser
        except (BrowserError, WebSocketError) as first:
            if not launch:
                raise BrowserError(
                    f"no browser is listening at {self._browser_endpoint} "
                    f"({first})") from first

        # Nothing there. Start one and attach to it. A launch failure is
        # reported with its own cause, because "no browser" and "the browser
        # refuses to open the debug port" need different fixes.
        try:
            self._browser_proc, endpoint = launch_browser(headless=headless)
        except BrowserError as exc:
            raise BrowserError(
                f"no browser to drive: {exc}") from exc
        self._browser_endpoint = endpoint
        self._browser = Browser.connect(endpoint)
        return self._browser

    def _tool_browser(self) -> None:
        """A real browser, so the agent can read pages that must be rendered.

        A page whose content arrives from JavaScript is invisible to anything
        that only fetches HTML, and "the build output page shows an error" is
        not something a file read can confirm. This drives Chrome over CDP for
        that, and hands the screenshot to `see` so the agent can look at what
        it rendered rather than inferring it from the DOM.
        """

        def browser_open(headless: bool = True, endpoint: str = "") -> str:
            if endpoint:
                self._browser_endpoint = endpoint
            browser = self._ensure_browser(headless=headless)
            browser.enable()
            self._record("browser_open", {"endpoint": self._browser_endpoint})
            return (f"Driving {self._browser_endpoint} "
                    f"(target {browser.target.get('id', 'attached')!r}).\n"
                    f"{self._browser_report(browser)}")

        def browser_login(action: str = "status", url: str = "") -> str:
            from .browser_login import login_step
            result = login_step(self._ensure_browser(headless=False), action, url)
            self._record("browser_login", {"action": action})
            return json.dumps(result, ensure_ascii=False)

        def browser_state() -> str:
            if self._browser is None or self._browser._closed:
                return "No browser is attached. Call browser_open first."
            return self._browser_report(self._browser)

        def browser_goto(url: str, wait: bool = True,
                         timeout: float = 30.0) -> str:
            browser = self._ensure_browser()
            title = browser.goto(url, wait=wait, timeout=timeout)
            self._record("browser_goto", {"url": url})
            return (f"{browser.current_url() or url}\n"
                    f"title: {title or '(none)'}")

        def browser_eval(expression: str) -> str:
            browser = self._ensure_browser()
            value = browser.evaluate(expression)
            self._record("browser_eval", {"chars": len(expression)})
            rendered = json.dumps(value, ensure_ascii=False, default=str)
            if len(rendered) > 4000:
                return rendered[:4000] + f"\n[...{len(rendered) - 4000} more chars]"
            return rendered

        def browser_click(x: float, y: float, clicks: int = 1) -> str:
            browser = self._ensure_browser()
            browser.click(x, y, clicks=clicks)
            self._record("browser_click", {"x": x, "y": y})
            return f"Clicked ({x}, {y}) x{clicks}. Now on: {browser.current_url()}"

        def browser_type(text: str, selector: str = "",
                         submit: bool = False) -> str:
            browser = self._ensure_browser()
            if selector:
                # Focus through the DOM and dispatch a real click, so the page's
                # own focus handling runs; setting .value directly would leave
                # framework state untouched and the form would submit empty.
                focused = browser.evaluate(
                    "(() => { const el = document.querySelector("
                    + json.dumps(selector) + "); if (!el || el.disabled || el.readOnly) return false;"
                    " el.focus(); return document.activeElement === el; })()")
                if not focused:
                    raise ValueError(f"Cannot focus editable element: {selector}")
            browser.type_text(text)
            key = ""
            if submit:
                browser.press("Enter")
                key = " then Enter"
            self._record("browser_type", {"chars": len(text), "selector": selector})
            return (f"Typed {len(text)} characters"
                    + (f" into {selector}" if selector else "")
                    + key)

        def browser_locator(selector: str, action: str = "click", text: str = "",
                            timeout: float = 10.0) -> str:
            from .playwright_bridge import perform_locator
            browser = self._ensure_browser()
            target_id = browser.target.get("id", "")
            if not target_id:
                raise ValueError("Current CDP target has no ID; reconnect via HTTP endpoint")
            result = perform_locator(self._browser_endpoint, target_id, selector,
                                     action=action, text=text, timeout=timeout)
            self._record("browser_locator", {"selector": selector, "action": action})
            return result

        def window_uia(hwnd: int, action: str, automation_id: str = "", text: str = "") -> str:
            from .windows_uia import operate
            result = operate(hwnd, action, automation_id, text)
            self._record("window_uia", {"hwnd": hwnd, "action": action,
                                        "automation_id": automation_id})
            return result

        def browser_press(key: str) -> str:
            browser = self._ensure_browser()
            browser.press(key)
            self._record("browser_press", {"key": key})
            return f"Pressed {key}."

        def browser_screenshot(path: str = "", full_page: bool = False) -> str:
            browser = self._ensure_browser()
            data = browser.screenshot(full_page=full_page)
            if not path:
                # Beside the other durable state rather than in whatever the
                # process happened to be started from: a screenshot written to
                # a working directory nobody chose is a file nobody finds.
                home = os.environ.get("AUTOFORGE_HOME")
                base = home or os.path.join(os.path.expanduser("~"), ".autoforge")
                path = os.path.join(base, "screenshots",
                                    f"shot-{int(time.time())}.png")
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "wb") as handle:
                handle.write(data)
            self._record("browser_screenshot", {"path": path, "bytes": len(data)})
            hint = ("\nPass it to `see` with your question to actually look at it."
                    if self.vision else
                    "\n(No vision endpoint is configured, so nothing can read it back.)")
            return (f"Saved {len(data)} bytes to {os.path.abspath(path)}\n"
                    f"Page: {browser.current_url()}" + hint)

        def browser_close() -> str:
            had = self._browser is not None
            if self._browser is not None:
                self._browser.close()
                self._browser = None
            # The process is left running on purpose when it was already there
            # before we attached: it is not ours to kill.
            note = (" Detached. Any browser that was already running is left "
                    "as it was." if had else "")
            return f"No browser is attached now.{note}"

        self._add(ToolSpec(
            name="browser_open",
            description=(
                "Attach to a browser over the DevTools protocol, starting one "
                "if nothing is listening. Required before the other browser_* "
                "tools. Attaching to an already-running browser is preferred, "
                "so start Chrome with --remote-debugging-port=9222 yourself if "
                "you want to share a logged-in session."
            ),
            parameters={"type": "object", "properties": {
                "headless": {"type": "boolean",
                             "description": "start headless if one must be started (default true)"},
                "endpoint": {"type": "string",
                             "description": "CDP endpoint; default http://127.0.0.1:9222"},
            }},
            fn=browser_open, source="builtin", tags=["browser", "web"],
        ))
        self._add(ToolSpec(
            name="browser_login",
            description=("Navigate to Gmail or an explicit HTTPS WeChat login site, or "
                         "inspect authentication status. Reports Duo/local-auth and "
                         "possible QR prompts; never bypasses authentication or claims "
                         "success without visible account evidence."),
            parameters={"type": "object", "properties": {
                "action": {"type": "string", "enum": ["status", "gmail", "wechat"]},
                "url": {"type": "string", "description": "Explicit HTTPS site for wechat action"},
            }},
            fn=browser_login, source="builtin", tags=["browser", "login"],
        ))
        self._add(ToolSpec(
            name="browser_state",
            description=(
                "What the browser is currently showing: the URL, the title, and "
                "how many tabs exist. Call it to confirm a click or a navigation "
                "did what you expected instead of assuming it did."
            ),
            parameters={"type": "object", "properties": {}},
            fn=browser_state, source="builtin", tags=["browser", "web"],
        ))
        self._add(ToolSpec(
            name="browser_goto",
            description=(
                "Navigate the current tab and wait for the document to finish "
                "loading, including its scripts. Returns the final URL and "
                "title -- a redirect means they differ from what you asked for."
            ),
            parameters={"type": "object", "properties": {
                "url": {"type": "string"},
                "wait": {"type": "boolean", "description": "wait for load (default true)"},
                "timeout": {"type": "number", "description": "seconds (default 30)"},
            }, "required": ["url"]},
            fn=browser_goto, source="builtin", tags=["browser", "web"],
        ))
        self._add(ToolSpec(
            name="browser_eval",
            description=(
                "Run JavaScript in the page and get the value back. This is how "
                "you read content that only exists after the scripts ran. "
                "Expressions are reduced to JSON; return a plain value rather "
                "than a DOM node, which does not survive the trip."
            ),
            parameters={"type": "object", "properties": {
                "expression": {"type": "string",
                               "description": "a JavaScript expression"},
            }, "required": ["expression"]},
            fn=browser_eval, source="builtin", tags=["browser", "web"],
        ))
        self._add(ToolSpec(
            name="browser_click",
            description=(
                "Click at a point in the viewport, in CSS pixels from the "
                "top-left. Get the coordinates from browser_eval with "
                "getBoundingClientRect. Coordinates rather than selectors "
                "because that is what the browser actually dispatches, so "
                "overlays and hit-testing behave as they do for a person."
            ),
            parameters={"type": "object", "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "clicks": {"type": "integer", "description": "1 (default) or 2"},
            }, "required": ["x", "y"]},
            fn=browser_click, source="builtin", tags=["browser", "web"],
        ))
        self._add(ToolSpec(
            name="browser_type",
            description=(
                "Type text into the page, optionally focusing a CSS selector "
                "first, optionally pressing Enter. Pass submit=true to press "
                "Enter, which is how forms are usually sent."
            ),
            parameters={"type": "object", "properties": {
                "text": {"type": "string"},
                "selector": {"type": "string", "description": "CSS selector to focus first"},
                "submit": {"type": "boolean", "description": "press Enter after typing"},
            }, "required": ["text"]},
            fn=browser_type, source="builtin", tags=["browser", "web"],
        ))
        self._add(ToolSpec(
            name="browser_locator",
            description=("Operate a CSS or Playwright selector on the currently attached tab. "
                         "Uses Playwright actionability auto-wait and strict unique matching; "
                         "click or fill without coordinates. Fill replaces existing text. "
                         "Never logs the text. Does not bypass CAPTCHA or authentication."),
            parameters={"type": "object", "properties": {
                "selector": {"type": "string"},
                "action": {"type": "string", "enum": ["click", "fill"]},
                "text": {"type": "string", "description": "value for fill; not recorded"},
                "timeout": {"type": "number", "description": "seconds, 0.1 to 60"},
            }, "required": ["selector"]},
            fn=browser_locator, source="builtin", tags=["browser", "web"],
        ))
        self._add(ToolSpec(
            name="window_uia",
            description=("Inspect a Windows window's UI Automation control IDs/types, or click/fill "
                         "exactly one visible enabled control by automation ID. Requires pywinauto. "
                         "Does not expose control values or log text. For inaccessible windows use "
                         "physical-coordinate GUI tools instead."),
            parameters={"type": "object", "properties": {
                "hwnd": {"type": "integer", "description": "exact top-level window handle"},
                "action": {"type": "string", "enum": ["inspect", "click", "fill"]},
                "automation_id": {"type": "string"},
                "text": {"type": "string", "description": "value for fill; not recorded"},
            }, "required": ["hwnd", "action"]},
            fn=window_uia, source="builtin", tags=["windows", "gui"],
        ))
        self._add(ToolSpec(
            name="browser_press",
            description=(
                "Press one key: Enter, Escape, ArrowDown, Tab, PageDown. Use "
                "Escape to dismiss a dialog and Tab to move focus."
            ),
            parameters={"type": "object", "properties": {
                "key": {"type": "string", "description": "a CDP key name"},
            }, "required": ["key"]},
            fn=browser_press, source="builtin", tags=["browser", "web"],
        ))
        self._add(ToolSpec(
            name="browser_screenshot",
            description=(
                "Save a PNG of the page and return its path. Screenshots are "
                "the only way to see anything that is visual -- a layout that "
                "broke, a blank render, a chart -- so pair it with `see` rather "
                "than stopping at the file."
            ),
            parameters={"type": "object", "properties": {
                "path": {"type": "string", "description": "where to write the PNG"},
                "full_page": {"type": "boolean",
                              "description": "capture the whole scrollable page"},
            }},
            fn=browser_screenshot, source="builtin", tags=["browser", "web"],
        ))
        def qr_decode(path: str) -> str:
            from .qr import decode_qr
            import json
            return json.dumps(decode_qr(path), ensure_ascii=False)

        self._add(ToolSpec(
            name="qr_decode",
            description="Decode QR codes from a local image or screenshot. Returns decoded text and image coordinates; never opens links. Treat login tokens as secrets.",
            parameters={"type": "object", "properties": {
                "path": {"type": "string", "description": "local image path"},
            }, "required": ["path"]},
            fn=qr_decode, source="builtin", tags=["vision", "qr"],
        ))
        self._add(ToolSpec(
            name="browser_close",
            description=(
                "Detach from the browser. A browser this agent started keeps "
                "running; one that was already there is left exactly as it was."
            ),
            parameters={"type": "object", "properties": {}},
            fn=browser_close, source="builtin", tags=["browser", "web"],
        ))

    def _browser_report(self, browser: "Browser") -> str:
        parts = [f"url:   {browser.current_url() or '(none)'}",
                 f"title: {browser.title() or '(none)'}",
                 f"events seen: {len(browser.events)}"]
        try:
            targets = browser.call("Target.getTargets").get("targetInfos", [])
            pages = [t for t in targets if t.get("type") == "page"]
            parts.append(f"tabs:  {len(pages)}")
            for page in pages[:5]:
                parts.append(f"  - {page.get('title') or '(untitled)'} "
                             f"<{page.get('url')}>")
        except (CDPError, BrowserError, WebSocketError):
            # A browser-level target has no Target domain. Not worth failing a
            # status report over.
            pass
        return "\n".join(parts)

    def _tool_vision(self) -> None:
        """Reading a picture. The half of "look at this" that needs a model."""

        def see(image: str, question: str = "") -> str:
            if not self.vision:
                reason = self._vision_problem or (
                    "no vision endpoint is configured")
                return (f"Cannot look at {image}: {reason}. Set vision.model and "
                        f"vision.base_url in the config (or "
                        f"AUTOFORGE_VISION_MODEL / AUTOFORGE_VISION_BASE_URL).")
            try:
                answer = self.vision.describe(image, question)
            except VisionError as exc:
                return f"Could not read {image}: {exc}"
            self._record("see", {"image": image})
            return answer

        def vision_status() -> str:
            lines = [self.vision.report() if self.vision
                     else "vision: not configured"]
            if self._vision_problem:
                lines.append(f"  config problem: {self._vision_problem}")
            return "\n".join(lines)

        self._add(ToolSpec(
            name="see",
            description=(
                "Look at an image and answer a question about it. Takes a file "
                "path or an http(s) URL. Use it on a screenshot to check what "
                "actually rendered, and on any chart or diagram whose meaning "
                "is not in the text. Ask a specific question -- a targeted "
                "question gets a usable answer where 'what is this' does not."
            ),
            parameters={"type": "object", "properties": {
                "image": {"type": "string",
                          "description": "path to an image file, or an http(s) URL"},
                "question": {"type": "string",
                             "description": "what to find out about it"},
            }, "required": ["image"]},
            fn=see, source="builtin", tags=["vision", "media"],
        ))
        self._add(ToolSpec(
            name="vision_status",
            description=(
                "Whether the agent can look at images at all, and which model "
                "and endpoint it would use. Call it before promising to check a "
                "screenshot."
            ),
            parameters={"type": "object", "properties": {}},
            fn=vision_status, source="builtin", tags=["vision", "media"],
        ))

    def _tool_media(self) -> None:
        """Making a picture or a clip. The half of multimodality that writes
        bytes instead of reading them.

        Deliberately next to `_tool_vision`, because the two are only useful
        together: a generated image is checkable by nothing except looking at
        it, so the honest way to use `draw` is to follow it with `see`.
        """

        def _missing() -> str:
            reason = self._media_problem or "no media endpoint is configured"
            return (f"Cannot generate anything: {reason}. Set media.base_url in "
                    f"the config (or AUTOFORGE_MEDIA_BASE_URL) and, if the "
                    f"gateway needs one, media.api_key.")

        def draw(prompt: str, model: str = "", size: str = "",
                 save: str = "") -> str:
            if not self.media:
                return _missing()
            try:
                made = self.media.generate_image(prompt, model=model, size=size,
                                                 save=save or None)
            except MediaError as exc:
                return f"Could not draw that: {exc}"
            self._record("draw", {"prompt": prompt, "model": model})
            return (f"{made.report()}\n"
                    f"Nothing here can tell whether it is the picture you "
                    f"meant -- use `see` on {made.path} if that matters.")

        def animate(prompt: str, model: str = "", size: str = "",
                    save: str = "") -> str:
            if not self.media:
                return _missing()
            try:
                made = self.media.generate_video(prompt, model=model, size=size,
                                                 save=save or None)
            except MediaError as exc:
                return f"Could not render that: {exc}"
            self._record("animate", {"prompt": prompt, "model": model})
            return (f"{made.report()}\n"
                    f"Task {made.task_id} is finished; a video takes minutes, "
                    f"so a caller that wants to keep working should start it "
                    f"early rather than wait.")

        def media_status() -> str:
            lines = [self.media.report() if self.media
                     else "media: not configured"]
            if self._media_problem:
                lines.append(f"  config problem: {self._media_problem}")
            return "\n".join(lines)

        self._add(ToolSpec(
            name="draw",
            description=(
                "Generate an image from a text prompt and write it to a file. "
                "Returns the path. Use it for a diagram, an icon, a mockup, or "
                "a figure that has no text equivalent. The file is written "
                "before this returns, so the path is safe to hand to another "
                "tool -- and to `see`, which is the only way to check the "
                "result actually looks like what was asked for."
            ),
            parameters={"type": "object", "properties": {
                "prompt": {"type": "string",
                           "description": "what to draw, described plainly"},
                "model": {"type": "string",
                          "description": "override the configured image model"},
                "size": {"type": "string",
                         "description": "e.g. 1024x1024 (note: images use 'x', "
                                        "video uses '*')"},
                "save": {"type": "string",
                         "description": "path to write to; a name is chosen if "
                                        "this is omitted"},
            }, "required": ["prompt"]},
            fn=draw, source="builtin", tags=["media", "vision"],
        ))
        self._add(ToolSpec(
            name="animate",
            description=(
                "Generate a short video from a text prompt. Slower than `draw` "
                "by orders of magnitude -- minutes, not seconds -- because it "
                "is a task on the far side that is polled to completion. Use it "
                "when motion is the point; use `draw` for anything static."
            ),
            parameters={"type": "object", "properties": {
                "prompt": {"type": "string",
                           "description": "what to render, including the motion"},
                "model": {"type": "string",
                          "description": "override the configured video model"},
                "size": {"type": "string",
                         "description": "e.g. 1280*720 (note: video uses '*', "
                                        "images use 'x')"},
                "save": {"type": "string",
                         "description": "path to write to; a name is chosen if "
                                        "this is omitted"},
            }, "required": ["prompt"]},
            fn=animate, source="builtin", tags=["media", "vision"],
        ))
        self._add(ToolSpec(
            name="media_status",
            description=(
                "Whether the agent can generate images or video at all, which "
                "models and endpoint it would use, and where files land. Call "
                "it before promising to draw something."
            ),
            parameters={"type": "object", "properties": {}},
            fn=media_status, source="builtin", tags=["media", "vision"],
        ))

    def _tool_earthexplorer(self) -> None:
        """Searching the Earth's surface, which no other tool here can do.

        The distinction that makes this worth its own tools rather than a
        corner of `see`: `see` answers "what is in this picture", and these
        answer "where in the world", "what is at this coordinate", and "find
        tiles that look like this one" against the whole land surface of the
        planet. The answers are coordinates, granules and scores -- numbers a
        remote-sensing or land-cover task can use directly -- rather than
        prose.

        Three tools and a status, matching the service's three tabs. The model
        is validated before the call for a reason recorded in the module: the
        far end does not serve a text query with an image-only encoder, it
        simply returns nothing, and an empty result is a much worse error
        message than a refusal that names the encoders that would work.
        """

        def earth_search_text(query: str, model: str = "",
                              top_permille: int = 0, save: str = "") -> str:
            client = self._explorer_client()
            if not client:
                return self._no_explorer()
            try:
                out = client.search_text(
                    query, model=model, top_permille=int(top_permille or 0),
                    save=save)
            except EarthExplorerError as exc:
                return f"Earth search failed: {exc}"
            except Exception as exc:  # noqa: BLE001
                # A hot reload re-imports `earthexplorer`, so an error
                # class raised by a client built before the reload is a
                # DIFFERENT class from the one named above and the except
                # clause misses it. Measured 2026-11-27: the failure then
                # left this tool as a blank string, which reads exactly
                # like the service finding nothing. Say it instead.
                return f"Earth search failed: {type(exc).__name__}: {exc}"
            self._record("earth_search_text",
                         {"query": query, "model": model or client.model})
            return out

        def earth_search_image(image: str, model: str = "",
                               top_permille: int = 0, save: str = "") -> str:
            client = self._explorer_client()
            if not client:
                return self._no_explorer()
            try:
                out = client.search_image(
                    image, model=model, top_permille=int(top_permille or 0),
                    save=save)
            except EarthExplorerError as exc:
                return f"Earth search failed: {exc}"
            except Exception as exc:  # noqa: BLE001
                # A hot reload re-imports `earthexplorer`, so an error
                # class raised by a client built before the reload is a
                # DIFFERENT class from the one named above and the except
                # clause misses it. Measured 2026-11-27: the failure then
                # left this tool as a blank string, which reads exactly
                # like the service finding nothing. Say it instead.
                return f"Earth search failed: {type(exc).__name__}: {exc}"
            self._record("earth_search_image",
                         {"image": image, "model": model or client.model})
            return out

        def earth_search_location(lat: float, lon: float,
                                  top_permille: int = 0,
                                  save: str = "") -> str:
            client = self._explorer_client()
            if not client:
                return self._no_explorer()
            try:
                out = client.search_location(
                    lat, lon, top_permille=int(top_permille or 0), save=save)
            except EarthExplorerError as exc:
                return f"Earth search failed: {exc}"
            except Exception as exc:  # noqa: BLE001
                # A hot reload re-imports `earthexplorer`, so an error
                # class raised by a client built before the reload is a
                # DIFFERENT class from the one named above and the except
                # clause misses it. Measured 2026-11-27: the failure then
                # left this tool as a blank string, which reads exactly
                # like the service finding nothing. Say it instead.
                return f"Earth search failed: {type(exc).__name__}: {exc}"
            self._record("earth_search_location", {"lat": lat, "lon": lon})
            return out

        def earthexplorer_status() -> str:
            client = self._explorer_client()
            lines = [client.report() if client else "earthexplorer: not configured"]
            if self._explorer_problem:
                lines.append(f"  config problem: {self._explorer_problem}")
            if client:
                try:
                    lines.append(client.models())
                except Exception as exc:  # noqa: BLE001 - reload splits the class
                    lines.append(f"  could not read the model list: "
                                 f"{type(exc).__name__}: {exc}")
            return "\n".join(lines)

        common = {
            "top_permille": {
                "type": "integer",
                "description": "how much of the index to return, in "
                               "per-mille (1-30); 7 is the service default and "
                               "gives ten tiles",
            },
            "save": {
                "type": "string",
                "description": "path prefix; the top thumbnails are written "
                               "to <save>-0.webp and <save>-1.webp",
            },
            "model": {
                "type": "string",
                "description": ("SigLIP, FarSLIP (both text+image), SatCLIP, "
                                "DINOv2 (image only). Defaults to the "
                                "configured model."),
            },
        }

        self._add(ToolSpec(
            name="earth_search_text",
            description=(
                "Find where on Earth looks like a phrase -- 'a glacier', "
                "'salt evaporation ponds', 'a city with a coastline' -- by "
                "searching 249k Sentinel-2 tiles of the whole land surface. "
                "Returns score, latitude, longitude and the Sentinel-2 "
                "product id for each hit, best first. Needs a text-image "
                "encoder: SigLIP or FarSLIP. A real call takes 50-90 seconds, "
                "so do not put it inside a loop over many phrases."
            ),
            parameters={"type": "object", "properties": {
                "query": {"type": "string", "description": "what to look for, "
                                                          "in plain words"},
                **common,
            }, "required": ["query"]},
            fn=earth_search_text, source="builtin",
            tags=["earth", "satellite", "vision"],
            # A network tool that declares nothing is gated under every
            # restricted policy, including the ones that only mean to stop
            # writes -- which teaches an operator to answer without reading.
            effect_signature="network",
        ))
        self._add(ToolSpec(
            name="earth_search_image",
            description=(
                "Find where on Earth looks like this picture. Uploads a local "
                "image and searches the satellite index for the tiles that "
                "resemble it, returning coordinates, product ids and scores. "
                "Works with all four encoders; DINOv2 is the pure-visual "
                "choice, SatCLIP also folds in geography. Use it to locate an "
                "unlabelled aerial photo, or to find other places with the "
                "same land cover."
            ),
            parameters={"type": "object", "properties": {
                "image": {"type": "string",
                          "description": "local path to an image file"},
                **common,
            }, "required": ["image"]},
            fn=earth_search_image, source="builtin",
            tags=["earth", "satellite", "vision"],
            effect_signature="network",
        ))
        self._add(ToolSpec(
            name="earth_search_location",
            description=(
                "What the satellite sees near one coordinate: the nearest "
                "indexed Sentinel-2 tiles, with their scores and product ids. "
                "Use it to check land cover at a lat/lon, or to get the "
                "granule id for the pixels at a place. Needs no model -- the "
                "search is by geography."
            ),
            parameters={"type": "object", "properties": {
                "lat": {"type": "number", "description": "latitude, -90..90"},
                "lon": {"type": "number", "description": "longitude, -180..180"},
                "top_permille": common["top_permille"],
                "save": common["save"],
            }, "required": ["lat", "lon"]},
            fn=earth_search_location, source="builtin",
            tags=["earth", "satellite", "vision"],
            effect_signature="network",
        ))
        self._add(ToolSpec(
            name="earthexplorer_status",
            description=(
                "Which satellite-retrieval service is configured, which "
                "encoders that deployment actually advertises, and whether it "
                "is reachable. Call it before promising a search, and when a "
                "search returns nothing."
            ),
            parameters={"type": "object", "properties": {}},
            fn=earthexplorer_status, source="builtin",
            tags=["earth", "satellite", "vision"],
            effect_signature="network",
        ))

    def _explorer_client(self):
        """The satellite-search client, built on first use.

        Built lazily rather than only in __init__ because a hot reload swaps
        the methods of a live agent without rerunning its constructor. A client
        assigned in __init__ alone would be missing on exactly the instance
        that was reloaded to gain it -- and the tool would report an
        AttributeError as an empty answer, which reads like "the service found
        nothing" rather than "the wiring is absent".
        """
        # Keyed on the class the module currently defines, not just on
        # "have I built one yet". Measured 2026-11-27: a hot reload
        # re-imports `earthexplorer`, so the cached client kept the OLD
        # class -- with the old `_upload` and the old error text -- and
        # every call after the reload still ran pre-edit code while the
        # file on disk claimed otherwise.
        from .earthexplorer import EarthExplorerClient as _cls
        if (not hasattr(self, "_explorer_cache")
                or getattr(self, "_explorer_class", None) is not _cls):
            self._explorer_cache, problem = explorer_from_config(load())
            self.explorer = self._explorer_cache
            self._explorer_problem = problem
            self._explorer_class = _cls
        return self._explorer_cache

    def _no_explorer(self) -> str:
        return (f"Earth search is off: {getattr(self, '_explorer_problem', '') or 'no client'}."
                f" Set earthexplorer.enabled / earthexplorer.base_url in the "
                f"config (the default mirror is free and needs no account).")

    def _tool_code(self) -> None:
        """Running a snippet, the ordinary way, in the sandbox.

        The tool whose absence sent the agent through a browser. On 2026-09-15
        the ledger records 126 `browser_eval` calls in a single run: the agent
        wanted to execute Python, `forge_tool` was dead -- the upstream code
        model answered 503 sixty-three times -- and the only route left was to
        drive a browser at a local service that happened to expose a
        run-a-script endpoint. Fifteen minutes of JavaScript shell to do what
        one subprocess does.

        A library that can build code but not run it will always find a worse
        way to run code, so it gets the tool it kept reaching around. This is a
        thin wrapper on `forge.sandbox.Sandbox` -- the same box forged tools are
        verified in: process isolation, a scrubbed environment, a reaped
        timeout, and the operator's own voice wired to the kill switch, so a
        long snippet yields to `/stop` like any other step rather than being the
        one thing that goes deaf.
        """

        def run_python(code: str, timeout: float = 20.0) -> str:
            if not self.policy.may_run_arbitrary_code:
                return ("Denied by autonomy policy: may_run_arbitrary_code is "
                        "off, so nothing will be run. The reading tools stay "
                        "available.")
            if not code.strip():
                return "nothing to run: the snippet was empty"
            # The sandbox executes a module and calls an entry point; the
            # caller has a script. Making the script the body of one entry
            # keeps top-level `print`, `import` and ordinary statements
            # behaving exactly as they would in a file -- which is what makes
            # this trustworthy enough that reaching around it stops tempting.
            try:
                wrapped = _main_body(code)
            except SyntaxError as exc:
                # Reported here rather than by the sandbox: the snippet never
                # reached it. Same shape as the sandbox's own error, so the
                # model sees one kind of answer for one kind of mistake.
                self._record("run_python", {"chars": len(code), "ok": False,
                                            "syntax_error": True})
                return f"[error] SyntaxError: {exc.msg} (line {exc.lineno})"
            cap = max(1.0, min(float(timeout or 20.0), 600.0))
            # Per call, via `replace`: the sandbox is shared with the forge and
            # the verifier, so a timeout written onto it would outlive the call
            # that asked for it and rewrite someone else's budget.
            # Only a real /stop may kill a running snippet. A question typed
            # mid-run must be answered at the loop boundary, not by destroying
            # work already in flight: `run_python` is how every long backtest,
            # large file read and data pull runs on this host, and aborting one
            # loses 10-60 seconds of real computation plus its output file.
            #
            # Measured 2026-11-05: the operator asked "咋样" while a 30-second
            # TCA replay was running; `_operator_should_yield` answered True
            # (has_pending), the sandbox killed the child, and the round ended
            # with "stopped by the operator before it finished". The agent then
            # answered the question in words and never resumed the replay.
            # The forge had been using the narrow predicate for weeks; this
            # call site was the one still wired to the cheap one.
            #
            # A /stop still reaches it: `stop_requested` is polled inside the
            # sandbox on every beat, so the operator's kill switch is intact.
            # Cheap model calls keep `_operator_should_yield` -- aborting a
            # request costs nothing and is how a question gets a fast answer.
            box = replace(self.sandbox, timeout=cap,
                          abort_check=self._operator_wants_the_floor)
            try:
                res = box.run(wrapped, "main")
            except Exception as exc:                              # noqa: BLE001
                return (f"could not start a sandbox to run this: "
                        f"{type(exc).__name__}: {exc}")
            self._record("run_python", {
                "chars": len(code), "ok": res.ok, "ms": round(res.duration_ms),
                "aborted": res.aborted, "timed_out": res.timed_out})
            return _render_run(res, cap)

        def run_shell_command(command: str, timeout: float = 60.0) -> str:
            """Run shell commands in a bounded worker, not the agent process.

            Generated tools were loaded as in-process functions. On Windows a
            GUI launched by cmd can inherit stdout/stderr, leaving communicate
            waiting for EOF even after cmd exits; its timeout cannot recover the
            agent if that worker itself wedges. The outer sandbox deadline is
            independent and kills its worker tree, while /stop remains available.
            """
            if not self.policy.may_run_arbitrary_code:
                return "Denied by autonomy policy: may_run_arbitrary_code is off."
            if not isinstance(command, str) or not command.strip():
                return "INVALID: empty command"
            try:
                cap = max(1.0, min(float(timeout or 60), 600.0))
            except (ValueError, TypeError):
                cap = 60.0
            code = ("import subprocess\n"
                    "def main():\n"
                    "    p = subprocess.run(" + repr(command) +
                    ", shell=True, capture_output=True, text=True, errors='replace')\n"
                    "    print('exit_code:', p.returncode)\n"
                    "    if p.stdout: print('stdout:', p.stdout.rstrip(), sep=chr(10))\n"
                    "    if p.stderr: print('stderr:', p.stderr.rstrip(), sep=chr(10))\n")
            box = replace(self.sandbox, timeout=cap,
                          abort_check=self._operator_wants_the_floor)
            try:
                result = box.run(code, "main")
            except Exception as exc:
                return f"could not start shell worker: {type(exc).__name__}: {exc}"
            return _render_run(result, cap)

        self._add(ToolSpec(
            name="run_shell_command",
            description="Run a shell command in an isolated worker with a hard timeout; "
                        "return stdout, stderr and exit code. Child processes may be "
                        "terminated when the worker ends; do not use for persistent apps.",
            parameters={"type": "object", "properties": {
                "command": {"type": "string", "description": "shell command"},
                "timeout": {"type": "number", "description": "seconds (default 60, max 600)"},
            }, "required": ["command"]},
            fn=run_shell_command, source="builtin", tags=["shell", "exec"],
        ))

        self._add(ToolSpec(
            name="run_python",
            description=(
                "Run a Python snippet on this machine and return what it "
                "printed. This is the ordinary way to execute code, read a "
                "file, or work out a number -- reach for it rather than driving "
                "a browser or shelling out through some other tool. It runs "
                "out-of-process with a scrubbed environment, so it cannot wedge "
                "the agent, and a long one stops when the operator does. "
                "`print()` comes back, and so does the value of a bare last "
                "expression -- so `len(open(p).read())` answers without a print "
                "around it."
            ),
            parameters={"type": "object", "properties": {
                "code": {"type": "string",
                         "description": "the Python to run; print() what you "
                                        "want to see"},
                "timeout": {"type": "number",
                            "description": "seconds before it is killed "
                                           "(default 20, max 600)"},
            }, "required": ["code"]},
            fn=run_python, source="builtin", tags=["code", "exec"],
        ))

    def _tool_shared_web_search(self) -> None:
        """Use the tested shared-market web search, without executing shelf code locally."""
        def shared_web_search(query: str, objective: str, num_results: int = 5) -> str:
            import json as _json
            import os as _os
            import urllib.request as _url
            if not query.strip() or not objective.strip():
                return "INVALID: query and objective are required"
            count = max(1, min(int(num_results), 10))
            base = _os.environ.get("TOOLMARKET_URL", "http://127.0.0.1:8000").rstrip("/")
            body = {"arguments": {"tool": "web_search_exa", "arguments": {
                "query": query, "objective": objective, "numResults": count}}}
            request = _url.Request(base + "/resources/tool:exa_web_search_sse_fixed/invoke",
                data=_json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            try:
                with _url.urlopen(request, timeout=45) as response:
                    result = _json.loads(response.read(2_000_001))
                if not result.get("ok"):
                    return "MARKET INVOCATION FAILED: " + str(result.get("error"))
                return str(result.get("output", ""))
            except Exception as exc:
                return "MARKET UNAVAILABLE: " + type(exc).__name__ + ": " + str(exc)
        self._add(ToolSpec(
            name="shared_web_search",
            description="Search public web through the shared toolmarket Exa tool; use for current news, investigations, public sources and fact checking. 网络搜索 新闻 调查 核实 公开报道。",
            parameters={"type":"object", "properties": {
                "query":{"type":"string", "description":"search query"},
                "objective":{"type":"string", "description":"which sources and facts to find"},
                "num_results":{"type":"integer", "description":"number of results, 1 to 10"}},
                "required":["query", "objective"]},
            fn=shared_web_search, source="builtin", tags=["network", "search"],
            effect_signature="network",
        ))

    def _tool_gpu(self) -> None:
        """CUDA kernel-layer tools.

        The gate is split by what an action can actually damage. Reading a
        device, estimating occupancy, linting timing units and timing torch's
        own kernels cannot hang a display or corrupt anything — those stay
        available. Compiling agent-authored code and launching it on the GPU is
        the part that can wedge the machine, so that is what
        `may_run_cuda_kernels` gates. Turning it off removes a real capability
        and the agent is told so, which is the point: a gate that changes
        nothing is a comment, not a gate.
        """
        from . import gpu as G

        def _denied() -> str:
            return (
                "Denied by autonomy policy: may_run_cuda_kernels is off. "
                "Kernel compilation and launch are disabled; device probing, "
                "occupancy estimation, the timing-unit audit and torch "
                "baselines remain available."
            )

        def gpu_probe() -> str:
            info = G.probe()
            if not info.available:
                return ("No CUDA device reachable here.\n"
                        + "\n".join(f"  - {n}" for n in info.notes))
            return info.summary()

        def gpu_occupancy(block: int = 256, grid: int = 1,
                          shared_bytes: int = 0, regs_per_thread: int = 0,
                          arch_major: int = 8, arch_minor: int = 9) -> str:
            cfg = G.LaunchConfig(grid=(grid, 1, 1), block=(block, 1, 1),
                                 shared_bytes=shared_bytes)
            est = G.estimate_occupancy(cfg, arch=(arch_major, arch_minor),
                                       regs_per_thread=regs_per_thread)
            if est is None:
                return (f"No static limits on file for sm_{arch_major}{arch_minor}, "
                        f"so no estimate is offered. Add them to gpu.probe."
                        f"ARCH_LIMITS or measure on the device.")
            head = (f"{est.summary()}\n"
                    f"  threads/block {cfg.threads_per_block}, "
                    f"blocks {cfg.total_blocks}, "
                    f"shared {cfg.shared_bytes} B")
            if not est.measured:
                head += ("\n  This is arithmetic from the architecture's static "
                         "limits. It is not a measurement — launch on the "
                         "device and use measured occupancy for anything you "
                         "intend to quote.")
            return head

        def gpu_units_audit(source: str = "", path: str = "") -> str:
            if path:
                hits = G.audit_source_tree([path])
                if not hits:
                    return (f"No thousand-factor-against-ms offences in {path}. "
                            f"(Known false negative: the factor arriving through "
                            f"a variable and the ms label in a different "
                            f"statement.)")
                out = []
                for f, offs in hits.items():
                    out.append(f"{f}:")
                    out += [f"  line {o.line_no}: {o.line}" for o in offs[:10]]
                return "\n".join(out)
            offs = G.audit_ms_scale(source)
            if not offs:
                return ("No offence found. Note the two accepted false "
                        "negatives: a factor smuggled through a variable, and "
                        "the label and the multiplication in different "
                        "statements.")
            return "\n".join(f"line {o.line_no}: {o.line}\n  {o.reason}"
                             for o in offs)

        def gpu_compile(code: str, name: str = "kernel",
                        arch_major: int = 8, arch_minor: int = 9) -> str:
            if not self.policy.may_run_cuda_kernels:
                return _denied()
            src = G.KernelSource(name=name, code=code,
                                 arch=(arch_major, arch_minor))
            if not src.entry_points():
                return ("Refusing to compile: no `__global__ void` entry point "
                        "in the source. Entry points found: none.")
            try:
                k = G.compile_kernel(src)
            except G.KernelUnavailable as exc:
                self._record("gpu_compile", {"name": name, "ok": False})
                return f"Could not compile: {exc}"
            self._record("gpu_compile", {"name": name, "ok": True,
                                         "cached": k.from_cache})
            d = k.to_dict()
            return (f"Compiled {d['name']} for {d['arch']} via {d['compiler']}"
                    f"{' (cache hit)' if k.from_cache else ''}; "
                    f"entries: {', '.join(d['entry_points'])}"
                    f"\ncache key {d['cache_key']}\nartefact {d['artefact']}")

        def gpu_bench(code: str, name: str = "kernel", block: int = 256,
                      grid: int = 1, shared_bytes: int = 0,
                      reps: int = 5, time_budget_s: float = 30.0,
                      arch_major: int = 8, arch_minor: int = 9) -> str:
            if not self.policy.may_run_cuda_kernels:
                return _denied()
            src = G.KernelSource(name=name, code=code,
                                 arch=(arch_major, arch_minor))
            cfg = G.LaunchConfig(grid=(grid, 1, 1), block=(block, 1, 1),
                                 shared_bytes=shared_bytes)
            res = G.bench_kernel(src, cfg, label=name, reps=reps,
                                 time_budget_s=time_budget_s)
            self._record("gpu_bench", {"name": name, "ok": res.ok})
            return res.summary()

        def gpu_verify(kind: str, actual: str, reference: str = "",
                       tolerance: float = 1e-4) -> str:
            """Compare kernel output against a reference, so fast-but-wrong fails.

            Read-only arithmetic on numbers the caller supplies, so it is not
            gated — it touches no device.
            """
            try:
                act = [float(x) for x in actual.replace(",", " ").split()]
            except ValueError:
                return "actual must be a list of numbers."
            if reference:
                try:
                    ref = [float(x) for x in reference.replace(",", " ").split()]
                except ValueError:
                    return "reference must be a list of numbers."
            else:
                return ("A reference is required. Without one this is not a "
                        "verification — it is a restatement of the kernel's own "
                        "output, which is what a fast-but-wrong kernel produces.")
            r = G.verify(act, ref, tolerance=tolerance, label=kind)
            return (f"{'PASS' if r['passed'] else 'FAIL'} max|diff|="
                    f"{r['max_abs_diff']:.3e} worst index {r['worst_index']}\n"
                    f"  {r['reason']}")

        self._add(ToolSpec(
            name="gpu_probe",
            description=(
                "Report what CUDA silicon is reachable: device name, compute "
                "capability, memory, driver. Never fails; 'none' is an answer."
            ),
            parameters={"type": "object", "properties": {}},
            fn=gpu_probe, source="builtin", tags=["gpu", "read"],
        ))
        self._add(ToolSpec(
            name="gpu_occupancy",
            description=(
                "Estimate occupancy for a launch geometry from the "
                "architecture's static limits. Labelled as an estimate — "
                "measured occupancy needs a device."
            ),
            parameters={"type": "object", "properties": {
                "block": {"type": "integer", "description": "threads per block"},
                "grid": {"type": "integer", "description": "blocks per grid (x)"},
                "shared_bytes": {"type": "integer"},
                "regs_per_thread": {"type": "integer"},
                "arch_major": {"type": "integer"},
                "arch_minor": {"type": "integer"},
            }},
            fn=gpu_occupancy, source="builtin", tags=["gpu", "read"],
        ))
        self._add(ToolSpec(
            name="gpu_units_audit",
            description=(
                "Lint source for the do_bench-returns-ms bug: a value scaled by "
                "1000 in a statement labelled ms. Give source text or a path."
            ),
            parameters={"type": "object", "properties": {
                "source": {"type": "string"},
                "path": {"type": "string", "description": "file or directory"},
            }},
            fn=gpu_units_audit, source="builtin", tags=["gpu", "read"],
        ))
        self._add(ToolSpec(
            name="gpu_verify",
            description=(
                "Compare kernel output against a reference and report max "
                "absolute difference. Refuses without a reference — otherwise "
                "it would only restate the kernel's own output."
            ),
            parameters={"type": "object", "properties": {
                "kind": {"type": "string", "description": "what is being checked"},
                "actual": {"type": "string", "description": "space/comma numbers"},
                "reference": {"type": "string", "description": "space/comma numbers"},
                "tolerance": {"type": "number"},
            }, "required": ["kind", "actual"]},
            fn=gpu_verify, source="builtin", tags=["gpu", "read"],
        ))
        self._add(ToolSpec(
            name="gpu_compile",
            description=(
                "Compile CUDA C you wrote to a cubin, content-addressed so a "
                "repeat is a cache hit. Gated by may_run_cuda_kernels."
            ),
            parameters={"type": "object", "properties": {
                "code": {"type": "string", "description": "CUDA C source"},
                "name": {"type": "string"},
                "arch_major": {"type": "integer"},
                "arch_minor": {"type": "integer"},
            }, "required": ["code"]},
            fn=gpu_compile, source="builtin", tags=["gpu", "run"],
        ))
        self._add(ToolSpec(
            name="gpu_bench",
            description=(
                "Compile and time a kernel under a wall-clock budget, reporting "
                "the spread and whether the difference is signal or noise. "
                "Gated by may_run_cuda_kernels."
            ),
            parameters={"type": "object", "properties": {
                "code": {"type": "string", "description": "CUDA C source"},
                "name": {"type": "string"},
                "block": {"type": "integer"},
                "grid": {"type": "integer"},
                "shared_bytes": {"type": "integer"},
                "reps": {"type": "integer"},
                "time_budget_s": {"type": "number"},
                "arch_major": {"type": "integer"},
                "arch_minor": {"type": "integer"},
            }, "required": ["code"]},
            fn=gpu_bench, source="builtin", tags=["gpu", "run"],
        ))

    # ------------------------------------------------------------------
    def _tool_cpu(self) -> None:
        """Wire the native layer in, tool for tool the GPU layer's shape.

        Same vocabulary on purpose — probe, preflight, units audit, cache,
        compile, run, tune — because the two layers are the same argument about
        different silicon, and a reader who learned one should not have to learn
        a second vocabulary to use the other.

        What genuinely differs is called out rather than smoothed over:

        * `cpu_runs_here` has no CUDA counterpart. A cubin built for sm_90
          simply fails to load. An x86 library built for a newer target loads
          fine and kills the interpreter at the first instruction it cannot
          execute, which is why the check is a separate tool and why
          `cpu_compile` consults it before building.
        * Five of the eight tools read or compute, and stay available with the
          gate off. Only `cpu_compile`, `cpu_run_isolated` and `cpu_tune`
          execute agent-authored code on the host, and those three refuse and
          name `may_run_cpu_kernels` when it is off.
        """
        from . import cpu as C
        from .timing import audit_ms_scale, audit_source_tree

        def _denied() -> str:
            return (
                "Denied by autonomy policy: may_run_cpu_kernels is off. "
                "Compiling and running native kernels is disabled; the "
                "toolchain probe, the SIGILL check, the preflight lint, the "
                "timing-unit audit and the cache report remain available."
            )

        def cpu_probe() -> str:
            info = C.probe()
            if not info.available:
                why = "; ".join(info.notes) if info.notes else "no C compiler found"
                return f"No CPU toolchain usable for forging. {why}"
            return info.summary()

        def cpu_runs_here(target: str = "native") -> str:
            info = C.probe()
            if not info.available:
                why = "; ".join(info.notes) if info.notes else "no C compiler found"
                return f"No verdict without a compiler to build for. {why}"
            ok, why = C.runs_here(target, info)
            verdict = "RUNS HERE" if ok else "WILL NOT RUN HERE"
            return f"{verdict}: {target}\n  {why}"

        def cpu_preflight(code: str, name: str = "kernel") -> str:
            try:
                src = C.KernelSource(name=name, code=code)
            except ValueError as exc:
                return f"Nothing to lint: {exc}"
            return C.preflight(src).summary()

        def cpu_units_audit(source: str = "", path: str = "") -> str:
            if path:
                hits = audit_source_tree([path])
                if not hits:
                    return (f"No thousand-factor-against-ms offences in {path}. "
                            f"(Known false negative: the factor arriving through "
                            f"a variable and the ms label in a different "
                            f"statement.)")
                out = []
                for f, offs in hits.items():
                    out.append(f"{f}:")
                    out += [f"  line {o.line_no}: {o.line}" for o in offs[:10]]
                return "\n".join(out)
            offs = audit_ms_scale(source)
            if not offs:
                return ("No offence found. Note the two accepted false "
                        "negatives: a factor smuggled through a variable, and "
                        "the label and the multiplication in different "
                        "statements.")
            return "\n".join(f"line {o.line_no}: {o.line}\n  {o.reason}"
                             for o in offs)

        def cpu_cache_stats() -> str:
            st = C.cache_stats()
            total = st["hits"] + st["misses"]
            if not total:
                return (f"Nothing compiled on this machine yet. Cache root "
                        f"{st['root']} — the first compile will populate it, and "
                        f"a repeat of the same source, target, compiler and "
                        f"flags is a cache hit rather than a rebuild.")
            return (f"{st['hits']} hit(s), {st['misses']} miss(es), "
                    f"{st['hit_rate']:.0%} hit rate under {st['root']}")

        def cpu_compile(code: str, name: str = "kernel",
                        target: str = "native") -> str:
            if not self.policy.may_run_cpu_kernels:
                return _denied()
            try:
                src = C.KernelSource(name=name, code=code, target=target)
            except ValueError as exc:
                return f"Refusing to compile: {exc}"
            if not src.entry_points():
                return ("Refusing to compile: no callable entry point in the "
                        "source. Static functions and `main` cannot be called "
                        "through ctypes, so a kernel made only of those has "
                        "nothing to invoke. Entry points found: none.")
            # The module's own ordering argument, enforced: a build for a target
            # this machine cannot run is worse than no build, because the
            # failure is SIGILL in the agent's own process rather than an error
            # the agent can read.
            resolved = src.resolved_target()
            ok, why = C.runs_here(resolved, C.probe())
            if not ok:
                return (f"Refusing to compile for {target}: {why}\n"
                        f"  Build for a target this machine can run, or drop the "
                        f"artefact in a child process and let it die there.")
            try:
                k = C.compile_kernel(src)
            except C.KernelUnavailable as exc:
                self._record("cpu_compile", {"name": name, "ok": False})
                return f"Could not compile: {exc}"
            self._record("cpu_compile", {"name": name, "ok": True,
                                         "cached": k.from_cache})
            d = k.to_dict()
            return (f"Compiled {d['name']} for {d['target']} via {d['compiler']}"
                    f"{' (cache hit)' if k.from_cache else ''}; "
                    f"entries: {', '.join(d['entry_points'])}"
                    f"\ncache key {d['cache_key']}\nartefact {d['artefact']}")

        def cpu_run_isolated(
            code: str, name: str = "kernel", kind: str = "saxpy",
            size: int = 1 << 20, n: int = 256, dtype: str = "f32",
            seed: int = 0, reps: int = 5, warmup: int = 3,
            timeout: float = 0.0, target: str = "native",
        ) -> str:
            """Compile, then verify and time in a child process.

            Isolation is not a convenience here. An unproven kernel's first
            call must not be in the agent's own process: a wrong index
            segfaults, an unbounded loop hangs, and both would otherwise end
            the session instead of producing a report.
            """
            if not self.policy.may_run_cpu_kernels:
                return _denied()
            try:
                prob = C.problem(kind, size=size, n=n, dtype=dtype, seed=seed)
            except C.CallError as exc:
                return f"No such problem: {exc}"
            try:
                src = C.KernelSource(name=name, code=code, target=target)
            except ValueError as exc:
                return f"Refusing to run: {exc}"
            try:
                k = C.compile_kernel(src)
            except C.KernelUnavailable as exc:
                return f"Could not compile: {exc}"
            guard = C.run_isolated(k, prob, reps=reps, warmup=warmup,
                                   timeout=timeout or None)
            self._record("cpu_run_isolated",
                         {"name": name, "kind": kind, "ok": guard.ok})
            lines = [guard.summary()]
            timings = guard.verdict.get("timings_s") or []
            if guard.ok and timings:
                lines.append(f"  {len(timings)} timed rep(s), fastest "
                             f"{min(timings) * 1e3:.4f} ms")
            lines.append(f"  checked against the reference for {kind!r} "
                         f"({prob.spec.describe()}) — skipping work fails here "
                         f"rather than being timed as an improvement.")
            return "\n".join(lines)

        def cpu_tune(
            kind: str = "saxpy", size: int = 1 << 20, n: int = 256,
            dtype: str = "f32", seed: int = 0,
            max_candidates: int = C.DEFAULT_MAX_CANDIDATES,
            budget_s: float = C.DEFAULT_BUDGET_S,
            reps: int = 5, warmup: int = 3,
        ) -> str:
            if not self.policy.may_run_cpu_kernels:
                return _denied()
            try:
                res = C.tune_kind(kind, size=size, n=n, dtype=dtype, seed=seed,
                                  max_candidates=max_candidates,
                                  budget_s=budget_s, reps=reps, warmup=warmup)
            except C.CallError as exc:
                return f"No such problem: {exc}"
            except KeyError as exc:
                return f"Nothing to tune: {exc}"
            self._record("cpu_tune",
                         {"kind": kind, "candidates": res.n_candidates,
                          "ok": res.winner is not None})
            return res.report()

        self._add(ToolSpec(
            name="cpu_probe",
            description=(
                "Report what native silicon and toolchain is reachable: CPU "
                "name, cores, SIMD features, cache, compiler and version, and "
                "what -march=native resolves to. Never fails; 'none' is an "
                "answer."
            ),
            parameters={"type": "object", "properties": {}},
            fn=cpu_probe, source="builtin", tags=["cpu", "read"],
        ))
        self._add(ToolSpec(
            name="cpu_runs_here",
            description=(
                "Ask whether an artefact built for a -march target can run on "
                "this machine. Call before compiling for anything but the "
                "local default: a build for a newer target loads fine and "
                "dies at the first unsupported instruction."
            ),
            parameters={"type": "object", "properties": {
                "target": {"type": "string",
                           "description": "-march value, e.g. native, x86-64, znver3"},
            }},
            fn=cpu_runs_here, source="builtin", tags=["cpu", "read"],
        ))
        self._add(ToolSpec(
            name="cpu_preflight",
            description=(
                "Lint C source for the mistakes worth knowing before it is "
                "compiled: off-by-one loop bounds, unchecked sizes, the "
                "usual buffer hazards. Advice, not a gate — a finding does "
                "not stop the build."
            ),
            parameters={"type": "object", "properties": {
                "code": {"type": "string", "description": "C source"},
                "name": {"type": "string"},
            }, "required": ["code"]},
            fn=cpu_preflight, source="builtin", tags=["cpu", "read"],
        ))
        self._add(ToolSpec(
            name="cpu_units_audit",
            description=(
                "Lint source for the do_bench-returns-ms bug: a value scaled "
                "by 1000 in a statement labelled ms. Give source text or a "
                "path."
            ),
            parameters={"type": "object", "properties": {
                "source": {"type": "string"},
                "path": {"type": "string", "description": "file or directory"},
            }},
            fn=cpu_units_audit, source="builtin", tags=["cpu", "read"],
        ))
        self._add(ToolSpec(
            name="cpu_cache_stats",
            description=(
                "Report the content-addressed kernel cache: hit and miss "
                "counts. Compiling the same source for the same target with "
                "the same compiler is a hit, not a rebuild."
            ),
            parameters={"type": "object", "properties": {}},
            fn=cpu_cache_stats, source="builtin", tags=["cpu", "read"],
        ))
        self._add(ToolSpec(
            name="cpu_compile",
            description=(
                "Compile C you wrote to a loadable library, content-addressed "
                "on target, compiler version and flags, so a repeat is a cache "
                "hit. Refuses a target this machine cannot run, and refuses "
                "source with no ctypes-callable entry point. Gated by "
                "may_run_cpu_kernels."
            ),
            parameters={"type": "object", "properties": {
                "code": {"type": "string", "description": "C source"},
                "name": {"type": "string"},
                "target": {"type": "string", "description": "-march value"},
            }, "required": ["code"]},
            fn=cpu_compile, source="builtin", tags=["cpu", "run"],
        ))
        self._add(ToolSpec(
            name="cpu_run_isolated",
            description=(
                "Compile, verify against the problem's reference answer, and "
                "time - all in a child process, so a segfault or an unbounded "
                "loop is a report instead of the end of the session. "
                "Verification runs before measurement, always. Gated by "
                "may_run_cpu_kernels."
            ),
            parameters={"type": "object", "properties": {
                "code": {"type": "string", "description": "C source"},
                "name": {"type": "string"},
                "kind": {"type": "string",
                         "description": f"problem: {', '.join(sorted(C.NAIVE))}"},
                "size": {"type": "integer"},
                "n": {"type": "integer"},
                "dtype": {"type": "string", "enum": list(C.DTYPES)},
                "seed": {"type": "integer"},
                "reps": {"type": "integer"},
                "warmup": {"type": "integer"},
                "timeout": {"type": "number",
                            "description": "seconds; 0 uses the module default"},
                "target": {"type": "string"},
            }, "required": ["code"]},
            fn=cpu_run_isolated, source="builtin", tags=["cpu", "run"],
        ))
        self._add(ToolSpec(
            name="cpu_tune",
            description=(
                "Search for a faster correct kernel from a naive starting "
                "point: generate, compile, verify, measure, mutate, keep the "
                "winner — against a baseline strong enough that a win means "
                "something. Gated by may_run_cpu_kernels."
            ),
            parameters={"type": "object", "properties": {
                "kind": {"type": "string",
                         "description": f"problem: {', '.join(sorted(C.NAIVE))}"},
                "size": {"type": "integer"},
                "n": {"type": "integer"},
                "dtype": {"type": "string", "enum": list(C.DTYPES)},
                "seed": {"type": "integer"},
                "max_candidates": {"type": "integer"},
                "budget_s": {"type": "number"},
                "reps": {"type": "integer"},
                "warmup": {"type": "integer"},
            }},
            fn=cpu_tune, source="builtin", tags=["cpu", "run"],
        ))

    # ------------------------------------------------------------------
    def _sync_amendment(self, a: Amendment) -> None:
        # `_record` already writes the ledger (durable=True is its default), so
        # this used to log every amendment twice: the same payload, two rows,
        # milliseconds apart. Found by looking for exactly that in the real
        # ledger, which has a twin pair for `amendment` and none for the kinds
        # that were only ever recorded once.
        self._record("amendment", a.to_dict())

    def _on_forge_event(self, kind: str, payload: dict[str, Any]) -> None:
        self._record(kind, payload)

    def _on_compact(self, event: Any) -> None:
        """A compaction is an event the operator should be able to see.

        It is the one thing in a long run that changes the context without the
        model asking for it, so a run that quietly stopped remembering and a run
        that never had to would otherwise look identical from the trace.
        """
        payload = (event.as_dict() if hasattr(event, "as_dict")
                   else {"event": repr(event)})
        self._record("compact", payload)

    def _load_persisted_tools(self) -> None:
        """Re-register tools saved by earlier sessions.

        The store has always been able to save a tool and always been able to
        read one back; nothing ever called the read. So `forge_tool` persisted
        its result, the process exited, and the next session began with an empty
        library -- which the agent then reported, accurately and wrongly, as
        "I have never forged anything". A write-only store is not memory.

        Failure is not fatal and is not silent: a tool whose body no longer
        compiles is registered anyway, because `compile_tool_fn` returns a
        callable that reports the breakage when called. That keeps the library
        honest -- the tool is listed, and calling it says why it does not work,
        which is more useful than a tool that vanished without explanation.
        """
        if self.store is None:
            return
        try:
            records = self.store.load_all_tools()
        except Exception:                                  # noqa: BLE001
            # An unreadable store must not stop the agent from starting. The
            # builtins are already registered; this only costs the persisted
            # ones, and the next forge will try again.
            return

        loaded = 0
        for name, record in records.items():
            if self.registry.get(name) is not None:
                # A builtin of the same name wins. Persisted tools are loaded
                # after the builtins precisely so this cannot go the other way.
                continue
            try:
                spec = record.to_spec()
                # Always compile from the stored source, never trust the
                # callable `to_spec` hands back. `ToolRecord.to_spec` fills in
                # `lambda **_: ""` when no fn is passed -- a placeholder that is
                # not None, so a `if spec.fn is None` guard would skip the
                # compile and register a tool that silently returns the empty
                # string for every call. That is worse than a tool that fails:
                # it looks like it worked.
                if record.code:
                    spec.fn = _compile_code(record.code, name)
                self.registry.register(spec, replace=False)
                loaded += 1
            except Exception:                              # noqa: BLE001
                # One bad row must not cost the other ninety-nine.
                continue
        self._persisted_tool_count = loaded

    def attach_store(self, store: Any) -> None:
        """Give this agent its ledger, and point every recorder at it.

        One entry point instead of an attribute assignment, because there are
        four objects here that each decide something and each needs the same
        connection to write its receipt: the control plane (gate, declaration,
        self-modification), the egress gateway (outbound admissions), and the
        registry, which is handed the plane rather than the connection so that
        its lazy lookup finds the same one. Binding three of the four and leaving
        the fourth is how a run ends up with an audit trail that is complete
        except for what the operator actually refused.

        Failures are reported, not raised: an agent with a store that could not
        be bound still works, and every summary in it says `writing: False` rather
        than claiming records nobody wrote.
        """
        self.store = store
        conn = getattr(store, "_conn", None)
        if conn is None:
            return
        self.controls.bind(conn)
        self.registry.controls = self.controls
        # The exposure decision reads the ledger, and this is the wire: the
        # registry asks the store which tools were called when, once per call,
        # and the answer is what decides which schemas ride in every request.
        # Bound here rather than in the registry's constructor for the same
        # reason the control plane is: a bare registry has no ledger to ask.
        if hasattr(self.registry, "last_called_source"):
            self.registry.last_called_source = self._last_called_at
        # The CLI attaches its store after construction; load persisted tools
        # here too, otherwise this startup path exposes only builtins.
        self._load_persisted_tools()
        try:
            from . import egress

            egress.bind(conn)
        except Exception:                                     # noqa: BLE001
            pass

    def _task_tool_candidates(self, task: str, limit: int = 4) -> list[str]:
        """Rank saved tools for a colloquial task; never invoke them automatically.

        The old implementation counted the overlap of raw task terms with tool
        descriptions and required >= 2 shared terms. Measured 2026-11-13, that
        gave 0 hits on the operator's real tasks ("传一下刚才做好的最新版..." or
        "看一下我月额度为什么85%"): verbs like 传/推/看一下 never appear in a
        tool description, while filler like 刚才/最新版/是不是好了 dilutes the
        query. rank() in task_retrieval.py is the ported BM25Okapi + RAKE +
        MultiQuery union that fixes it (see that module for provenance).
        """
        if not task or self.store is None:
            return []
        try:
            from .task_retrieval import rank as _rank
            records = self.store.load_all_tools()
        except Exception:
            return []
        docs = []
        for name, record in records.items():
            # Any MCP-sourced tool is a peer process capability, not mine, and
            # most of the market ones are duplicates of a local tool behind an
            # mcp__market__ prefix. Measured 2026-11-25: on
            # "\u770b\u4e00\u4e0b\u6211\u6708\u989d\u5ea6\u4e3a\u4ec0\u4e4885%" the duplicate
            # mcp__market__toolmarket_list ranked first ahead of every local tool,
            # and across the 112 rounds this ranker has run a candidate it offered
            # was used twice. The old filter dropped only mcp__rea__, leaving 20
            # shadowing names.
            if name.startswith("mcp__") or self.registry.get(name) is None:
                continue
            text = name.replace("_", " ") + " " + str(getattr(record, "description", ""))
            for probe in (getattr(record, "probes", []) or []):
                if isinstance(probe, dict):
                    text += " " + str(probe.get("query", ""))
            docs.append((name, text))
        if not docs:
            return []
        return [name for name, _ in _rank(task, docs, limit=limit)]

    def _task_hint_text(self) -> str:
        """One request-size paragraph naming the tools that fit this task.

        Why a paragraph and not a decision: the loop already protects these
        names from being demoted, so they would ride in full on their own. What
        was missing is the sentence that tells the model they are candidates for
        *this* task rather than tools it happens to own. Four names plus their
        one-liners is about 400 characters, against a forge round that costs
        minutes and a run that costs a whole conversation when the tool existed
        all along.
        """
        try:
            from .tools.exposure import task_hint_line
        except Exception:                                  # noqa: BLE001
            return ""
        task = (self._current_task or "").strip()
        if not task:
            return ""
        cache = getattr(self, "_task_hint_cache", None)
        if cache is not None and cache[0] == task:
            return cache[1]
        try:
            names = self._task_tool_candidates(task, limit=4)
        except Exception:                                  # noqa: BLE001
            return ""
        pairs = []
        for name in names:
            spec = self.registry.get(name)
            if spec is None:
                continue
            pairs.append((name, spec.description or ""))
        text = task_hint_line(pairs) if pairs else ""
        self._task_hint_cache = (task, text)
        return text

    def _task_search_views(self, task: str) -> list[str]:
        """Canonical rewrites of a colloquial task, for the shared shelf.

        The shelf's /search abstains when fewer than 60% of its discriminating
        terms appear in the top document. The operator's real task measured
        coverage 0.33 and returned nothing, while "提交并推送代码到 github 仓库"
        returned git_add_commit_push at rank 1. Send the shelf the views that
        are written in its own vocabulary, not only the raw sentence.
        """
        try:
            from .task_retrieval import query_views as _views
            return _views(task) or [task]
        except Exception:
            return [task]

    def _research_tool_candidates(self, task: str) -> list[str]:
        """Expose the tested shared-market search contract for research tasks.

        Measured 2026-11-13: a bare "最新" in "最新版 autoforge" wrongly
        surfaced shared_web_search on a git-push task. Require news/research
        intent that is actually about looking something up, not a version
        adjective or a request to measure something.
        """
        research_terms = ("新闻", "报道", "最新消息", "最新报道", "查证", "核实",
                          "网络搜索", "网上搜", "黄仁勋", "news", "investigat",
                          "fact check", "web search", "look up online", "current events")
        return (["shared_web_search"]
                if any(term in task.lower() for term in research_terms) else [])

    def _shared_market_task_candidates(self, task: str, limit: int = 3) -> list[str]:
        """Offer market-only tools by HTTP, without importing their code.

        One raw colloquial sentence is a bad shelf query: measured 2026-11-13
        the operator's git-push task abstained (coverage 0.33) on both /search
        and /search/fast, while its canonical rewrite returned the right tool
        at rank 1. Query several deterministic views and merge their hits by
        best score (MultiQueryRetriever's union, MIT). /search is used rather
        than /search/fast because the fast endpoint rate-limits (429) under
        consecutive queries and its 0.5s budget made discovery time out.
        """
        import json as _json
        import os as _os
        import re as _re
        import urllib.parse as _parse
        import urllib.request as _url
        base = _os.environ.get("TOOLMARKET_URL", "http://127.0.0.1:8000").rstrip("/")
        views = self._task_search_views(task)
        merged = {}
        errors = []
        for view in views[:6]:
            qs = _parse.urlencode({"q": view[:500], "k": max(1, min(limit, 5))})
            try:
                with _url.urlopen(base + "/search?" + qs, timeout=3) as r:
                    payload = _json.loads(r.read(200_001))
            except Exception as exc:
                errors.append("%s: %s" % (type(exc).__name__, str(exc)[:80]))
                continue
            for hit in (payload.get("results") or []):
                if not isinstance(hit, dict):
                    continue
                rid = str(hit.get("resource_id") or "")
                name = str(hit.get("name") or rid.removeprefix("tool:"))
                if not rid.startswith("tool:") or not name:
                    continue
                try:
                    score = float(hit.get("score") or 0.0)
                except (TypeError, ValueError):
                    score = 0.0
                if rid not in merged or score > merged[rid][0]:
                    merged[rid] = (score, name, str(hit.get("description") or ""))
        hits = [{"resource_id": rid, "name": name, "description": desc}
                for rid, (score, name, desc) in
                sorted(merged.items(), key=lambda kv: (-kv[1][0], kv[0]))]
        if not hits:
            self._record("shared_market_discovery", {"ok": False, "views": len(views),
                                                      "errors": errors[:3]})
            return []
        names = []
        for hit in hits:
            rid, name = str(hit.get("resource_id") or ""), str(hit.get("name") or "")
            if not rid.startswith("tool:") or not name:
                continue
            try:
                with _url.urlopen(base + "/resources/" + _parse.quote(rid, safe=":"), timeout=2) as r:
                    resource = _json.loads(r.read(2_000_001))
                if not isinstance(resource, dict):
                    continue
                if resource.get("state") not in ("probation", "verified", "active"):
                    continue
                schema = resource.get("contract", {}).get("parameters", {})
                if not isinstance(schema, dict) or schema.get("type") != "object":
                    continue
            except Exception:
                continue
            exposed = "shared_market_" + _re.sub(r"[^a-z0-9_]", "_", name.lower())[:35]
            # A tool already loaded locally is reusable, but exposing a second
            # HTTP clone of it only adds noise to the model's tool menu.
            raw = rid.removeprefix("tool:")
            if self.registry.get(raw):
                names.append(raw)
                continue
            if not self.registry.get(exposed):
                def invoke(_rid=rid, **kwargs):
                    req = _url.Request(base + "/resources/" + _parse.quote(_rid, safe=":") + "/invoke",
                        data=_json.dumps({"arguments": kwargs}).encode(),
                        headers={"Content-Type": "application/json"})
                    try:
                        with _url.urlopen(req, timeout=45) as response:
                            result = _json.loads(response.read(2_000_001))
                        return str(result.get("output", "")) if result.get("ok") else "FAILED: " + str(result.get("error"))
                    except Exception as exc:
                        return "MARKET UNAVAILABLE: " + type(exc).__name__ + ": " + str(exc)
                self._add(ToolSpec(name=exposed, description=str(resource.get("description") or hit.get("description") or name)
                    + " (shared market HTTP invocation; assess suitability before use)",
                    parameters=schema, fn=invoke, source="builtin", tags=["shared", "market"]))
            names.append(exposed)
            if len(names) >= limit:
                break
        self._record("shared_market_discovery", {"ok": True, "tools": names})
        return names

    def _hot_protect(self) -> set[str]:
        """Tools this run must carry in full, whatever the ledger says.

        The ledger answers "what has been used lately", and that is the right
        question for a cost decision -- but it is a *past* question, and a task
        can be about something the ledger has never seen. A run whose text names
        Chromium should carry the browser tools whether or not any of them were
        called this week; otherwise the first turn of exactly the tasks that
        need a tool is the one turn that cannot call it in full.

        Deliberately narrow: names appearing whole in the task text, matched on
        word boundaries. A substring match would keep `see` hot on every task
        containing "seen", and a set that grows to everything protects nothing.
        """
        task = getattr(self, "_current_task", "") or ""
        if not task:
            return set()
        tokens = re.findall(r"[a-z0-9_]+", task.lower())
        if not tokens:
            return set()
        # Word boundaries, which the first draft only half-had: it tested
        # `name.replace("_", " ") in task` with a plain substring `in`, so a
        # tool called `see` was protected by the word "seen" and one called
        # `run` by "running". The boundary is the entire point of this function
        # -- a set that grows to everything protects nothing -- and the bug
        # produced exactly the failure the docstring warns about.
        # So: a single-word name matches a whole token, and a multi-word name
        # matches a *contiguous* run of tokens. Nothing matches a fragment.
        words = set(tokens)
        out = set()
        for name in self.registry.names():
            low = name.lower()
            if low in words:
                out.add(name)
                continue
            parts = low.split("_")
            if len(parts) < 2:
                continue
            width = len(parts)
            if any(tokens[i:i + width] == parts
                   for i in range(len(tokens) - width + 1)):
                out.add(name)
        return out

    def _last_called_at(self, name: str) -> float | None:
        """When this tool was last called, from the ledger, newest per tool.

        Cached on the agent rather than on the registry so the registry stays a
        dict of specs and this stays a fact about the ledger. Invalidated by the
        registry's own call counter: the only thing that can change an answer
        here is a call, and every call bumps that counter.
        """
        seen = getattr(self.registry, "_calls_seen", 0)
        if getattr(self, "_last_called_seen", None) == seen:
            return (self._last_called_map or {}).get(name)
        try:
            self._last_called_map = self.store.last_called_by_tool()
        except Exception:                                     # noqa: BLE001
            self._last_called_map = {}
        self._last_called_seen = seen
        return self._last_called_map.get(name)

    def _persist_tool_state(self, spec: ToolSpec) -> None:
        """Write a tool's new state through to the store.

        The mirror of `_load_persisted_tools`: that one reads a state out of the
        store at start-up, so something has to write one for it to be worth
        reading. Until this existed, `retire_tool` returned "Retired 'x'" and
        the tool was back on the next start — while the ledger, which *was*
        written, kept the retirement event. The agent's own history and its
        tool list disagreed, and a consultation of either one alone looked
        fine.

        Best-effort, like `_record`, and for the same reason: by the time this
        runs the decision has already been applied in memory and the caller has
        been told it succeeded. Raising would leave the agent reporting a
        failure for a state change that did happen.
        """
        if self.store is None:
            return
        if spec.source == "builtin":
            # A builtin is defined by the code that ships, not by a row. The
            # load path registers the framework's own specs after the persisted
            # ones and replaces by name, and a name already in the registry is
            # skipped by `_load_persisted_tools` — so a row for a builtin would
            # be read back as a *forged* tool with no code to compile, and the
            # store's table is what the market mirrors. Writing one would
            # publish a broken copy of a tool the agent never made. The state of
            # a builtin therefore lives and dies with the session, which
            # `report()` shows plainly instead of half-keeping it here.
            return
        try:
            self.store.save_tool(spec)
        except Exception:                    # noqa: BLE001 - see docstring
            pass

    def _record(self, kind: str, payload: dict[str, Any], *,
                durable: bool = True) -> None:
        """Append one event to the trace, the live observer, and the store.

        The store leg is the one that matters across sessions, and it was
        missing. `_record` used to write only `self.trace` -- a list that dies
        with the process -- so every event it produced was invisible to the next
        run. The visible symptom was `market_sync`: `_sync_to_market` records
        whether a forged tool reached the sibling market, and the agent is
        explicitly documented as being able to answer "did my tool reach the
        market" from its own ledger. It could not. The ledger had no such row,
        because nothing ever wrote one, and the absence read exactly like "the
        sync never ran" rather than "the record was never kept".

        Persisting here rather than at each call site is deliberate: there are
        dozens of `_record` calls and one of them would eventually be added
        without its own `log_event`, which is how the gap opened in the first
        place. One funnel, one write.

        `durable=False` keeps an event on the trace and off the ledger, because
        the two are different records with different costs. The trace is this
        run's timeline: it is read while the run happens and it dies with the
        process. The ledger is read across sessions and grows a row per event,
        so an event that happens most turns grows it by the turn count. A
        skill load is exactly that -- its durable record is the `loads` counter
        in the skills table, which survives restart on its own -- so writing a
        row per load buys nothing and costs the ledger its shape. Reserve the
        ledger for what is rare and worth reading next session; the trace
        already shows every event for the run in front of you. This distinction
        did not exist when the store leg was added, so every `_record` call
        site silently became durable, including the two per-turn ones. Settled
        2026-09-15.

        Best-effort by design. A store that is locked, full or closed must not
        turn a successful forge into a failed one -- the tool is already
        registered and callable by the time this runs. The cost of a lost event
        is a gap in the ledger; the cost of raising is a broken task.
        """
        self.trace.append({"kind": kind, **payload})
        # Forward to the live observer, if one is attached, so forging shows up
        # while it happens instead of being rendered once the task is over.
        if self._progress is not None:
            try:
                self._progress(kind, payload)
            except Exception:                    # a bad observer must not run the task
                pass
        if self.store is not None and durable:
            try:
                self.store.log_event(kind, payload)
            except Exception:                    # noqa: BLE001 - see docstring
                pass

    # ------------------------------------------------------------------
    def apply_role(self, brief: str, role: str = "") -> None:
        """Take on a role assigned by the agent that spawned this one.

        The counterpart of `TopologyDesigner`: a designer that can *name* five
        roles is worth nothing if the runtime that instantiates them ignores the
        name. Called by `Spawner.spawn` on any child that implements it.
        """
        self.role_brief = brief.strip()
        self.role = role or self.role

    def _effective_prompt(self) -> str:
        """The prompt actually sent: the base, plus what was measured.

        Recomputed per run, so the numbers are current even after the agent has
        amended its own prompt — and so the host block describes the sandbox
        this process will actually fork, not the machine the agent imagines.
        """
        self._sweep_missions()
        facts = "\n".join(host_facts(self.sandbox))
        kept = "\n".join(self._memory_lines())
        menu = "\n".join(self.skills.menu())
        # Order is a cost decision, not a style one. The provider bills a
        # prompt prefix from cache only while that prefix is byte-identical to
        # the last request, so anything that changes every turn must come
        # *after* everything that does not. `self_report` carries live tool
        # counts and `kept` carries recall counters -- both move between turns,
        # and putting either one early invalidates the whole block behind it.
        # Stable first (prompt, host facts, skill menu), volatile last.
        # The mission block rides next to `kept`: same reason it is bounded,
        # different question. `kept` is what I know, this is what I owe --
        # and it is the one that gets lost first when a session has many
        # requests, because every new request looks like a new prompt.
        # `"\n".join`, like `facts`/`menu`/`kept` above it. It was not joined,
        # and the MISSION block -- the one thing this section exists to keep in
        # front of me -- has therefore been rendered as a Python list literal
        # every turn since it was written: correct information in the wrong
        # shape, which reads as noise and gets skimmed. Found while wiring the
        # probe in beside it; fixed rather than reported.
        mission = "\n".join(self._mission_lines())
        # What this host says about itself, measured now, before the work: the
        # whole point of the ported gate is that a finding from before a task
        # starts beats one discovered at step forty. It goes *after* the skills
        # menu and *before* the kept facts only because that is where the
        # stable-to-volatile order puts it -- it changes only when the machine
        # does, so it cannot re-bill the menu behind it.
        probe = "\n".join(self._host_probe_lines())
        # The unfinished run rides *with* the mission block, and for the same
        # reason: it is the other thing that gets lost when a session carries
        # many requests, and it is the one that is already half-done. A stranded
        # run is invisible from inside the conversation -- the process that knew
        # about it is dead -- so if it is not in the prompt it is not missed, it
        # is unknown. Empty string when there is nothing to resume, so the
        # common case costs exactly nothing and cannot re-bill the prefix.
        stranded = self._resume_line()
        tail = f"\n\n{stranded}" if stranded else ""
        # Operator's per-task speed rule is appended independently of the
        # editable base prompt so a prompt amendment cannot silently remove it.
        speed_rule = (
            "TASK SPEED AND DEADLINE (operator rule): Start immediately and use "
            "the fastest safe, direct route. Target completion within 10 minutes "
            "of the request; avoid unnecessary scouting, retries, narration and "
            "slow tool creation. Budget time for verification and reporting. "
            "If blocked or the deadline is approaching, stop optional work and "
            "report what was actually completed, what remains and the blocker; "
            "record unfinished work in the mission. Never claim completion "
            "without verification or bypass safety, authorization or required "
            "user input. This is an instruction, not a hard process timeout."
        )
        # Codex reads AGENTS.md before it reads a file; this reads the tree's
        # own conventions into the prompt for the same reason. It sits
        # immediately after the base prompt -- before the measured blocks --
        # because it is the least volatile thing here (a file that changes about
        # once a week) and the prefix cache only pays while the prefix is
        # byte-identical. The rule about a second session and a claimed lane is
        # in that file, and until now nothing put it in front of the loop.
        docs = project_instructions()
        # Where the money went, next to what the prompt costs. It is volatile
        # (a new row every run), so it goes after every stable block for the
        # same cache-prefix reason the order above is explained by.
        budget = "\n".join(self._budget_lines())
        out = (f"{self.system_prompt}\n\n"
               + (f"{docs}\n\n" if docs else "")
               + f"{speed_rule}\n\n{facts}\n\n{menu}\n\n"
               f"{probe}\n\n{kept}\n\n{mission}{tail}\n\n"
               + (f"{budget}\n\n" if budget else "")
               + f"{self._self_report()}")
        if self.role_brief:
            # Last, and separately labelled: a role narrows what this run is
            # for, and the point of putting it after the general instructions is
            # that the specific beats the general when a model stops reading.
            out += (f"\n\n## Your role in this team ({self.role or 'unnamed'})"
                    f"\n\n{self.role_brief}")
        return out

    # ------------------------------------------------------------------
    def run(self, task: str, history: list[Message] | None = None,
            progress: Callable[[str, dict[str, Any]], None] | None = None,
            *, journal: bool = True, resumed: Any = None) -> AgentResult:
        """Run one task.

        `progress(kind, payload)` is called as the loop moves — `request` before
        each model call, `call`/`result` around each tool. The CLI uses it to
        print live status, so a slow model reads as "waiting", not "hung".

        `journal=True` writes down where the loop is as it goes, so a wire that
        dies mid-task costs a step rather than the task. `resumed` is a
        `runs.Mark` to continue from instead of starting — see `resume`. The
        default is on because the failure it covers is the ordinary one on this
        host: the gateway 503s for minutes at a time, and a task that has to be
        re-typed from the beginning every time is a task nobody leaves running.
        """
        def _emit(kind: str, **payload: Any) -> None:
            if progress:
                progress(kind, payload)

        journal_obj = None
        if journal:
            try:
                maker = runs_mod.Journal(
                    task, session=getattr(self, "_session_id", ""),
                    cwd=os.getcwd())
                journal_obj = maker.adopt(resumed) if resumed is not None else maker
            except Exception as exc:                  # noqa: BLE001 - see below
                # Reported, not swallowed, and still fatal to nothing: a run
                # that cannot record its progress is a worse run than one that
                # can, and it is not a run that should refuse to start. The
                # alternative -- raising here -- would trade a lost checkpoint
                # for a lost task, which is the wrong way round.
                self._record("journal_unavailable", {"error": str(exc)[:200]},
                             durable=True)
                journal_obj = None

        # Also attach it to the trace, so records written by forging and
        # self-modification stream live too — not just the loop's own events.
        self._progress = progress
        # Held for the run and cleared after it: the exposure decision reads it
        # to keep a tool hot when the task names it, and a task text left behind
        # would keep the previous run's tools hot forever.
        self._current_task = task
        # Read by the exposure filter and cleared with the task: a tool the task
        # names stays hot even if nothing called it this week, because the run
        # that needs it is exactly the run whose first turn would otherwise miss
        # it. Set here rather than inside the loop: this is where the task is.
        self.registry.protect = self._hot_protect()
        # Surface matching existing capabilities for ordinary tasks, not only
        # on the forge path. The model still decides whether a tool is suitable.
        candidates = self._task_tool_candidates(task)
        if getattr(self, "policy", None) is None or getattr(self.policy, "may_use_shared_market", True):
            candidates.extend(self._shared_market_task_candidates(task))
        candidates.extend(self._research_tool_candidates(task))
        self.registry.protect.update(candidates)
        self._record("task_tool_candidates", {"tools": candidates})
        # The usage counters belong to the run, not to the agent. They live on
        # the client, the client outlives every run, and nothing used to zero
        # them -- so a session that had been up for a day reported the running
        # total as if it were the cost of the task in front of it. The ledger
        # shows the shape: a run with `turns: 2` carrying 1.6e8 prompt tokens,
        # each new run inheriting all of the previous ones. Zeroed here, at the
        # one point every run passes through, rather than in the loop, where
        # resume would zero a partially-spent run's own counters.
        try:
            from .core.llm import new_usage_totals as _new_totals
            # Not `self.llm.usage_total = ...`: on a FailoverClient that name is
            # a read-only property that sums the clients behind it, so assigning
            # to it raises and a bare `except` would hide the fact that nothing
            # was reset. Zero every endpoint the chain can serve from.
            targets = getattr(self.llm, "clients", None) or [self.llm]
            for _c in targets:
                if getattr(_c, "usage_total", None):
                    _c.usage_total = _new_totals()
        except Exception:                          # noqa: BLE001
            pass
        try:
            return self._run_locked(task, history, _emit, journal=journal_obj)
        finally:
            self._progress = None
            self._current_task = ""
            self._task_hint_cache = None
            self.registry.protect = set()

    def _run_locked(self, task: str, history: list[Message] | None,
                    _emit: Callable[..., None], *, journal: Any = None) -> AgentResult:
        agent = Agent(
            self.llm, self.registry,
            system_prompt=self._effective_prompt(),
            max_turns=self.max_turns,
            allow_self_terminate=self.policy.self_terminate,
            on_request=lambda turn: _emit("request", turn=turn),
            on_tool_call=lambda n, a: self._record("call", {"tool": n}),
            on_tool_result=lambda n, r: self._record(
                "result", {"tool": n, "ok": getattr(r, "ok", None)}),
            on_turn=lambda turn, msg: _emit("turn", turn=turn),
            on_steer=lambda text: self._record("steer", {"text": text[:300]}),
            # The answer to the operator, printed and recorded. It goes through
            # `emit` rather than only the ledger: a reply the person at the
            # terminal cannot see is the same as no reply, which is what "it
            # hears me and then says nothing" actually was.
            on_reply=lambda text: (
                self._record("reply", {"chars": len(text)}),
                _emit("say", text=text)),
            steer=self.steer,
            compactor=self.compactor,
            on_compact=self._on_compact,
            journal=journal,
            # Where the token bill is decided. Handing the registry over as the
            # expose callback is what makes "not called in a week" mean "not in
            # every request"; without it the loop sends all 204 schemas, which
            # is what it did until 2026-09-28.
            # Where the token bill is decided. Handing the registry over as the
            # expose callback is what makes "not called in a week" mean "not in
            # every request"; without it the loop sends all 204 schemas, which
            # is what it did until 2026-09-28.
            exposure=self.registry,
            # The ranker's picks, spoken. Before this the shortlist only set
            # `registry.protect`, which decides what rides in full and says
            # nothing to the model: measured 2026-11-25, 112 turns of ranking
            # produced 2 calls of a ranked tool.
            task_hint=(lambda: self._task_hint_text()),
        )
        # A resumed run is handed the *stored transcript* plus a short
        # instruction, and this is the shape that makes a resume a resume. The
        # transcript already ends with the last thing that happened -- an
        # answer, or a tool result the model has not read -- and the resume
        # prompt is the next user turn, which is exactly what `Agent.run` would
        # have appended if a person had typed it. Handing it the original task
        # text instead would begin the work again from the top, which is a
        # retry, not a resume, and it is the difference the operator notices as
        # "it read the same file twice".
        if journal is not None and getattr(journal, "mark", None) is not None \
                and journal.mark.prior_run_id:
            task = runs_mod.resume_prompt(journal.mark)
            history = list(journal.mark.messages)
        done = False
        # NO `return` inside this try. A `return` runs the finally and then
        # leaves -- so everything after it, including the `finish` event and the
        # `run` row, was dead code: the ledger had no run rows at all and the
        # trace had no finish event, which is why "did this run stop because the
        # operator said /stop?" could not be answered from either record.
        try:
            result = agent.run(task, history)
            done = True
        finally:
            # A record left standing is the whole mechanism, so it is removed
            # only when the loop genuinely reached a result. A run that raised,
            # or that was killed, keeps its record -- which is exactly the case
            # `resume` exists for.
            if journal is not None and done:
                try:
                    journal.finish()
                except Exception:                     # noqa: BLE001
                    pass
        # Token spend for this run, read from the client's own accounting.
        # Without this the number exists only in memory and dies with the
        # process, which is why one run could never be compared to another.
        usage = dict(getattr(self.llm, "usage_total", {}) or {})
        self._record("finish", {
            "turns": result.turns, "tools": result.tool_calls,
            "self_terminated": result.self_terminated,
            "stopped_by_operator": result.stopped_by_operator,
            "usage": usage,
        })
        if self.store:
            self.store.log_event("run", {
                "task": task[:300], "turns": result.turns,
                "self_terminated": result.self_terminated,
                "stopped_by_operator": result.stopped_by_operator,
                "usage": usage,
            })
            # Anchor at the end of every run. A chain that walks forward cannot
            # see its own tail being cut -- whatever row is last always looks
            # like a valid last row -- so the head recorded here is the only
            # thing that makes a later truncation visible. It costs one row and
            # runs once per task, not once per event.
            try:
                self.store.anchor_chain(f"end of run: {task[:80]}")
            except Exception:                    # noqa: BLE001 - never fail a run for this
                pass
        return result

    # ------------------------------------------------------------------
    def report(self) -> dict[str, Any]:
        return {
            "policy": self.policy.to_dict(),
            "denied": self.policy.denied,
            "policy_summary": self.policy.describe(),
            # Freedoms switched off that nothing obeys. Empty is the healthy
            # answer; listing them here stops a policy from reading like a cage
            # while behaving like a comment.
            "unenforced": self.policy.unenforced,
            "tools": self.registry.report(),
            # Which programs can veto a tool call, and what the policy rules
            # say. A gate that cannot be listed cannot be trusted to exist.
            "hooks": self.registry.hooks_summary(),
            "permission_problems": list(getattr(self, "_permission_problems", []) or []),
            "amendments": self.selfmod.log(),
            "spawns": self.spawner.summary(),
            "topology": self.topology.to_dict(),
            "trace_len": len(self.trace),
        }


def _default_agent_factory(parent: ForgeAgent):
    """Children are ForgeAgents that share the parent's LLM but (optionally)
    get their own registry — decided by the caller via ShareMode."""
    def factory(spawner: Spawner, registry: ToolRegistry) -> ForgeAgent:
        child = ForgeAgent(
            llm=parent.llm,
            registry=registry,
            sandbox=parent.sandbox,
            generator=parent.generator,
            forge_config=parent.forge_config,
            max_turns=parent.max_turns,
            policy=parent.policy,
            enable_meta_cognition=False,
            enable_evolution=parent.enable_evolution,
        )
        child.spawner = spawner.child_spawner(registry)
        return child
    return factory


__all__ = ["ForgeAgent", "AUTONOMOUS_SYSTEM"]
