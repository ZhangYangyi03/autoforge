"""Command-line entry point: `autoforge`, installed as `auto`.

    auto                    talk to the agent (bare invocation, on a terminal)
    auto web                serve the harness UI — one command, no build step
    auto run "<task>"       run one task through a chosen mode, headless
    auto modes              list the runtime modes (standard / minimal)
    auto setup              one-time wizard: provider, key, model -> config file
    auto config             show the effective settings and where each came from
    auto forge "<need>"     forge one tool, one shot, and stop
    auto list               show what the last forge produced

Global flags (also settable via environment, and persisted by `auto setup`):
    --model NAME        AUTOFORGE_MODEL       default DeepSeek-V4.1-Flash
    --base-url URL      AUTOFORGE_BASE_URL    default https://aiping.cn/api/v1
    --api-key KEY       AUTOFORGE_API_KEY     falls back to AIPING_API_KEY
    --fast              AUTOFORGE_FAST=1      drop the LLM-driven checks
    --max-tokens N      AUTOFORGE_MAX_TOKENS  default 32768
    --no-proxy          AUTOFORGE_PROXY=0     for local endpoints

Resolution order is flag > environment > ~/.autoforge/config.json > default.
The file is what `auto setup` writes, and it exists so that configuring this
once is enough: an environment variable set after a terminal was opened is
invisible to that terminal, which makes "it worked a minute ago" a real and
confusing failure. Run `auto config` to see which layer supplied what.

Everything the agent does is decided by its own policy; the flags here only
configure the model and how hard the verifier looks.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import __version__, configfile, setup_wizard
from .agent import ForgeAgent
from .autonomy.policy import (CONFIRM_REQUIRED, FULL_FREEDOM, SUPERVISED,
                             AutonomyPolicy)
from .core.llm import DEFAULT_MAX_TOKENS, FailoverClient, LLMAborted, OpenAICompatClient
from .core.lineedit import LineEditor
from .core.steering import Steering
from .forge.generator import LLMToolGenerator
from .forge.pipeline import ForgeConfig
from .forge.sandbox import Sandbox
from .forge.verifier import ToolVerifier
from .schedule import Schedule
from .store import ToolStore
from .tools.registry import ToolRegistry

MODES = ("standard", "minimal")

# The relay itself lives in `configfile` so the vision client honours the same
# switch; this name is kept so the callers below read unchanged.
PROXIES = configfile.PROXIES

_C = "\033[36m"
_D = "\033[2m"
_G = "\033[32m"
_Y = "\033[33m"
_R = "\033[0m"


def _tty() -> bool:
    return sys.stdout.isatty()


def _c(code: str, text: str) -> str:
    return f"{code}{text}{_R}" if _tty() else text


# ----------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------
def _resolve(args: argparse.Namespace, *, strict: bool = True) -> tuple[dict, dict[str, str]]:
    """Merge flag > env > config file > default, recording where each value came from.

    The source map is not decoration: when a value is wrong, the first useful
    question is always "where did it come from", and the answer is
    unfalsifiable from the value alone. `auto config` prints it.

    `strict=False` reports a missing key instead of refusing to run, which is
    what `auto config` needs — the whole point there is to show you what is.
    """
    saved = configfile.load()
    src: dict[str, str] = {}

    def pick(field: str, flag, *env_names: str, default=None):
        if flag not in (None, ""):
            src[field] = "flag"
            return flag
        for name in env_names:
            value = os.environ.get(name)
            if value not in (None, ""):
                src[field] = f"env {name}"
                return value
        # A credential field may live in the vault instead of the config file.
        # This sits *between* the environment and the file, and the order is the
        # point: a flag or a variable is a deliberate statement about this one
        # run, while the file is the durable copy -- and where the two durable
        # copies disagree, the vault is the one that was not sitting in plaintext
        # in the same directory as the backups. `get_secret` returns the plaintext
        # value only as a fallback, and the source is recorded either way, so
        # `auto config` can still say where a key came from.
        if field in _VAULTED:
            from . import vault as _vault

            value, where = _vault.get_secret(field, fallback=saved.get(field))
            if where == "vault":
                src[field] = "vault"
                return value
        value = saved.get(field)
        if value not in (None, ""):
            # Just "config": the path is printed once in the header, and repeating
            # it on every row buries the one thing this column is for — telling
            # env apart from file apart from default at a glance.
            src[field] = "config"
            return value
        src[field] = "default"
        return default

    base = str(pick("base_url", args.base_url, "AUTOFORGE_BASE_URL",
                    default="https://aiping.cn/api/v1"))
    model = str(pick("model", args.model, "AUTOFORGE_MODEL",
                     default="DeepSeek-V4.1-Flash"))
    local = any(h in base for h in ("127.0.0.1", "localhost"))
    # `AIPING_API_KEY` is provider-specific: it may only stand in as the key when
    # the endpoint actually is aiping. Treating it as a generic fallback is how
    # a DeepSeek run got handed the aiping key and came back 401 — the base_url
    # had changed but the credential had not, and nothing in the output said so.
    key_env = ["AUTOFORGE_API_KEY"]
    if "aiping" in base:
        key_env.append("AIPING_API_KEY")
    key = str(pick("api_key", args.api_key, *key_env, default=""))
    if not key:
        if not local:
            if strict:
                # Name the variable that actually works here: suggesting
                # AIPING_API_KEY on a non-aiping endpoint sends the reader down
                # a path the resolver has deliberately closed.
                env_hint = ("AIPING_API_KEY or AUTOFORGE_API_KEY" if "aiping" in base
                            else "AUTOFORGE_API_KEY")
                raise SystemExit(
                    f"no API key: run `auto setup` once, or set {env_hint}, or\n"
                    "pass --api-key, or point --base-url at a local server\n"
                    "(e.g. http://127.0.0.1:11434/v1)"
                )
            src["api_key"] = "unset — run `auto setup`"
        else:
            key = "ollama"
            src["api_key"] = "not needed (local endpoint)"

    if args.no_proxy or args.proxy == "0":
        use_proxy = False
        src["proxy"] = "flag"
    elif args.proxy == "1":
        use_proxy = True
        src["proxy"] = "flag"
    elif saved.get("proxy") is not None and not local:
        use_proxy = bool(saved["proxy"])
        src["proxy"] = "config"
    else:
        use_proxy = not local
        src["proxy"] = "default (off for local endpoints)"

    fast = bool(args.fast or os.environ.get("AUTOFORGE_FAST", "") == "1"
                or saved.get("fast") is True)
    src["fast"] = "flag" if args.fast else ("env AUTOFORGE_FAST" if
                                            os.environ.get("AUTOFORGE_FAST") == "1"
                                            else ("config" if saved.get("fast") else "default"))
    if args.max_tokens:
        max_tokens, src["max_tokens"] = args.max_tokens, "flag"
    else:
        max_tokens = int(pick("max_tokens", None, "AUTOFORGE_MAX_TOKENS",
                              default=DEFAULT_MAX_TOKENS))

    # A chain, not one endpoint. `fallbacks` in the config is the list of
    # endpoints to try when the primary is down, each as {base_url, model,
    # api_key}; a fallback inherits the primary's model and key when it names
    # neither, because the common case is the same model behind a second
    # route. The primary stays first, and the chain is only ever consulted on
    # failure -- so a healthy gateway is never quietly swapped for a different
    # model.
    endpoints = [{"base_url": base, "model": model, "api_key": key}]
    dropped: list[str] = []
    fallbacks = saved.get("fallbacks")
    primary_host = urlparse(base).netloc.lower()
    if isinstance(fallbacks, list):
        for item in fallbacks:
            if not isinstance(item, dict):
                continue
            fb_base = str(item.get("base_url") or "").strip()
            if not fb_base:
                continue
            fb_host = urlparse(fb_base).netloc.lower()
            same_provider = fb_host == primary_host
            fb_key = str(item.get("api_key") or "").strip()
            # The credential is inherited ONLY within one provider. This is not
            # tidiness: the run that handed a DeepSeek endpoint the aiping key
            # came back 401, and the failure named neither the endpoint nor the
            # key -- the base_url had changed and the credential had not. A
            # fallback on another host without a key of its own is therefore
            # dropped and said out loud, rather than quietly given the wrong key.
            if not fb_key:
                if not same_provider:
                    dropped.append(f"{fb_base} (different host, no api_key of its own)")
                    continue
                fb_key = key
            endpoints.append({
                "base_url": fb_base,
                "model": str(item.get("model") or model),
                "api_key": fb_key,
            })
    src["fallbacks"] = ("config" if len(endpoints) > 1
                        else ("config (all unusable)" if dropped else "none configured"))
    if dropped:
        src["fallbacks_dropped"] = "; ".join(dropped)

    policy_name, policy_src = _resolve_policy(args, saved, src)
    return ({"base": base, "model": model, "key": key, "proxy": use_proxy,
             "fast": fast, "max_tokens": max_tokens, "policy": policy_name,
             "endpoints": endpoints}, src)


POLICIES = {"full": FULL_FREEDOM, "supervised": SUPERVISED}


def _policy_for(name: str) -> AutonomyPolicy:
    """A *copy* of the named preset.

    selfmod.amend applies changes with setattr on the live object, so handing
    out the module-level singleton would let one session's set_autonomy leak
    into every agent built afterwards — including children. Each agent gets its
    own instance.
    """
    preset = POLICIES.get(name)
    if preset is None:
        raise SystemExit(f"unknown policy {name!r} (have: {', '.join(POLICIES)})")
    return replace(preset)


def _resolve_policy(args: argparse.Namespace, saved: dict, src: dict) -> tuple[str, str]:
    """Which autonomy policy to build the agent with.

    A preset nobody can select is the same as no preset at all, so the name is
    resolved here and threaded into everything downstream.
    """
    flag = getattr(args, "policy", None)
    if flag:
        src["policy"] = "flag"
        return flag, "flag"
    env = os.environ.get("AUTOFORGE_POLICY", "").strip().lower()
    if env:
        if env not in POLICIES:
            raise SystemExit(f"unknown AUTOFORGE_POLICY={env!r} (have: {', '.join(POLICIES)})")
        src["policy"] = "env AUTOFORGE_POLICY"
        return env, "env"
    cfg = str(saved.get("policy") or "").strip().lower()
    if cfg:
        if cfg not in POLICIES:
            raise SystemExit(f"unknown policy={cfg!r} in config (have: {', '.join(POLICIES)})")
        src["policy"] = "config"
        return cfg, "config"
    src["policy"] = "default"
    return "full", "default"


#: Config fields that may be held in the vault rather than the file.
#:
#: Only the one that is actually plaintext in the file today. A longer list
#: written speculatively would be a list of fields nobody has moved, and the
#: next reader could not tell which of them the vault really holds.
_VAULTED = frozenset({"api_key"})


def _config(args: argparse.Namespace) -> dict:
    return _resolve(args)[0]


class _TerminalConfirmer:
    """Ask the operator, on the terminal, before a gated tool runs.

    Answers the gate's three-way question: True (yes), False (no), None (nobody
    to ask). Silence is never a yes — an empty line, a Ctrl-C, a closed stdin,
    or a worker thread with a browser on the other end all answer None, and the
    gate refuses on None.

    The prompt names the switch, the tool and the arguments: an approval prompt
    that does not say what is being approved trains its reader to say yes
    without looking, which is worse than having no prompt at all.
    """

    def __init__(self, *, stream: Any = None) -> None:
        self._stream = stream            # injectable so a test can read it back

    def _usable(self) -> bool:
        # A worker thread has no terminal of its own even when the process does.
        # The web harness runs agents in threads, so prompting there would block
        # a request on input nobody can see.
        if threading.current_thread() is not threading.main_thread():
            return False
        try:
            return sys.stdin.isatty()
        except Exception:                                    # noqa: BLE001
            return False

    def __call__(self, tool: str, arguments: dict,
                 freedoms: list[str]) -> bool | None:
        if not self._usable():
            return None
        out = self._stream or sys.stdout
        print(_c(_Y, "\n  -- confirmation gate --"), file=out)
        print(f"  {tool!r} needs {', '.join(freedoms)}, which your policy has off.",
              file=out)
        if arguments:
            shown = json.dumps(arguments, ensure_ascii=False, default=str)
            print(f"  arguments: {shown[:400]}{'...' if len(shown) > 400 else ''}",
                  file=out)
        try:
            reply = input(f"{_c(_C, 'allow>')} [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print(file=out)
            return None
        return reply in ("y", "yes")


def _client_for(cfg: dict, endpoint: dict) -> OpenAICompatClient:
    """One endpoint as a client, with the settings the run already resolved."""
    return OpenAICompatClient(
        model=endpoint["model"], base_url=endpoint["base_url"],
        api_key=endpoint["api_key"], timeout=600,
        proxies=PROXIES if cfg["proxy"] else None,
    )


def _build_llm(cfg: dict):
    """The model client for a run: one endpoint, or a chain if configured.

    A threshold rather than a wrapper always: with no fallbacks configured this
    returns the plain client, because a one-element FailoverClient would only add
    a layer between the run and its usage counters for nothing. The chain exists
    for the measured failure -- a gateway that is up, fast and correct for six
    calls and then 503 for minutes -- and for that, the retry ladder underneath
    is not enough on its own.
    """
    endpoints = cfg.get("endpoints") or [
        {"base_url": cfg["base"], "model": cfg["model"], "api_key": cfg["key"]}]
    clients = [_client_for(cfg, e) for e in endpoints]
    return clients[0] if len(clients) == 1 else FailoverClient(clients)


def _build(cfg: dict, *, meta_cognition: bool = True) -> ForgeAgent:
    llm = _build_llm(cfg)
    sandbox = Sandbox(timeout=30.0)
    verifier = ToolVerifier(
        llm, sandbox=sandbox,
        run_adversarial_check=not cfg["fast"],
        run_trigger_check=not cfg["fast"],
        run_negative_check=not cfg["fast"],
        # Deliberately NOT tied to --fast. --fast skips the two LLM-driven
        # checks because they cost a model call; the claim gate costs a few
        # sandbox runs, and skipping it is how a tool that answers every
        # question with the same number gets sealed as verified.
        run_claim_check=True,
    )
    agent = ForgeAgent(
        llm=llm,
        registry=ToolRegistry(),
        sandbox=sandbox,
        generator=LLMToolGenerator(llm, max_tokens=cfg["max_tokens"]),
        forge_config=ForgeConfig(promote_on_pass=True, max_rounds=2),
        policy=POLICIES.get(cfg.get("policy", "full"), FULL_FREEDOM),
        enable_meta_cognition=meta_cognition,
        confirmer=_TerminalConfirmer(),
    )
    # __post_init__ built its own verifier; make both points honour --fast so
    # the agent can never disagree with itself about whether a tool passed.
    agent.verifier = verifier
    agent.pipeline.verifier = verifier
    return agent


def _build_mode(cfg: dict, mode: str = "standard"):
    """Build the agent that a runtime mode names.

    This is the single seam the web harness and `auto run` share: a mode is an
    assembly of the same parts, not a separate program.

      standard — the full forging agent, with a store so sealed tools persist
      minimal  — two tools (bash + str_replace_editor), no forging
    """
    if mode not in MODES:
        raise SystemExit(f"unknown mode {mode!r} (have: {', '.join(MODES)})")

    if mode == "minimal":
        from .modes import MinimalAgent

        llm = _build_llm(cfg)
        # The control group carries a policy too, so an A/B against standard
        # compares like with like. Under the default preset nothing changes:
        # bash stays ungated, which is what the comparison depends on.
        return MinimalAgent(llm=llm, cwd=os.getcwd(),
                            policy=_policy_for(cfg.get("policy", "full")),
                            confirmer=_TerminalConfirmer())

    agent = _build(cfg)
    # The CLI's `forge` writes JSON artifacts by hand; the harness wants the
    # sealed tool to survive the session, so it gets a store.
    try:
        # One call, so the store is never attached without the recorders that
        # depend on it being attached -- the egress gateway and the control plane
        # among them. `attach_store` is what binds those; assigning `agent.store`
        # directly would leave every receipt counted and none written.
        agent.attach_store(ToolStore(os.environ.get("AUTOFORGE_DB") or None))
    except Exception as exc:                                   # noqa: BLE001
        # A silent fallback here is indistinguishable from "this agent has no
        # memory", which is exactly how it reads from the inside. Print the
        # traceback so the next failure names its own cause instead of leaving
        # the operator to guess at a path.
        import traceback

        print(f"{_c(_Y, 'note:')} tool store unavailable ({exc!r}); sealed tools "
              f"live for this session only")
        traceback.print_exc()
    return agent


def _describe(cfg: dict, agent: ForgeAgent) -> None:
    # The chain is printed when there is one, because a run that silently
    # answered from its second endpoint is indistinguishable afterwards from one
    # that answered from its first -- and "which model actually wrote this" is
    # not a question to reconstruct from a log.
    chain = ""
    endpoints = cfg.get("endpoints") or []
    if len(endpoints) > 1:
        chain = ("  |  chain " + " -> ".join(
            f"{e['model']}@{urlparse(e['base_url']).netloc}" for e in endpoints))
    print(_c(_D, f"model {cfg['model']}  |  {cfg['base']}  |  "
                 f"{'FAST' if cfg['fast'] else 'full'} checks  |  "
                 f"proxy={cfg['proxy']}  |  policy={cfg.get('policy', 'full')}"
                 f"{chain}"))


# ----------------------------------------------------------------------
# trace rendering (shared by chat and forge)
# ----------------------------------------------------------------------
def _show_trace(agent: ForgeAgent, from_idx: int, skip_streamed: bool = False,
                emit=None) -> None:
    """The decision log for one task.

    With `skip_streamed`, the kinds the live line already narrated are dropped —
    so a run that was watched live ends with the few events that need saying
    twice, not a replay of everything already on screen.

    `emit` is how a line reaches the terminal. `chat` passes the steering
    channel's, because in an interactive session the input line is owned by the
    line editor and a bare `print` would land on top of it.
    """
    say = emit or print
    err_rounds = {ev.get("round") for ev in agent.trace[from_idx:]
                  if ev.get("kind") == "forge_error"}
    for ev in agent.trace[from_idx:]:
        kind = ev.get("kind", "")
        if skip_streamed and kind in _LiveRun.STREAMED:
            continue
        if kind == "call":
            say(_c(_D, f"  -> {ev.get('tool')}"))
        elif kind == "forge_attempt":
            # Failures only: a success is reported once, by forge_done. A round
            # already narrated as a forge_error is not repeated here either.
            if ev.get("accepted") or ev.get("round") in err_rounds:
                continue
            err = str(ev.get("error") or "verification failed")[:64]
            say(f"{_c(_Y, '  round')} {ev.get('round')}: {err}")
        elif kind == "forge_done":
            ok = ev.get("ok")
            name = ev.get("name") or ev.get("tool") or "?"
            say(f"  {_c(_G, 'sealed') if ok else _c(_Y, 'rejected')} {name}")
        elif kind == "auto_quarantine":
            say(f"{_c(_Y, '  quarantined')} {ev.get('name', '?')} (failed review)")
        else:
            line = _LiveRun._milestone(kind, ev)
            if line:
                say(f"  {line}")


def _print_checks(result) -> None:
    for a in result.attempts:
        if a.error:
            print(f"  round {a.round}: {_c(_Y, 'error')} {a.error}")
        if a.report:
            for c in a.report.checks:
                tag = _c(_G, "PASS") if c.passed else _c(_Y, "FAIL")
                print(f"    [{tag}] {c.name}: {str(c.detail)[:96]}")


# ----------------------------------------------------------------------
# live progress — a slow model must read as "waiting", never as "hung"
# ----------------------------------------------------------------------
class _LiveRun:
    """Prints what the loop is doing while it does it.

    The reason this exists: `run` used to render the trace only after the whole
    task finished, so a model taking 40s per turn produced pure silence and no
    way to tell a slow request from a wedged process. Two signals fix that —
    an immediate line the moment each request goes out, and a ticking counter
    on that same line while the response is in flight.

    `editor` is the terminal's line editor, when `chat` has one. Everything
    then routes through it: the heartbeat gets a row of its own above the input
    line, and progress lines are written *above* it rather than over it. Without
    one (a pipe, `run`, a test) the rendering is the `\\r`-rewrite it always was.
    """

    WIDTH = 72

    #: How often the beat thread wakes to look at the clock. The report below
    #: is exact only to this granularity, so the two travel together: the
    #: silence guarantee is `REPORT_EVERY + BEAT_SECONDS`, worst case.
    BEAT_SECONDS = 1.0

    #: The longest the operator may go without seeing a line. Their number, and
    #: it is the *cadence* they asked for -- "every 30 seconds, one line per
    #: step, like you do" -- not merely the 100s they will tolerate. Set against
    #: the tolerance it left holes: a 41s forge round and a 58s model wait both
    #: sat under a 60s ceiling and so reported nothing, which reads exactly like
    #: a hung process. The ceiling has to sit *below* the pauses a real run
    #: produces, or it never fires when it matters.
    #: It is a ceiling on silence, not a period -- a run that is already
    #: narrating itself never emits one.
    REPORT_EVERY = 30.0

    def __init__(self, stream=None, editor=None) -> None:
        self.stream = stream or sys.stdout
        self.editor = editor if editor is not None and editor.available else None
        self.t0 = time.time()
        self.live = bool(self.editor) or bool(getattr(self.stream, "isatty", lambda: False)())
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._waiting_since: float | None = None
        self._ticks = 0
        self._thread: threading.Thread | None = None
        #: Whether a run is in progress. Tracked explicitly because "is a run
        #: happening" is not the same question as "is it waiting on the model":
        #: a sandbox call or a forge round is neither, and those are exactly the
        #: stretches that used to go silent.
        self._running = False
        #: When the operator last saw a line. Every narrated event resets it, so
        #: what the heartbeat enforces is a bound on *silence* -- there is never
        #: a `REPORT_EVERY`-long stretch in which nothing is said.
        self._last_report = time.time()
        # Where the run is, for `/status`: published as the loop moves, read by
        # whoever asks. Kept here rather than in the steering channel because
        # this object already sees every event.
        self._turn = 0
        self._last_tool: str | None = None
        self._forging: str | None = None
        # Which round of the forge is running, and when it began. `_forging`
        # holds the need, which is the same string in round 1 as in round 4 --
        # on its own it makes every heartbeat line identical, and a run that
        # repeats itself word for word reads as a run that is stuck repeating
        # itself. These two are what make each line say something new.
        self._forge_round: int | None = None
        self._forge_since: float | None = None
        # The round whose failure was already narrated as a forge_error, so the
        # attempt line that follows it doesn't say the same thing twice.
        self._err_round: int | None = None

    # -- plumbing ------------------------------------------------------
    def _write(self, text: str) -> None:
        if self.editor is not None:
            with self._lock:
                self.editor.write(text)
            return
        with self._lock:
            self.stream.write(text)
            self.stream.flush()

    def _width(self) -> int:
        """How wide the line can be before the terminal wraps it.

        A tick line longer than the window wraps, and a wrapped tick line
        cannot be erased by rewriting one row — it leaves a tail behind. The
        previous fixed 72 was wrong on any terminal that is not 72 columns.
        """
        if not self.live:
            return self.WIDTH
        try:
            return max(20, shutil.get_terminal_size().columns)
        except Exception:                 # noqa: BLE001 - width is a nicety
            return self.WIDTH

    def _tickline(self, text: str) -> None:
        if self.editor is not None:
            with self._lock:
                self.editor.tick(text[:self._width() - 1])
        elif self.live:
            # Erase to end of line rather than padding with spaces: padding is
            # only correct if the width guess matches the terminal's.
            self._write("\r" + text[: self._width() - 1] + "\x1b[K")
        else:
            self._write(text + "\n")

    def _clear(self) -> None:
        if self.editor is not None:
            # The editor erases its own input area on every write; a `\r`
            # rewrite on top of it would land in the middle of the line being
            # typed, which is the bug this whole class of changes is about.
            return
        if self.live:
            self._write("\r" + " " * self._width() + "\r")

    def _stamp(self) -> str:
        return time.strftime("%H:%M:%S")

    def _elapsed(self) -> str:
        return f"{time.time() - self.t0:.1f}s"

    # -- lifecycle -----------------------------------------------------
    def start(self) -> "_LiveRun":
        # Started even when nobody is at a terminal. A piped run -- the one
        # being teed into a log -- has exactly the same long silences, and the
        # report line is precisely what its log is missing. Only the every-
        # second tick is gated on a live terminal, below.
        self._thread = threading.Thread(target=self._beat, daemon=True)
        self._thread.start()
        return self

    def _beat(self) -> None:
        while not self._stop.wait(self.BEAT_SECONDS):
            if self._running and time.time() - self._last_report >= self.REPORT_EVERY:
                self._report()
            # The tick is a rewrite in place, so it is only meaningful where
            # something can be rewritten. Piped to a file it would append one
            # line per second, all of them saying the same thing.
            if not self.live or self._waiting_since is None:
                continue
            secs = int(time.time() - self._waiting_since)
            if secs >= 1 and secs != self._ticks:
                self._ticks = secs
                self._tickline(f"      … waiting on model ({secs}s)")

    def _report(self) -> None:
        """Say where the run is, on a line that stays put.

        The tick line is rewritten in place every second, which makes it a
        picture of *now* and not a record: scroll back and the ticks are gone.
        So a run could be alive, ticking, and still read as silence -- which is
        the complaint this answers. Every `REPORT_EVERY` seconds of quiet also
        gets a real line, in the same shape as the event lines above it, so the
        transcript shows the work continuing instead of a gap.
        """
        self._clear()
        if self._forging:
            doing = f"still forging {self._forging}"
            if self._forge_round:
                spent = int(time.time() - (self._forge_since or time.time()))
                doing += f" · round {self._forge_round} · {spent}s in this round"
        elif self._waiting_since is not None:
            doing = (f"still waiting on the model "
                     f"({int(time.time() - self._waiting_since)}s)")
        else:
            doing = "still working"
        bits = [f"turn {self._turn or '-'}"]
        if self._last_tool:
            bits.append(f"last tool: {self._last_tool}")
        self._write(f"  [{self._stamp()}] +{self._elapsed()}  {doing}"
                    f"  ·  {'  ·  '.join(bits)}\n")
        self._last_report = time.time()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self._clear()

    # -- the callback handed to ForgeAgent.run -------------------------
    def __call__(self, kind: str, payload: dict) -> None:
        # Every narrated event is the operator seeing something, so it restarts
        # the silence clock: the heartbeat has nothing to add while a run is
        # already talking, and a line it does add is a line they did not need.
        self._running = True
        self._last_report = time.time()
        if kind == "request":
            self._clear()
            self._turn = payload.get("turn") or self._turn
            self._waiting_since = time.time()
            self._ticks = 0
            self._write(f"  [{self._stamp()}] turn {payload.get('turn')} "
                        f"+{self._elapsed()}  asking the model…\n")
        elif kind == "call":
            self._clear()
            self._waiting_since = None
            self._last_tool = str(payload.get("tool"))
            self._write(f"  [{self._stamp()}] +{self._elapsed()}  "
                        f"-> {payload.get('tool')}\n")
        elif kind == "result":
            self._waiting_since = time.time()      # model turn resumes
            self._ticks = 0
        elif kind == "say":
            # The run answering the operator mid-flight. It is an event, not a
            # tick: clearing first keeps it off the status line being rewritten
            # every second, and the `agent>` label is what makes it readable as
            # the agent talking rather than the harness narrating.
            self._clear()
            self._write(f"  [{self._stamp()}] +{self._elapsed()}  "
                        f"agent> {payload.get('text', '')}\n")
            self._waiting_since = time.time()
            self._ticks = 0
        elif kind == "forge_start":
            # Forging costs a model turn per round — the longest silence in the
            # whole run, so it starts the heartbeat before the first request.
            self._clear()
            self._forging = str(payload.get("need", ""))[:48]
            self._forge_round = 1
            self._forge_since = time.time()
            self._waiting_since = time.time()
            self._ticks = 0
            total = payload.get("max_rounds")
            self._write(f"  [{self._stamp()}] +{self._elapsed()}  "
                        f"forging {str(payload.get('need', ''))[:48]} "
                        f"(round 1 of {total or '?'})…\n")
        elif kind == "forge_attempt":
            # Only failures are worth a line: a success is reported once, by
            # forge_done, so the reader never sees "round 1: accepted" followed
            # immediately by "sealed". Failures are the interesting case anyway
            # — they are why a forge takes more than one round.
            #
            # Before the branch, not inside it: `forge_attempt` is the only
            # signal that one round ended and the next began. If only the
            # failure path moved the round on, a forge whose rounds keep coming
            # back clean-then-worse would report round 1 forever, which is the
            # frozen line by another route.
            self._forge_round = payload.get("round")
            self._forge_since = time.time()
            if not payload.get("accepted"):
                if payload.get("round") == self._err_round:
                    # Same failure, already reported as a forge_error above.
                    return
                self._clear()
                self._waiting_since = time.time()   # another round is coming
                err = str(payload.get("error") or "verification failed")[:60]
                # The duration is the difference between "hard need" and "that
                # round took eleven minutes": without it they read identically.
                spent = payload.get("duration_ms")
                took = f" ({int(spent / 1000)}s)" if spent else ""
                self._write(f"  [{self._stamp()}] +{self._elapsed()}  "
                            f"round {payload.get('round')}{took}: {err}\n")
        elif kind == "forge_error":
            # The exception that ended a round — louder than the attempt line,
            # so it takes the round slot and the attempt stays quiet.
            self._clear()
            self._waiting_since = None
            self._err_round = payload.get("round")
            self._forging = None
            futile = " (no point retrying)" if payload.get("futile") else ""
            self._write(f"  [{self._stamp()}] +{self._elapsed()}  "
                        f"forge error: {str(payload.get('error', ''))[:60]}{futile}\n")
        elif kind == "forge_done":
            self._clear()
            self._waiting_since = None
            self._forging = None
            self._forge_round = None
            self._forge_since = None
            ok = payload.get("ok")
            name = payload.get("name") or payload.get("need") or "?"
            rounds = payload.get("rounds")
            verdict = "sealed" if ok else "forge failed"
            self._write(f"  [{self._stamp()}] +{self._elapsed()}  "
                        f"{verdict} {name} ({rounds} round(s))\n")
        elif kind == "forge_aborted":
            # Its own branch, not a `forge_done` with ok=False: the reader has
            # to be able to tell "the tool was judged and failed" from "you
            # interrupted before it was judged", and only one of those means
            # the need is hard.
            self._clear()
            self._waiting_since = None
            self._forging = None
            self._forge_round = None
            self._forge_since = None
            why = str(payload.get("reason", "interrupted"))
            self._write(f"  [{self._stamp()}] +{self._elapsed()}  "
                        f"forge stopped before a verdict — {why}\n")
        elif kind == "auto_quarantine":
            self._clear()
            self._write(f"  [{self._stamp()}] +{self._elapsed()}  "
                        f"quarantined {payload.get('name', '?')}\n")
        elif kind in ("amendment",):
            self._clear()
            self._write(f"  [{self._stamp()}] +{self._elapsed()}  "
                        f"amended self: {payload.get('field', '?')}\n")
        elif kind == "turn":
            self._waiting_since = None
        else:
            line = self._milestone(kind, payload)
            if line:
                self._clear()
                self._write(f"  [{self._stamp()}] +{self._elapsed()}  {line}\n")

    # -- the rare, load-bearing events ---------------------------------
    # Not every record deserves a line. These do: they change what the agent
    # *is* (its tools, its prompt, its team), and they were previously invisible
    # until the task ended — the exact silence this class exists to remove.
    @staticmethod
    def _milestone(kind: str, p: dict) -> str | None:
        if kind == "evolve":
            verdict = "improved" if p.get("improved") else "no improvement"
            vetoed = len(p.get("vetoed") or [])
            tail = f", {vetoed} mutant(s) vetoed" if vetoed else ""
            return f"evolved {p.get('tool', '?')}: {verdict}{tail}"
        if kind == "spawn":
            name = p.get("name") or p.get("child") or "child"
            if p.get("error"):
                return f"spawn {name} failed: {str(p['error'])[:60]}"
            return f"spawned {name} ({p.get('mode', 'child')})"
        if kind == "design_team":
            n, e = p.get("agents"), p.get("edges")
            note = " (degraded to solo)" if p.get("degraded") else ""
            return f"designed a team: {n} agent(s), {e} edge(s){note}"
        if kind == "retire":
            return f"retired {p.get('tool', '?')}: {str(p.get('rationale', ''))[:50]}"
        if kind == "promote_withheld":
            return f"promoted {p.get('name', p.get('tool', '?'))} out of quarantine"
        if kind in ("gpu_compile", "gpu_bench"):
            what = "compiled" if kind == "gpu_compile" else "benchmarked"
            ok = "ok" if p.get("ok") else "failed"
            return f"{what} {p.get('name', '?')} on GPU: {ok}"
        if kind == "forge_error":
            return f"forge error: {str(p.get('error', ''))[:60]}"
        if kind == "evaluate":
            return f"evaluated {p.get('tool', p.get('name', '?'))}"
        return None

    # Kinds `__call__` already narrates live. `_show_trace` skips them, so the
    # end-of-task summary never repeats what the reader just watched scroll by.
    STREAMED = ("request", "turn", "call", "result", "finish",
                "forge_start", "forge_attempt", "forge_done", "forge_error",
                "forge_aborted",
                "auto_quarantine", "amendment", "evolve", "spawn",
                "design_team", "retire", "promote_withheld",
                "gpu_compile", "gpu_bench", "evaluate")

    # -- the operator's channel -----------------------------------------
    def say(self, text: str) -> None:
        """Print one line of the *operator's* conversation with the run.

        A steering reply shares the progress lock, so it can never land in the
        middle of a heartbeat tick. It clears the tick first: the status line is
        being rewritten every second, and a reply that the next tick overwrote
        would be worse than no reply.
        """
        self._clear()
        self._write(f"  {text}\n")

    def snapshot(self) -> str:
        """Where the run is right now, in one line, for `/status`."""
        bits = [f"{self._elapsed()} elapsed", f"turn {self._turn or '-'}"]
        if self._waiting_since is not None:
            bits.append(f"waiting on the model {int(time.time() - self._waiting_since)}s")
        if self._forging:
            bits.append(f"forging {self._forging}")
        if self._last_tool:
            bits.append(f"last tool: {self._last_tool}")
        return "  ·  ".join(bits)

    def done(self, result) -> None:
        self._running = False
        self._clear()
        n_calls = len(result.tool_calls) if isinstance(result.tool_calls, list) else result.tool_calls
        self._write(f"  [{self._stamp()}] +{self._elapsed()}  done — "
                    f"{result.turns} turn(s), {n_calls} tool call(s)\n")


# ----------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------
HELP_BODY = """commands:
  /help      this list            /tools   the tool library + health
  /report    policy and amendments /trace   the agent's decision log
  /reset     forget the conversation (keeps forged tools)
  /quit      exit

a picture on the clipboard: copy it (Win+Shift+S, PrtScr) and press
  Ctrl+V or Shift+Insert at the prompt — it is pasted as a file and goes
  with the line you send.

while it is working: type a sentence to add it to the task mid-run,
  /status to ask where it is, /stop to end the run at the next step."""

BANNER = (f"{_c(_C, 'autoforge')} — an agent that writes, verifies and keeps its own tools.\n"
          f"Type a need in plain language. {_c(_D, '/help for commands, /quit to leave.')}\n"
          f"{_c(_D, 'Paste a screenshot with Ctrl+V (or Shift+Insert) and it goes with the line.')}")
LIVE_HINT = (f"{_c(_D, 'it does not lock the keyboard: while it runs, type to add to the task, ')}"
             f"{_c(_D, '/status to ask where it is, /stop to end the turn.')}")


def cmd_chat(args: argparse.Namespace) -> int:
    cfg = _config(args)
    # `standard`, not a bare `_build`: a chat session is the surface a person
    # actually lives in, so it is the last place that should quietly lose the
    # tool ledger. Built without a store the agent answers "No store attached
    # this session" to `recall` and `my_history` — which reads from the inside
    # as a broken agent rather than as a missing mount, and is how a one-line
    # wiring gap grew a workaround skill. `run` and the web harness already
    # come through here.
    agent = _build_mode(cfg, "standard")
    _describe(cfg, agent)
    print(BANNER)
    print(LIVE_HINT)
    # Register with the bus and report who else is live, before the first run.
    # Doing it here rather than on request is the whole point: a session that
    # reads the board only when it remembers to coordinates exactly as often as
    # it remembers, and the failure that costs is two sessions editing one file.
    try:
        from autoforge.bus import Bus, own_session_id, startup_check
        _bus = Bus()
        _session = own_session_id()
        print(_c(_D, "  bus: " + startup_check(_bus, _session)))
    except Exception as _exc:                                   # noqa: BLE001
        _bus, _session = None, ""
        print(_c(_D, f"  bus: unavailable ({type(_exc).__name__}) — continuing alone"))

    # One reader owns stdin for the whole session. During a run its lines are
    # steering; between runs they are the next prompt. That is what makes
    # mid-run typing possible at all — the loop cannot block on a keyboard.
    #
    # `start()` is where the terminal changes hands: from here on the line
    # editor draws the input line, and every line this function prints has to
    # go through `emit` (i.e. above that line) instead of `print` (on top of
    # it). Everything before this point is still an ordinary print.
    # The editor is built here, not inside Steering, because it is also what
    # knows a picture was pasted: Ctrl+V on an image leaves no text on the
    # clipboard, so the line editor is the only object in the process that can
    # turn that gesture into something the model can be given.
    editor = LineEditor(stream=sys.stdin)
    steering = Steering(editor=editor).with_editor(editor).start()
    emit = steering.emit
    agent.steer = steering
    history: list = []

    try:
        while True:
            try:
                line = steering.take_line(f"\n{_c(_C, 'you>')} ")
            except KeyboardInterrupt:
                emit("")
                break
            if line == "":                 # end of input, not a blank line
                emit("")
                break
            line = line.strip()
            # A pasted picture lives in a file and the line holds only its name.
            # Putting that name at the front of the message is what attaches it:
            # the text is still the text the person typed, and the picture rides
            # along as a part of the same message.
            refs = steering.take_images()
            if refs:
                line = "\n".join(refs) + (("\n" + line) if line else "")
            notice = steering.take_notice()
            if notice:
                emit(notice)
            if not line:
                continue

            cmd = line.split()[0].lower()
            if cmd in ("/quit", "/exit", "/q"):
                break
            if cmd == "/help":
                emit(HELP_BODY)
                continue
            if cmd == "/tools":
                rep = agent.registry.report()
                if not rep["tools"]:
                    emit(_c(_D, "(no tools yet — ask for something you need)"))
                for t in rep["tools"]:
                    emit(f"  {t.get('name'):<24} {_c(_D, str(t.get('state')))}")
                continue
            if cmd == "/report":
                emit(json.dumps(agent.report(), indent=2, default=str))
                continue
            if cmd == "/trace":
                for ev in agent.trace:
                    emit(f"  {str(ev.get('kind')):<14} {str(ev)[:110]}")
                continue
            if cmd == "/reset":
                history = []
                emit(_c(_D, "conversation cleared; forged tools kept"))
                continue

            mark = len(agent.trace)
            live = _LiveRun(editor=steering.editor).start()
            steering.watch(live)          # replies and /status point at this run
            try:
                result = agent.run(line, history=history, progress=live)
            except KeyboardInterrupt:
                live.stop()
                emit(f"\n{_c(_D, 'interrupted')}")
                continue
            except LLMAborted:
                # Not a failure: the run gave its turn back because the
                # operator spoke mid-answer. Printing it as a red `error:` was
                # the whole "it crashed when I typed" complaint. Their line is
                # still in the steering queue and `take_line` opens with a
                # `get_nowait()`, so the very next turn picks it up -- nothing
                # to drain, nothing to re-run by hand.
                live.stop()
                emit(_c(_D, "(heard you — picking up what you just said)"))
                continue
            except Exception as exc:                                   # noqa: BLE001
                live.stop()
                emit(f"{_c(_Y, 'error:')} {type(exc).__name__}: {exc}")
                continue
            live.stop()
            live.done(result)

            emit("")
            _show_trace(agent, mark, skip_streamed=True, emit=emit)
            if result.content:
                emit(f"\n{_c(_C, 'agent>')} {result.content}")
            if result.self_terminated:
                emit(_c(_D, "(the agent decided the task was done)"))
            if getattr(result, "stopped_by_operator", False):
                emit(_c(_Y, "(you stopped this run — the work above stands)"))
            history = result.messages
    finally:
        steering.close()

    if _bus is not None:
        try:
            _bus.depart(_session, name="autoforge")
        except Exception:                                       # noqa: BLE001
            pass

    print(_c(_D, f"bye — {len(agent.registry.names())} tool(s) this session"))
    return 0


def cmd_forge(args: argparse.Namespace) -> int:
    cfg = _config(args)
    agent = _build(cfg, meta_cognition=False)
    _describe(cfg, agent)
    need = " ".join(args.need)
    print(f"\n{_c(_D, 'need:')} {need}\n")

    mark = len(agent.trace)
    live = _LiveRun().start()
    agent._progress = live          # the pipeline records through the agent
    try:
        result = agent.pipeline.forge(need)
    finally:
        agent._progress = None
        live.stop()
    _show_trace(agent, mark, skip_streamed=True)
    _print_checks(result)

    if not result.ok:
        print(f"\n{_c(_Y, 'FORGE FAILED')} after {result.rounds} round(s)")
        return 2

    spec = result.spec
    print(f"\n{_c(_G, 'FORGED')} {spec.name}  [{spec.state.value}]  "
          f"hash={spec.hash[:16]}  effect={spec.effect_signature}")
    print(_c(_D, "code:"))
    for ln in spec.code.splitlines():
        print(f"  {ln}")

    if args.out:
        out = Path(args.out)
        out.write_text(json.dumps({
            "name": spec.name, "code": spec.code, "parameters": spec.parameters,
            "effect_signature": spec.effect_signature, "hash": spec.hash,
            "invariances": list(spec.invariances),
            "verification": spec.verification,
        }, indent=2, default=str), encoding="utf-8")
        print(f"\n{_c(_D, f'written to {out}')}")

    if args.call:
        payload = {}
        for pair in args.call:
            if "=" not in pair:
                raise SystemExit(f"--call expects key=value, got {pair!r}")
            k, v = pair.split("=", 1)
            payload[k] = v
        r = agent.registry.call(spec.name, payload)
        print(f"\ncall {payload} -> ok={r.ok}  {r.output if r.ok else r.error}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    """Inspect JSON artifacts written by `forge --out`."""
    path = Path(args.path)

    def _enumerate(directory: Path) -> int:
        found = sorted(directory.glob("*.json"))
        if not found:
            print(_c(_D, "no artifacts — forge one with "
                         "`autoforge forge \"<need>\" --out tool.json`"))
            return 0
        for f in found:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                print(f"  {_c(_Y, '(unreadable)'):<24} {_c(_D, str(f))}")
                continue
            print(f"  {str(data.get('name', '?')):<24} {_c(_D, str(f))}")
        return 0

    if path.is_dir():
        return _enumerate(path)
    if path.exists():
        print(json.dumps(json.loads(path.read_text(encoding="utf-8")),
                         indent=2, default=str))
        return 0
    return _enumerate(path)


def cmd_setup(args: argparse.Namespace) -> int:
    """One-time wizard. Everything it writes is picked up by later runs."""
    return setup_wizard.run(args)


def cmd_config(args: argparse.Namespace) -> int:
    """Print the effective settings and, for each, which layer supplied it."""
    cfg, src = _resolve(args, strict=False)
    path = configfile.config_path()
    print(f"\n  {_c(_D, 'config file')}  {path}"
          f"{'' if path.exists() else _c(_D, '  (not created yet)')}\n")
    rows = [("base_url", cfg["base"], src.get("base_url", "")),
            ("model", cfg["model"], src.get("model", "")),
            ("api_key", configfile.mask(cfg["key"]), src.get("api_key", "")),
            ("max_tokens", cfg["max_tokens"], src.get("max_tokens", "")),
            ("proxy", cfg["proxy"], src.get("proxy", "")),
            ("fast", cfg["fast"], src.get("fast", "")),
            ("policy", cfg["policy"], src.get("policy", ""))]
    width = max(len(str(v)) for _n, v, _o in rows) + 2
    for name, value, origin in rows:
        print(f"  {name:<11}{str(value):<{width}}{_c(_D, origin)}")

    # Mirrors the agent's own my_capabilities: a policy that reads like a cage
    # while some of its fields are never consulted is worse than no policy.
    # Three answers, not two — a denial can close a door, only narrow it, or
    # turn it into a question, and printing the wrong one is its own small lie.
    preset = _policy_for(cfg["policy"])
    print(f"\n  {_c(_D, 'policy')}  {preset.describe()}")
    asked = [f for f in preset.denied if f in CONFIRM_REQUIRED]
    inert = preset.unenforced
    if not preset.denied:
        print(_c(_D, "  nothing is denied in this preset"))
    else:
        if asked:
            print(_c(_D, f"  runs only after asking you: {', '.join(asked)}"))
        if inert:
            print(_c(_Y, f"  not enforced by any code path: {', '.join(inert)}"))
            print(_c(_D, "  (partly enforced at best — DESIGN.md §8)"))
        if not asked and not inert:
            print(_c(_D, "  every denial in this preset is enforced"))

    origin = src.get("api_key", "")
    if not cfg["key"]:
        print(_c(_Y, "\n  no key configured — run `auto setup` to store one\n"))
    elif origin.startswith("env"):
        stored = configfile.load().get("api_key")
        note = ("shadows the stored key for this shell only"
                if stored else "nothing is stored in the file yet")
        print(_c(_D, f"\n  {origin} {note}\n"))
    else:
        print()
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    cfg = _config(args)
    from .web import serve

    token = args.token or os.environ.get("AUTOFORGE_WEB_TOKEN") or None
    try:
        serve(
            cfg,
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
            mode=args.mode,
            token=token,
        )
    except OSError as exc:
        print(f"{_c(_Y, 'error:')} cannot bind {args.host}:{args.port} — {exc}")
        print(f"{_c(_D, 'try:')} auto web --port {args.port + 1}")
        return 1
    return 0


def cmd_market(args: argparse.Namespace) -> int:
    """`auto market` -- the shared shelf, with nothing to install and no path to set.

    It shipped as a separate repo with its own autostart script that hard coded
    two absolute directories. Both of those are now facts about this package: the
    source is `toolmarket/` at the repo root, and the launcher is this command.
    That matters most in the failure case -- `market_sync: ok=false` on the
    ledger used to name a problem a reader could not act on.

    `status` has to work on a machine where the shelf is down, so it imports no
    web framework and it starts nothing.
    """
    import json as _json

    from . import embedded
    from . import market as market_mod

    action = getattr(args, "market_action", "up") or "up"

    if action == "status":
        url = f"http://{args.host}:{args.port}"
        report = {
            "source": str(embedded.source_root()),
            "embedded": embedded.available(),
            "store": embedded.store_url(args.store),
            "url": url,
            "listening": market_mod.is_listening(url),
        }
        if not report["embedded"]:
            report["missing"] = embedded.missing_reason()
        if report["listening"]:
            report["health"] = market_mod.health(url)
        print(_json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["listening"] else 1

    if action in ("up", "serve"):
        url = f"http://{args.host}:{args.port}"
        if market_mod.is_listening(url):
            print(_c(_D, f"already listening on {url}"))
            return 0
        if not embedded.available():
            print(_c(_Y, "error:"), embedded.missing_reason())
            return 2
        try:
            embedded.serve(host=args.host, port=args.port, store=args.store,
                           open_browser=getattr(args, "open_browser", False),
                           seed_demo=getattr(args, "seed", False))
        except OSError as exc:
            print(_c(_Y, "error:"), f"cannot bind {args.host}:{args.port} -- {exc}")
            return 1
        return 0

    if action == "push":
        # Re-sync every live tool on the ledger. The repair for a ledger full of
        # `market_sync: ok=false` written while the shelf was down.
        from .store import ToolStore

        url = f"http://{args.host}:{args.port}"
        up = market_mod.ensure_running(url)
        if not up.get("ok"):
            print(_c(_Y, "error:"), "market is not up:",
                  up.get("error") or up.get("action"))
            return 1
        store = ToolStore()
        records = list(store.load_all_tools().values())
        pushed = failed = 0
        for record in records:
            spec = record.to_spec()
            res = embedded.publish(spec, url=url)
            if res.get("ok"):
                pushed += 1
            else:
                failed += 1
                print(_c(_D, f"  {record.name}: {res.get('error', 'failed')}"))
        print(f"  ok {pushed}, failed {failed}, total {len(records)}")
        return 0 if failed == 0 else 1

    if action == "reset-db":
        # The one destructive verb, said out loud rather than hidden: the sqlite
        # default is new, and a way back to an empty shelf has to be a command
        # instead of a file deletion someone has to guess at.
        target = embedded.store_url(args.store)
        prefix = "sqlite:///"
        path = target[len(prefix):] if target.startswith(prefix) else ""
        if not path or path == ":memory:":
            print(_c(_Y, "refusing:"), f"store {target!r} is not a sqlite file")
            return 2
        if os.path.exists(path):
            os.remove(path)
            print(f"  removed {path}")
        else:
            print(f"  nothing at {path}")
        return 0

    print(_c(_Y, "error:"), f"unknown action {action!r}: up | status | push | reset-db")
    return 2


def cmd_run(args: argparse.Namespace) -> int:
    """One-shot task through a chosen mode — the headless twin of the UI."""
    cfg = _config(args)
    agent = _build_mode(cfg, args.mode)
    print(_c(_D, f"mode {args.mode}  |  model {cfg['model']}  |  {cfg['base']}  |  "
                 f"policy={cfg.get('policy', 'full')}"))
    task = " ".join(args.task)
    live = _LiveRun().start()
    try:
        result = agent.run(task, progress=live)
    finally:
        live.stop()
    live.done(result)
    if result.content:
        print(f"\n{result.content}")
    if result.self_terminated:
        print(_c(_D, f"(self-terminated: {result.termination_reason})"))
    return 0


def cmd_bus(args: argparse.Namespace) -> int:
    """`auto bus ...` -- a mail channel to another session in this repo.

    Two `auto` processes cannot see each other, and the expensive failure is
    not that they disagree but that they never notice: both edit the same file
    and the second write wins. The bus is the notice.

    The bus declares its own subcommands (register/send/read/tail/boards/who)
    and its own directory flag. Re-declaring them here would be a second copy
    of that grammar to keep in step with the first, and the copy that drifts is
    always the one a person is reading -- so the rest of the line is handed
    over verbatim. The import lives inside the function so the dependency stays
    one-way: the bus imports nothing from this module, and should stay free to.
    """
    from autoforge.bus import build_parser, cmd_bus as run_bus

    rest = list(getattr(args, "rest", None) or [])
    if not rest:
        # Bare `auto bus` explains itself, the way bare `auto` does.
        build_parser().print_help()
        return 0
    return run_bus(rest)


def cmd_tick(args: argparse.Namespace) -> int:
    """Attend to whatever the schedule says is due, then exit.

    This is the command the operating system is given (`install_system_task`
    registers exactly it). Every other entry point needs a person to start it;
    this is the one that makes "runs unattended" a fact about the machine
    rather than a description of the agent's intentions.

    Nothing due means no model call and no output: a scheduler that reports
    "nothing happened" every thirty minutes trains whoever reads it to stop
    reading. `--quiet` is what the OS task uses, and it is also the default
    posture of a tick, because the only thing worth waking a human for is a
    task that actually ran.

    A task that raises is recorded as a failure and does not stop the ones
    behind it -- one broken task must not cost every later task its turn.
    """
    table = Schedule(getattr(args, "file", None))
    now = time.time()
    due = table.due(now)

    # Stranded runs are attended to *before* the schedule and even when nothing
    # is due. A tick is the only moment this program runs with no person
    # watching, so a task interrupted by a dropped connection has exactly one
    # chance to be picked up again, and it is here. Leaving it to a human who
    # notices is how a resume becomes a thing that never happens.
    #
    # Deliberately before the `not due` return, and that order is the whole
    # change: a schedule with nothing on it and one stranded run is the normal
    # case, not the edge case.
    rescued = _resume_stranded(getattr(args, "file", None), args,
                              budget=getattr(args, "resume_budget", 2))

    if not due:
        if not args.quiet:
            upcoming = table.next_due(now)
            print("Nothing is due." if upcoming is None
                  else f"Nothing is due. Next: {upcoming.line(now)}")
        return 1 if rescued < 0 else 0

    if not args.quiet:
        print(f"{len(due)} task(s) due:")
        for task in due:
            print(f"  {task.line(now)}")

    # Config and the model are built only once there is work to do. A tick that
    # finds nothing due must have no failure modes at all: an unconfigured
    # installation with an empty schedule should be silent and successful, not
    # an error every thirty minutes that the operator learns to ignore.
    cfg = _config(args)
    agent = _build_mode(cfg, args.mode)
    failures = 0
    for task in due:
        if not args.quiet:
            print(f"\n=== {task.id} ({task.created_by}): {task.text} ===")
        live = _LiveRun().start()
        try:
            result = agent.run(task.text, progress=live)
        except Exception as exc:                      # noqa: BLE001 - recorded, not swallowed
            ok, note = False, f"{type(exc).__name__}: {exc}"
        else:
            ok, note = True, (result.content or "").strip()[:500]
        finally:
            live.stop()
        # The note is the point of `complete`: the next run is the only reader
        # that can tell a repeated failure from a long silence.
        table.complete(task.id, ok=ok, note=note)
        if not ok:
            failures += 1
        if not args.quiet:
            print(f"  {'done' if ok else 'FAILED'}: {note[:200]}")

    if failures and not args.quiet:
        print(_c(_D, f"{failures} of {len(due)} task(s) failed."))
    return 1 if failures else 0


def cmd_runs(args: argparse.Namespace) -> int:
    """`auto runs ...` -- what was interrupted, read from a terminal.

    The third reader of the same records, beside the prompt and the tick. The
    prompt is how the agent remembers, the tick is how the machine remembers,
    and this is how the *person* remembers -- which matters because the other
    two only work if the program starts, and a task interrupted on a machine
    that is then shut down is only ever picked up by somebody deciding to.
    """
    from . import runs as runs_mod

    action = getattr(args, "runs_action", "list")

    if action == "list":
        print(runs_mod.report())
        return 0

    if action == "fork":
        if not args.run_id:
            print("which run? `auto runs list` shows the ids.")
            return 2
        hit = [m for m in runs_mod.unfinished()
               if m.run_id == args.run_id or m.run_id.startswith(args.run_id)]
        if not hit:
            print(f"no unfinished run {args.run_id!r}.")
            return 2
        mark = hit[0]
        journal = runs_mod.fork(mark, title=getattr(args, "title", "") or "",
                                to=getattr(args, "at_turn", 0) or None)
        print(f"forked {mark.run_id} -> {journal.mark.run_id} "
              f"({len(journal.mark.messages)} message(s)); the original is "
              f"untouched. Continue it with: auto runs resume --id "
              f"{journal.mark.run_id}")
        return 0

    if action == "prune":
        gone = runs_mod.prune()
        print(f"removed {len(gone)} record(s) past their TTL."
              if gone else "nothing past its TTL.")
        return 0

    if action == "drop":
        if not args.run_id:
            print("which run? `auto runs list` shows the ids.")
            return 2
        hit = [m for m in runs_mod.unfinished()
               if m.run_id == args.run_id or m.run_id.startswith(args.run_id)]
        if not hit:
            print(f"no unfinished run {args.run_id!r}.")
            return 2
        for mark in hit:
            try:
                runs_mod._path(mark.run_id).unlink()
            except OSError as exc:
                print(f"could not drop {mark.run_id}: {exc}")
                return 1
            print(f"dropped {mark.run_id} ({mark.task[:80]})"
                  + (f" -- {args.why}" if args.why else ""))
        return 0

    # resume
    pick = []
    if args.run_id:
        hit = [m for m in runs_mod.unfinished()
               if m.run_id == args.run_id or m.run_id.startswith(args.run_id)]
        if not hit:
            print(f"no unfinished run {args.run_id!r}.")
            return 2
        mark = hit[0]
        status, reason = mark.claim()
        if status != "resumable":
            print(f"{mark.run_id} is {status}: {reason}")
            return 2
        pick = [mark]
    else:
        pick = runs_mod.resumable()
    if not pick:
        print("nothing to resume. " + (runs_mod.report() or ""))
        return 0
    if not args.do_all:
        pick = pick[:1]
    pick = pick[:max(1, args.budget)]

    cfg = _config(args)
    agent = _build_mode(cfg, args.mode)
    failed = 0
    for mark in pick:
        print(f"=== resuming {mark.run_id}: {mark.task[:100]} ===")
        print(f"    {mark.claim()[1]}")
        live = _LiveRun().start()
        try:
            # Through the same `run` entry point the tools use, so a resumed run
            # is an ordinary run: it beats, it can be interrupted again, and it
            # closes its own record only if it reaches a result.
            result = agent.run(args.task or mark.task, progress=live,
                               resumed=mark)
        except Exception as exc:                      # noqa: BLE001 - reported
            failed += 1
            print(f"    still interrupted: {type(exc).__name__}: {exc}")
        else:
            print((result.content or "").strip()[:1500])
        finally:
            live.stop()
    return 1 if failed else 0


def _resume_stranded(store: str | None, args: argparse.Namespace, *,
                     budget: int = 2) -> int:
    """Pick up interrupted runs, newest trouble first. Returns how many resumed.

    Bounded by `budget` per tick, and that bound is a cost decision rather than
    caution. A tick that finds six stranded records and resumes all six spends
    six full model conversations in one unattended wake-up; a tick that resumes
    two works through a backlog over the following wakes, which is what a
    scheduler is for. The records are not lost by being left -- each carries the
    attempt count that eventually marks it stale.

    Never raises. This runs inside the OS wake-up, where an exception means the
    machine's one unattended moment is spent on a traceback -- and the report is
    worth more here than in a log nobody reads, which is why a resume that fails
    is printed with the reason instead.
    """
    from . import runs as runs_mod

    try:
        pick = runs_mod.resumable()[:max(0, budget)]
    except Exception as exc:                          # noqa: BLE001
        if not getattr(args, "quiet", False):
            print(f"unfinished runs: unreadable ({type(exc).__name__}: {exc})")
        return 0
    if not pick:
        return 0

    if not getattr(args, "quiet", False):
        print(f"{len(pick)} interrupted run(s) to pick up:")
        for mark in pick:
            print(f"  {mark.run_id} {mark.turns} turn(s) in: {mark.task[:90]}")

    # The model is built here and not before, for the same reason the schedule
    # builds it only when something is due: a machine with no network must be
    # able to tick without a failure.
    cfg = _config(args)
    agent = _build_mode(cfg, args.mode)
    resumed = 0
    for mark in pick:
        live = _LiveRun().start()
        try:
            result = agent.run(mark.task, progress=live, resumed=mark)
        except Exception as exc:                      # noqa: BLE001 - recorded below
            note = f"{type(exc).__name__}: {exc}"
            if not getattr(args, "quiet", False):
                print(f"  {mark.run_id}: still interrupted -- {note[:200]}")
            # The record is left standing on purpose: another attempt is what
            # the attempt counter is for, and after MAX_RESUMES it reports
            # itself stale rather than looping.
            continue
        finally:
            live.stop()
        resumed += 1
        if not getattr(args, "quiet", False):
            head = (result.content or "").strip().splitlines()
            print(f"  {mark.run_id}: done -- {head[0][:160] if head else '(no output)'}")
    return resumed


def cmd_mission(args: argparse.Namespace) -> int:
    """`auto mission ...` -- what is owed, read from a terminal.

    The mission list also rides in the agent's own prompt, and that is the copy
    that matters for not losing it mid-session. This command exists for the two
    other readers: the person at the keyboard deciding what to start, and the
    next process, which needs the list before any model is built. It therefore
    never constructs an agent -- a mission report that required a working model
    and a valid API key would be unreadable exactly when the work is stuck,
    which is when someone would go looking for it.
    """
    from autoforge.mission import MissionError, MissionStore

    store = MissionStore(getattr(args, "file", None))
    action = (getattr(args, "mission_action", None) or "list").lower()
    rest = list(getattr(args, "rest", None) or [])
    # `rest` is REMAINDER, so a flag written after the first positional lands
    # inside it -- and a note of "done --file C:\...\autoforge.db" is a trap
    # that reads as data corruption later. Pull the known flags back out
    # instead of documenting an argument order nobody will remember.
    for flag in ("--file", "--parent", "-p", "--next-step", "--waiting-on"):
        while flag in rest:
            i = rest.index(flag)
            value = rest[i + 1] if i + 1 < len(rest) else ""
            rest = rest[:i] + rest[i + 2:]
            if flag in ("--parent", "-p"):
                try:
                    args.parent = int(value)
                except ValueError:
                    pass
            elif flag == "--next-step":
                args.next_step = value
            elif flag == "--waiting-on":
                args.waiting_on = value
            else:
                store = MissionStore(value)

    def _id_or_none(text: str | None):
        if text is None:
            return None
        t = text.strip().lstrip("Mm")
        return int(t) if t.isdigit() else None

    if action == "sweep":
        # The rule, applied on demand from a shell with no model in it. This is
        # the path someone uses while deciding what to work on, so it must not
        # need an API key to answer.
        idle_hours = float(getattr(args, "idle_hours", 0) or 0)
        out = store.sweep(idle_s=idle_hours * 3600.0 if idle_hours else 0.0)
        if out.get("assumed"):
            print("presumed complete: " + ", ".join(f"M{i}" for i in out["assumed"]))
        if out.get("hardened"):
            print("closed after a week of silence: "
                  + ", ".join(f"M{i}" for i in out["hardened"]))
        if out.get("waiting"):
            print("left alone, waiting on something: "
                  + ", ".join(f"M{i}" for i in out["waiting"]))
        if out.get("skipped_parents"):
            print("left alone, sub-missions still owed: "
                  + ", ".join(f"M{i}" for i in out["skipped_parents"]))
        if not (out.get("assumed") or out.get("hardened")):
            print("nothing moved.")
        return 0

    if action == "wake":
        mid = _id_or_none(rest[0]) if rest else None
        if mid is None:
            print("usage: auto mission wake <id> <why it is owed again>")
            return 2
        try:
            m = store.wake(mid, note=" ".join(rest[1:]))
        except MissionError as exc:
            print(f"not woken: {exc}")
            return 1
        print(f"M{m.id} is owed again ({m.status}).")
        return 0

    if action == "assumed":
        rows = store.assumption_report()
        if not rows:
            print("nothing is being presumed complete.")
            return 0
        for r in rows:
            print(f"M{r['id']} silent {r['idle_hours']}h, assumed "
                  f"{r['assumed_hours_ago']}h ago, closes in "
                  f"{r['days_until_closed']}d: {r['text'][:70]}")
            if r["next_step"]:
                print(f"     next: {r['next_step'][:90]}")
        print("mission_note M<id> or mission wake M<id> takes any of them back.")
        return 0

    if action == "add":
        if not rest:
            print("usage: auto mission add <what is owed> [-p <parent>] [--next-step S]")
            return 2
        parent = int(getattr(args, "parent", 0) or 0)
        text, tail = rest[0], rest[1:]
        if tail and tail[0] in ("-p", "--parent"):
            parent = int(tail[1])
        next_step = getattr(args, "next_step", "") or ""
        if "--next-step" in rest:
            next_step = rest[rest.index("--next-step") + 1]
        try:
            m = store.open(text, parent=parent, next_step=next_step,
                           blocked_on=(getattr(args, "waiting_on", "") or ""))
        except MissionError as exc:
            print(f"not recorded: {exc}")
            return 1
        if not store.focused():
            store.set_focus(m.id)
        print(f"M{m.id} open: {m.text}")
        return 0

    if action == "note":
        mid = _id_or_none(rest[0]) if rest else None
        if mid is None:
            print("usage: auto mission note <id> <note>")
            return 2
        waiting = getattr(args, "waiting_on", None)
        try:
            m = store.note(mid, note=" ".join(rest[1:]),
                           next_step=(getattr(args, "next_step", "") or None),
                           blocked_on=waiting)
        except MissionError as exc:
            print(exc)
            return 1
        print(m.line(0))
        return 0

    if action in ("close", "done"):
        mid = _id_or_none(rest[0]) if rest else None
        if mid is None:
            print("usage: auto mission close <id> <note>")
            return 2
        try:
            m = store.finish(mid, note=" ".join(rest[1:]),
                             ok=action != "drop")
        except MissionError as exc:
            print(f"not closed: {exc}")
            return 1
        print(f"M{m.id} {m.status}: {m.close_note}")
        return 0

    if action == "show":
        mid = _id_or_none(rest[0]) if rest else None
        if mid is None:
            print("usage: auto mission show <id>")
            return 2
        try:
            m = store.get(mid)
        except MissionError as exc:
            print(exc)
            return 1
        print(m.line(0))
        for c in store.all(None):
            if c.parent == m.id and c.status == "open":
                print(c.line(1))
        print("  history (newest first):")
        for h in store.history(mid):
            when = time.strftime("%m-%d %H:%M", time.localtime(h["at"]))
            print(f"    {when} {h['kind']}: {h['note'][:100]}")
        return 0

    if action == "focus":
        mid = _id_or_none(rest[0]) if rest else 0
        print(store.set_focus(mid or 0))
        return 0

    # default: the report, exactly as the prompt sees it
    print(store.report(budget=10 ** 6) if action in ("all", "verbose")
          else store.report())
    return 0


def cmd_modes(args: argparse.Namespace) -> int:
    print("standard  — full forging agent: meta-tools, 5-check verification, "
          "evolution, spawning, persistence")
    print("minimal   — two tools (bash + str_replace_editor), no forging; "
          "the control group")
    return 0


# ----------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="autoforge",
        description="An agent that writes, verifies and keeps its own tools.",
    )
    p.add_argument("--model", help="model name (AUTOFORGE_MODEL)")
    p.add_argument("--base-url", help="OpenAI-compatible base URL (AUTOFORGE_BASE_URL)")
    p.add_argument("--api-key", help="API key (AUTOFORGE_API_KEY / AIPING_API_KEY)")
    p.add_argument("--fast", action="store_true", help="drop the LLM-driven checks")
    p.add_argument("--max-tokens", type=int, help="generator output cap (AUTOFORGE_MAX_TOKENS)")
    p.add_argument("--no-proxy", action="store_true", help="do not use the socks proxy")
    p.add_argument("--proxy", choices=["0", "1"], help="force proxy on/off")
    p.add_argument("--policy", choices=list(POLICIES),
                   help="autonomy preset: full (default) or supervised "
                        "(AUTOFORGE_POLICY)")
    # Read, not written down. This said "autoforge 0.4.0" as a literal, which is
    # the one place a user actually reads the number -- so it was the one place
    # that would go on reporting the old release after a bump, printing a
    # version the installed package did not have.
    p.add_argument("--version", action="version", version=f"autoforge {__version__}")

    sub = p.add_subparsers(dest="command")
    mi = sub.add_parser("mission", help="what is owed: open, note, close, list")
    mi.add_argument("mission_action", nargs="?", default="list",
                    help="list (default) | all | add | note | close | drop | show | "
                         "focus | sweep | wake | assumed")
    mi.add_argument("--file", help="mission store (default: the same db as the tool store)")
    mi.add_argument("--parent", type=int, default=0, help="open a sub-mission under this id")
    mi.add_argument("--next-step", dest="next_step", default="", help="the next action")
    mi.add_argument("--waiting-on", dest="waiting_on", default="",
                    help="what this mission is waiting for; exempts it from the "
                         "24h presumption of completion")
    mi.add_argument("--idle-hours", dest="idle_hours", type=float, default=0.0,
                    help="for sweep: override the 24h threshold")
    mi.add_argument("rest", nargs=argparse.REMAINDER,
                    help="free text for the action (id, note, mission sentence)")

    sub.add_parser("chat", help="talk to the agent in a REPL")

    f = sub.add_parser("forge", help="forge one tool from a need, then stop")
    f.add_argument("need", nargs="+", help="the recurring need, in plain language")
    f.add_argument("--out", help="write the sealed tool as JSON to this path")
    f.add_argument("--call", action="append", metavar="K=V",
                   help="call the forged tool with these args (repeatable)")

    li = sub.add_parser("list", help="inspect artifacts written by `forge --out`")
    li.add_argument("path", nargs="?", default="autoforge_tools",
                    help="artifact file, or a directory of them")

    su = sub.add_parser("setup", help="one-time wizard: provider, key, model -> config file")
    # Duplicated so `auto setup --api-key K` works as well as
    # `auto --api-key K setup`; both land on the same dest.
    su.add_argument("--base-url", help="OpenAI-compatible base URL")
    su.add_argument("--api-key", help="API key to store")
    su.add_argument("--model", help="model name")
    su.add_argument("--max-tokens", type=int, help="generator output cap")
    su.add_argument("--proxy", choices=["0", "1"], help="force the socks proxy on/off")
    su.add_argument("--no-proxy", action="store_true", help="do not use the socks proxy")

    cf = sub.add_parser("config", help="show effective settings and where each came from")

    w = sub.add_parser("web", help="serve the harness UI (one command, no build step)")
    w.add_argument("--host", default=os.environ.get("AUTOFORGE_WEB_HOST", "127.0.0.1"),
                   help="bind address (default 127.0.0.1; use 0.0.0.0 to share)")
    w.add_argument("--port", type=int,
                   default=int(os.environ.get("AUTOFORGE_WEB_PORT") or "8765"),
                   help="port (default 8765; 0 picks a free one)")
    w.add_argument("--mode", choices=list(MODES),
                   default=os.environ.get("AUTOFORGE_MODE", "standard"),
                   help="runtime mode for new sessions")
    w.add_argument("--token", help="shared token needed to drive the agent "
                                   "(AUTOFORGE_WEB_TOKEN)")
    w.add_argument("--no-browser", action="store_true", help="do not open a browser")

    mk = sub.add_parser(
        "market",
        help="the shared tool shelf, served from inside this package")
    mk.add_argument("market_action", nargs="?", default="up",
                    help="up (default: serve the console) | status | push | reset-db")
    mk.add_argument("--host", default=os.environ.get("TOOLMARKET_HOST", "127.0.0.1"),
                    help="bind address (default 127.0.0.1; 0.0.0.0 to share)")
    mk.add_argument("--port", type=int,
                    default=int(os.environ.get("TOOLMARKET_PORT") or "8000"),
                    help="port (default 8000, the address agents already look for)")
    mk.add_argument("--store", help="store URL, else TOOLMARKET_STORE / DATABASE_URL, "
                                    "else a sqlite file beside the ledger")
    mk.add_argument("--seed", action="store_true",
                    help="seed the demo catalog (off by default: a shelf, not a demo)")
    mk.add_argument("--open", dest="open_browser", action="store_true",
                    help="open a browser once it is up")

    r = sub.add_parser("run", help="run one task through a chosen mode, headless")
    r.add_argument("task", nargs="+", help="the task, in plain language")
    r.add_argument("--mode", choices=list(MODES), default="standard")

    sub.add_parser("modes", help="list the runtime modes")

    tk = sub.add_parser(
        "tick", help="attend to what the schedule says is due, then exit "
                     "(this is what the OS scheduler runs)")
    tk.add_argument("--quiet", action="store_true",
                    help="say nothing unless a task actually ran")
    tk.add_argument("--file", help="schedule file (defaults to "
                                   "$AUTOFORGE_HOME/schedule.jsonl)")
    tk.add_argument("--mode", choices=list(MODES), default="standard",
                    help="which agent runs the due tasks")
    tk.add_argument("--resume-budget", dest="resume_budget", type=int, default=2,
                    help="how many interrupted runs this tick picks up "
                         "(default 2; 0 disables it)")

    rs = sub.add_parser(
        "runs", help="what was interrupted, and pick it up again")
    rs.add_argument("runs_action", nargs="?", default="list",
                    choices=["list", "resume", "drop", "prune", "fork"],
                    help="list (default) | resume | drop | prune | fork")
    rs.add_argument("--id", dest="run_id", default="",
                    help="a run id or its prefix (resume/drop)")
    rs.add_argument("--task", default="",
                    help="pursue this instead of the recorded task")
    rs.add_argument("--why", default="", help="why a run is not wanted (drop)")
    rs.add_argument("--title", default="",
                    help="what the branch is trying (fork)")
    rs.add_argument("--at-turn", dest="at_turn", type=int, default=0,
                    help="keep only the first N messages (fork; default all)")
    rs.add_argument("--mode", choices=list(MODES), default="standard",
                    help="which agent carries the work on")
    rs.add_argument("--all", dest="do_all", action="store_true",
                    help="resume every resumable run, not just one")
    rs.add_argument("--budget", type=int, default=3,
                    help="cap on how many to resume (default 3)")

    b = sub.add_parser(
        "bus", help="talk to another session working in this repo "
                    "(register/send/read/tail/boards/who)")
    # REMAINDER, not a second copy of the bus grammar: the bus owns its own
    # subcommands, and this parser's only job is to get out of their way.
    b.add_argument("rest", nargs=argparse.REMAINDER,
                   help="a bus subcommand and its arguments")
    return p


# A parser that offers a command with no handler is a command that crashes on
# use, and the two lists living apart is how they drift. Kept as one table so
# a test can hold them equal -- this is the seam that `tick` fell through.
#
# Built on each call rather than at import: the lookup must see a handler that
# was replaced after this module loaded, which is how the CLI is tested.
def command_table() -> dict[str, Any]:
    return {
        "chat": cmd_chat,
        "forge": cmd_forge,
        "list": cmd_list,
        "setup": cmd_setup,
        "config": cmd_config,
        "web": cmd_web,
        "market": cmd_market,
        "run": cmd_run,
        "modes": cmd_modes,
        "tick": cmd_tick,
        "runs": cmd_runs,
        "bus": cmd_bus,
        "mission": cmd_mission,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        # `auto` on its own summons the agent. Fall back to help when there is
        # no terminal to talk on (pipes, cron, CI).
        if not sys.stdin.isatty():
            parser.print_help()
            return 0
        args.command = "chat"
        args.need = None
        args.out = None
        args.call = None
        args.path = None
    return command_table()[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
