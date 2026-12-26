"""Preferring one prompt to another, without talking myself into it.

The gap this closes, stated as it happened: `amend_self` changes my own system
prompt, and the rationale for every change so far has been an argument. "This
paragraph was making the loop repeat itself", so it was cut, and the next
session felt better. That is not evidence, and the two upstreams that take this
seriously say so in different words:

* MetaGPT's own research line (AFlow, SPO) treats a prompt as a searchable
  artefact scored against a benchmark, because the interesting moves -- making
  a section shorter, moving a rule before an example -- go *against* intuition
  about as often as with it.
* Claude's SDK splits cache-read from cache-write tokens for the same reason:
  the effect of an edit on cost is measurable, and remembering it is not.

So this module is deliberately the small half of that idea: it does not search.
It makes a comparison *statable* -- two named variants, the scores their runs
produced, and a verdict that refuses when the evidence does not support one.
Searching without this is how a loop optimises the metric it can see, which on
this host would be "fewer tokens" right up to the run that answers nothing.

Four decisions, each of which is the opposite of the convenient thing:

*The variant is stored with its text, not a pointer to it.* A prompt is edited
  in place by `amend_self`; a record that named a file and a line would des-
  cribe a prompt that no longer exists, and the score would silently attach
  itself to somebody else's words. The text is what was measured.

*A score is one number, given by the caller, and the caller is responsible for
  what it means.* Insisting on a rubric here would make the module unusable for
  the honest case (a human glanced at three runs and ranked them) and would not
  make the number any truer.

*Two samples are the floor for a claim, and overlap kills it.* Same rule
  `measure.BenchResult` applies to kernels, for the same reason: a single
  result is not a measurement, and a difference smaller than the spread is a
  story about noise. This is the point where a self-improving loop most often
  lies to itself, so it is the one place the code refuses to be helpful.

*Nothing is ever deleted.* A variant that lost is the record of a direction
  that did not work, which is the only thing that stops the same edit being
  proposed again next month. `report` shows losers too.

What this is not: not a benchmark suite (there is no task set here), not a
grader (the score comes from outside), and not a substitute for a rationale --
`amend_self` still demands one, because a change with no reason cannot be
retried when it turns out to help.
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

#: A variant name has to survive being typed at a shell and used as a filename.
_BAD = '\\/:*?"<>| '

#: Fewer than this many scored runs per side is not a comparison. Two is already
#: generous: it is the smallest n for which "spread" (max-min) means anything.
MIN_N = 2

#: A spread at or above this percentage is treated as noise rather than signal,
#: the same threshold `measure.SPREAD_NOISE_PCT` uses for timings.
NOISE_PCT = 15.0


def _home() -> str | os.PathLike[str]:
    override = os.environ.get("AUTOFORGE_PROMPTLAB")
    if override:
        return override
    try:
        from .store import _default_home

        return Path(_default_home()) / "promptlab"
    except Exception:                                     # noqa: BLE001
        return Path(os.path.expanduser("~")) / ".autoforge" / "promptlab"


def _dir() -> Path:
    d = Path(_home())
    (d / "scores").mkdir(parents=True, exist_ok=True)
    return d


def variant_path(name: str) -> Path:
    if not name or any(c in name for c in _BAD):
        raise ValueError(f"variant name {name!r} is not usable as a filename")
    return _dir() / f"{name}.json"


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
def save(name: str, text: str, *, note: str = "", tags: list[str] | None = None,
         parent: str = "") -> dict[str, Any]:
    """Record a variant. Same name and same text is a no-op, not a duplicate.

    Same name with *different* text is the case worth thinking about, and it is
    refused rather than overwritten: a score list lives next to the name, so
    silently replacing the text under it would attach every past measurement to
    words that were never run -- the exact mis-attribution this module exists to
    prevent. Call the new prompt a new name; `report` will show them side by
    side, which is what you want anyway.
    """
    body = text if isinstance(text, str) else str(text)
    if not body.strip():
        raise ValueError("an empty variant cannot be measured")
    path = variant_path(name)
    digest = _digest(body)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("digest") == digest:
            return existing
        raise ValueError(
            f"variant {name!r} already exists with different text "
            f"({existing.get('digest')} vs {digest}); save this one under a new "
            f"name so the scores already recorded stay attached to the words "
            f"that produced them")
    record = {
        "name": name,
        "digest": digest,
        "created_at": time.time(),
        "note": note,
        "tags": list(tags or []),
        "parent": parent,
        "chars": len(body),
        # The text itself. See the module docstring: a pointer would describe a
        # prompt that amend_self may have replaced since.
        "text": body,
    }
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    return record


def record(name: str, score: float, *, note: str = "", task: str = "",
           ts: float | None = None) -> dict[str, Any]:
    """Attach one measurement to a variant.

    Appended to an ndjson file per variant: one line per scored run, written in
    a single call so a reader never sees half a record. A damaged line costs its
    own score and not the list, the same rule the run journal follows.
    """
    variant_path(name)          # validates the name; raises for unknown files?
    if not variant_path(name).exists():
        raise ValueError(f"no variant named {name!r}; save it before scoring it")
    entry = {"score": float(score), "ts": ts if ts is not None else time.time(),
             "note": note, "task": task[:200]}
    with open(_dir() / "scores" / f"{name}.ndjson", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        fh.flush()
    return entry


def scores(name: str) -> list[dict[str, Any]]:
    path = _dir() / "scores" / f"{name}.ndjson"
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and "score" in row:
            out.append(row)
    return out


class Stats:
    """What the numbers are, and what they are not."""

    def __init__(self, name: str, values: list[float]) -> None:
        self.name = name
        self.values = values

    @property
    def n(self) -> int:
        return len(self.values)

    @property
    def median(self) -> float:
        return statistics.median(self.values) if self.values else float("nan")

    @property
    def spread_pct(self) -> float:
        if self.n < 2:
            return 0.0
        med = statistics.median(self.values)
        if med == 0:
            return 0.0
        return (max(self.values) - min(self.values)) / abs(med) * 100.0

    @property
    def signal(self) -> bool:
        return self.n >= MIN_N and self.spread_pct < NOISE_PCT

    def summary(self) -> str:
        if not self.values:
            return f"{self.name}: never scored"
        return (f"{self.name}: median {self.median:.3f} over n={self.n} "
                f"(min {min(self.values):.3f}, max {max(self.values):.3f}, "
                f"spread {self.spread_pct:.1f}%)")


def stats(name: str) -> Stats:
    return Stats(name, [float(r["score"]) for r in scores(name)])


def compare(a: str, b: str, *, higher_is_better: bool = True) -> dict[str, Any]:
    """Which of two variants is better, or an honest account of why unknown.

    The verdict is one of `better`, `worse`, `cannot tell`, `not measured`, and
    the reason always says which of the two failure modes stopped it: too few
    runs, or a difference smaller than the noise. Those are different problems
    with different fixes -- run more tasks versus make the change bigger -- and
    a bare "inconclusive" hides which one you have.
    """
    sa, sb = stats(a), stats(b)
    out: dict[str, Any] = {"a": sa.summary(), "b": sb.summary(),
                           "higher_is_better": higher_is_better}
    if sa.n == 0 or sb.n == 0:
        out.update(verdict="not measured",
                   reason=f"{a if sa.n == 0 else b} has no scored run")
        return out
    if sa.n < MIN_N or sb.n < MIN_N:
        out.update(verdict="not measured",
                   reason=(f"need {MIN_N} scored runs per side; have {sa.n} and "
                           f"{sb.n}. One result is not a measurement"))
        return out
    if not (sa.signal and sb.signal):
        wide = [s.name for s in (sa, sb) if s.spread_pct >= NOISE_PCT]
        out.update(verdict="cannot tell",
                   reason=(f"spread too wide in {', '.join(wide)} "
                           f"(>= {NOISE_PCT:.0f}% of the median); score more runs "
                           f"or make the change bigger before concluding"))
        return out
    # Non-overlapping ranges is the strongest thing two small samples can say.
    a_hi, a_lo = max(sa.values), min(sa.values)
    b_hi, b_lo = max(sb.values), min(sb.values)
    separated = a_lo > b_hi or b_lo > a_hi
    delta = sa.median - sb.median
    better = (delta > 0) if higher_is_better else (delta < 0)
    pct = (abs(delta) / abs(sb.median) * 100.0) if sb.median else float("nan")
    out.update(delta=delta, delta_pct=pct, separated=separated,
               winner=a if better else b)
    if not separated:
        out.update(verdict="cannot tell",
                   reason=("the two ranges overlap, so the medians differ by "
                           "less than the runs differ from each other"))
        return out
    out.update(verdict="better" if better else "worse",
               reason=(f"{a if better else b} scores {pct:.1f}% "
                       f"{'higher' if better else 'lower'} at the median, and the "
                       f"two ranges do not overlap"))
    return out


def report() -> str:
    """Every variant, its scores, and which comparisons are already decided."""
    d = _dir()
    names = sorted(p.stem for p in d.glob("*.json"))
    if not names:
        return ("no prompt variants recorded yet; save one before measuring a "
                "change to the prompt")
    lines = [f"PROMPT VARIANTS ({d})"]
    for name in names:
        rec = json.loads((d / f"{name}.json").read_text(encoding="utf-8"))
        s = stats(name)
        note = f" -- {rec['note']}" if rec.get("note") else ""
        lines.append(f"- {s.summary()}{note}")
        if rec.get("parent"):
            lines.append(f"    branched from {rec['parent']}")
    return "\n".join(lines)
