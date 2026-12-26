"""A prompt change is a claim, and a claim needs a number.

Every self-amendment on this record so far was argued rather than measured:
`amend_self` demanded a rationale and got a paragraph, and "this reads better"
is a paragraph. These tests pin the four places where the same idea -- a
prompt is an artefact you can score -- turns into something that can refuse:

  * the text is what was measured, not a path to it, because `amend_self`
    replaces the prompt in place;
  * the same name with different text is refused, so a score can never attach
    itself to words that were never run;
  * two samples is the floor, and overlapping ranges kill the claim -- this is
    the exact point where a self-improving loop lies to itself;
  * nothing is deleted, because a losing variant is the record of a direction
    that did not work.
"""
from __future__ import annotations

import pytest

from autoforge import promptlab as P


@pytest.fixture(autouse=True)
def lab(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOFORGE_PROMPTLAB", str(tmp_path))
    return tmp_path


class TestSaving:
    def test_a_variant_keeps_its_own_text_not_a_pointer(self, lab):
        P.save("a", "prompt one")
        rec = P.save("a", "prompt one")
        assert rec["text"] == "prompt one"
        assert rec["digest"] == P._digest("prompt one")

    def test_saving_the_same_text_twice_is_a_no_op(self):
        first = P.save("a", "same text")
        second = P.save("a", "same text")
        assert first == second
        assert len(P.report().splitlines()) == 2   # header + one variant

    def test_the_same_name_with_different_text_is_refused(self):
        P.save("a", "one")
        with pytest.raises(ValueError) as exc:
            P.save("a", "two")
        assert "scores already recorded stay attached" in str(exc.value)

    def test_an_empty_variant_is_refused(self):
        with pytest.raises(ValueError):
            P.save("a", "   ")

    def test_a_name_that_is_not_a_filename_is_refused(self):
        with pytest.raises(ValueError):
            P.save("a/b", "text")

    def test_scoring_something_that_was_never_saved_is_refused(self):
        with pytest.raises(ValueError) as exc:
            P.record("ghost", 1.0)
        assert "save it before scoring it" in str(exc.value)

    def test_a_damaged_score_line_costs_only_itself(self, lab):
        P.save("a", "x")
        P.record("a", 3.0)
        (lab / "scores" / "a.ndjson").open("a", encoding="utf-8").write("{broken\n")
        P.record("a", 5.0)
        assert [r["score"] for r in P.scores("a")] == [3.0, 5.0]


class TestComparing:
    def _score(self, name, values, text=None):
        P.save(name, text or f"text for {name}")
        for v in values:
            P.record(name, v)

    def test_one_run_per_side_is_not_a_measurement(self):
        self._score("a", [3.0])
        self._score("b", [3.1])
        r = P.compare("a", "b")
        assert r["verdict"] == "not measured"
        assert "One result is not a measurement" in r["reason"]

    def test_an_unscored_variant_is_named_not_guessed(self):
        self._score("a", [1, 2])
        P.save("b", "never run")
        r = P.compare("a", "b")
        assert r["verdict"] == "not measured"
        assert r["reason"].startswith("b has no scored run")

    def test_a_wide_spread_is_noise_whatever_the_medians_say(self):
        self._score("a", [1.0, 9.0])
        self._score("b", [2.0, 2.1])
        r = P.compare("a", "b")
        assert r["verdict"] == "cannot tell"
        assert "spread too wide" in r["reason"]

    def test_overlapping_ranges_are_not_a_win(self):
        # Both spreads are tight (well under 15%), so the only thing stopping a
        # verdict is the overlap -- which is the case worth isolating.
        self._score("a", [4.8, 5.2])
        self._score("b", [5.1, 5.5])
        r = P.compare("a", "b")
        assert r["verdict"] == "cannot tell"
        assert "overlap" in r["reason"]

    def test_separated_ranges_decide_it_and_say_by_how_much(self):
        self._score("a", [5.0, 5.1, 5.2])
        self._score("b", [3.0, 3.1, 3.2])
        r = P.compare("a", "b")
        assert r["verdict"] == "better"
        assert r["winner"] == "a"
        assert r["separated"] is True
        assert "higher" in r["reason"] and "%" in r["reason"]

    def test_lower_is_better_for_a_cost(self):
        self._score("cheap", [10.0, 10.1])
        self._score("dear", [50.0, 50.1])
        r = P.compare("cheap", "dear", higher_is_better=False)
        assert r["verdict"] == "better" and r["winner"] == "cheap"

    def test_the_worse_direction_is_reported_as_worse_not_as_undecided(self):
        self._score("a", [1.0, 1.1])
        self._score("b", [9.0, 9.1])
        r = P.compare("a", "b")
        assert r["verdict"] == "worse" and r["winner"] == "b"


class TestTheReport:
    def test_an_empty_lab_says_so_instead_of_printing_a_header(self):
        assert "no prompt variants" in P.report()

    def test_losers_stay_in_the_report(self):
        P.save("winner", "x", note="the one that helped")
        P.save("loser", "y", note="the one that did not")
        P.record("winner", 5)
        text = P.report()
        assert "winner" in text and "loser" in text
        assert "the one that did not" in text

    def test_the_parent_is_shown_so_a_revert_is_visible(self):
        P.save("v1", "one")
        P.save("v2", "two", parent="v1")
        assert "branched from v1" in P.report()


class TestItIsReachableFromTheLoop:
    def test_prompt_lab_is_registered(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AUTOFORGE_PROMPTLAB", str(tmp_path / "lab"))
        from autoforge.agent import ForgeAgent
        from autoforge.autonomy.policy import FULL_FREEDOM
        from autoforge.core.llm import MockLLMClient

        a = ForgeAgent(MockLLMClient(script=[]), policy=FULL_FREEDOM)
        assert "prompt_lab" in a.registry.names()
        tool = a.registry.get("prompt_lab")
        assert "no prompt variants" in tool.fn(action="report")
        assert "saved variant" in tool.fn(action="save", variant="x",
                                         text="hello")
        assert "no scored run" in tool.fn(action="compare", variant="x",
                                         other="ghost")

    def test_current_snapshots_the_prompt_that_would_actually_run(
            self, tmp_path, monkeypatch):
        """Measuring the *stored* prompt instead of the rendered one would be the
        same mistake in a new place: the live prompt carries the mission block,
        the host probe and the budget lines, and those are what the model pays
        for."""
        monkeypatch.setenv("AUTOFORGE_PROMPTLAB", str(tmp_path / "lab"))
        from autoforge.agent import ForgeAgent
        from autoforge.autonomy.policy import FULL_FREEDOM
        from autoforge.core.llm import MockLLMClient

        a = ForgeAgent(MockLLMClient(script=[]), policy=FULL_FREEDOM)
        out = a.registry.get("prompt_lab").fn(action="current")
        assert "saved the live prompt" in out
        name = out.split(" as ")[1].split(" ")[0]
        rec = P.stats(name)
        assert rec.n == 0, "a snapshot is not a score"
        import json
        saved = json.loads((tmp_path / "lab" / f"{name}.json").read_text(
            encoding="utf-8"))
        assert saved["chars"] > 1000, "the live prompt is not the bare text"
