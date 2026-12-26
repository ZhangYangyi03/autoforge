"""The board's second half: threads, tags, previews, and a watcher.

Codex's message board carries three things this file's bus did not have, and
each of them exists because of a failure that is easy to have and hard to see:

  * a *thread* -- a conversation, so that reading "the reply to my question"
    does not mean reading every message anyone posted in between.
  * *tags* -- a subject a reader can subscribe to, so coordination does not
    require everybody to read everything.
  * a *preview* -- the body cut down for listing. A reader that pulls a
    megabyte per line to find out whether it cares stops polling, and a bus
    nobody polls is a file.

Plus the one thing a file of lines cannot do and a watcher can fake: wait.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

import pytest

from autoforge.bus import PREVIEW_CHARS, Bus


@pytest.fixture()
def bus(tmp_path):
    return Bus(tmp_path / "bus")


class TestThreadsAndTags:
    def test_a_thread_is_one_conversation(self, bus):
        bus.send(sender="a", board="b", body="first", thread="T1")
        bus.send(sender="a", board="b", body="interruption", thread="T2")
        bus.send(sender="b", board="b", body="second", thread="T1")
        got = [e["body"] for e in bus.read("b", "r1", thread="T1")]
        assert got == ["first", "second"], (
            "a filtered read must still advance the cursor past what it hid, or "
            "the next read resurrects the interruption")

    def test_a_tag_is_a_subject_not_a_sender(self, bus):
        bus.send(sender="a", board="b", body="the ui broke", tags=["ui", "bug"])
        bus.send(sender="a", board="b", body="the parser broke", tags=["bug"])
        bus.send(sender="a", board="b", body="nothing to do with it")
        assert [e["body"] for e in bus.read("b", "r", tag="ui")] == ["the ui broke"]
        assert len(bus.read("b", "r2", tag="bug")) == 2
        assert bus.read("b", "r3", tag="absent") == []

    def test_an_entry_without_the_new_fields_still_reads(self, bus, tmp_path):
        """Every line already on disk predates threads and tags. A reader that
        needed the fields would make the existing board unreadable, which is a
        migration disguised as a feature."""
        path = bus.board_path("b")
        path.write_text(json.dumps({"id": "x", "ts": "2026-01-01T00:00:00+08:00",
                                    "from": "a", "to": "*", "kind": "msg",
                                    "body": "old", "reply_to": None}) + "\n",
                       encoding="utf-8")
        assert [e["body"] for e in bus.read("b", "r")] == ["old"]
        assert bus.read("b", "r2", thread="T1") == []
        assert bus.read("b", "r3", tag="anything") == []

    def test_a_message_can_be_pinned_to_the_turn_it_was_written_for(self, bus):
        entry = bus.send(sender="a", board="b", body="hi", turn="7")
        assert entry["turn"] == "7", (
            "the turn is what lets a host tell 'this arrived while an answer was "
            "being computed' from 'this caused that answer'")

    def test_filters_compose(self, bus):
        bus.send(sender="a", board="b", body="x", thread="T1", tags=["ui"])
        bus.send(sender="a", board="b", body="y", thread="T1", tags=["api"])
        assert [e["body"] for e in bus.read("b", "r", thread="T1", tag="api")] == ["y"]

    def test_tail_filters_without_touching_the_cursor(self, bus):
        bus.send(sender="a", board="b", body="one", thread="T1")
        bus.send(sender="a", board="b", body="two", thread="T2")
        assert [e["body"] for e in bus.tail("b", 10, thread="T2")] == ["two"]
        assert bus.cursor("b", "r") == 0


class TestPreview:
    def test_a_long_body_is_cut_for_listing_and_says_so(self, bus):
        bus.send(sender="a", board="b", body="x" * (PREVIEW_CHARS * 3))
        listed = bus.read("b", "r", public=True)
        assert len(listed[0]["body"]) < PREVIEW_CHARS * 3
        assert listed[0]["truncated"] is True
        assert str(PREVIEW_CHARS * 3) in listed[0]["body"]

    def test_the_plain_read_is_never_truncated(self, bus):
        body = "y" * (PREVIEW_CHARS * 2)
        bus.send(sender="a", board="b", body=body)
        assert bus.read("b", "r")[0]["body"] == body

    def test_a_broken_line_survives_both_reads(self, bus):
        path = bus.board_path("b")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{not json\n", encoding="utf-8")
        assert "broken" in bus.read("b", "r", public=True)[0]


class TestTheRendererShowsWhyALineWasSelected:
    def test_thread_and_tags_are_visible(self, bus):
        from autoforge.bus import render

        entry = bus.send(sender="a", board="b", body="hi", thread="T1",
                         tags=["ui"], turn="4")
        text = render(entry)
        assert "thread=T1" in text and "tags=ui" in text and "turn=4" in text

    def test_an_old_entry_renders_exactly_as_before(self, bus):
        from autoforge.bus import render

        text = render({"ts": "2026-01-01T00:00:00+08:00", "from": "a",
                       "to": "*", "kind": "msg", "body": "hello"})
        assert text.endswith("hello") and "[" not in text.split("]")[1]


class TestTheWatcher:
    """`watch` is polling, and the test says so rather than pretending. What it
    proves is the part that was missing: a second process can see an entry
    arrive without being told to look."""

    def _env(self, bus_dir):
        # A UTF-8 pipe on purpose. The repo path is Chinese, and this host's
        # default console codec is GBK -- the child is fine, the *test* fails to
        # decode its own error message about the child, which is a false failure
        # that looks like a real one.
        return dict(os.environ, AUTOFORGE_BUS_DIR=str(bus_dir),
                    PYTHONIOENCODING="utf-8")

    def _run(self, args, bus_dir, timeout=40):
        env = self._env(bus_dir)
        env.pop("PYTHONPATH", None)
        return subprocess.run(
            [sys.executable, "-m", "autoforge", "bus"] + args,
            capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace",
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            env=env)

    def test_an_entry_that_lands_while_watching_is_printed(self, tmp_path):
        bus = Bus(tmp_path)
        bus.send(sender="a", board="b", body="before the watch")
        proc = subprocess.Popen(
            [sys.executable, "-m", "autoforge", "bus", "watch", "--as", "w",
             "--board", "b", "--interval", "0.3", "--timeout", "20"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            encoding="utf-8", errors="replace",
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            env=self._env(tmp_path))
        try:
            time.sleep(1.2)
            bus.send(sender="a", board="b", body="while watching")
            out = ""
            deadline = time.time() + 15
            while time.time() < deadline:
                line = proc.stdout.readline()
                out += line
                if "while watching" in out:
                    break
            assert "while watching" in out, out
        finally:
            proc.kill()
            proc.communicate(timeout=10)

    def test_watching_does_not_consume_what_it_prints(self, tmp_path):
        bus = Bus(tmp_path)
        bus.send(sender="a", board="b", body="still unread")
        self._run(["watch", "--as", "w", "--board", "b", "--timeout", "1"], tmp_path)
        assert bus.cursor("b", "w") == 0, (
            "a watcher that advanced the cursor would make every message it "
            "printed unread for the session that owns that name")
