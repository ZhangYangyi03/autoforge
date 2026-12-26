"""AGENTS.md reaches the model, not just the human.

The failure this closes was silent and measurable: this repo has carried an
`AGENTS.md` since the bus was written, and grepping the package for the filename
returned nothing. The conventions a session must follow -- a claim before a
shared file, a peer's summary is not evidence, read the board before you commit
-- were documentation for the operator and invisible to the agent they were
written for. A rule that has to be discovered by opening the file is a rule that
is obeyed only when the run happens to look.

These tests pin the three properties that make it usable rather than merely
present: it is found (walking up, bounded), it is affordable (read once per
change, not once per turn), and it is bounded (a large file is cut and says so).
"""
from __future__ import annotations

import os

import pytest

from autoforge.agent import _PROJECT_DOC_CACHE, project_instructions


@pytest.fixture(autouse=True)
def clean_cache(monkeypatch, tmp_path):
    _PROJECT_DOC_CACHE.clear()
    monkeypatch.chdir(tmp_path)
    yield
    _PROJECT_DOC_CACHE.clear()


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class TestFindingIt:
    def test_a_tree_without_one_costs_exactly_nothing(self, tmp_path):
        assert project_instructions() == ""

    def test_the_file_in_the_current_directory_is_used(self, tmp_path):
        write(tmp_path / "AGENTS.md", "claim a lane first")
        text = project_instructions()
        assert "claim a lane first" in text
        assert "PROJECT INSTRUCTIONS" in text

    def test_a_parent_directory_is_searched_because_sessions_start_in_subdirs(
            self, tmp_path):
        write(tmp_path / "AGENTS.md", "root rule")
        child = tmp_path / "autoforge" / "core"
        child.mkdir(parents=True)
        os.chdir(child)
        assert "root rule" in project_instructions()

    def test_the_search_is_bounded_so_a_deep_tree_does_not_walk_to_the_root(
            self, tmp_path):
        write(tmp_path / "AGENTS.md", "far away")
        deep = tmp_path / "a" / "b" / "c" / "d" / "e"
        deep.mkdir(parents=True)
        os.chdir(deep)
        assert project_instructions(max_up=1) == ""

    def test_the_nearest_file_wins(self, tmp_path):
        write(tmp_path / "AGENTS.md", "outer")
        inner = tmp_path / "pkg"
        write(inner / "AGENTS.md", "inner")
        os.chdir(inner)
        text = project_instructions()
        assert "inner" in text and "outer" not in text


class TestItIsAffordable:
    def test_it_is_read_once_and_then_served_from_cache(self, tmp_path, monkeypatch):
        path = write(tmp_path / "AGENTS.md", "v1")
        first = project_instructions()
        # Change the *file* without changing its size or mtime: a cache keyed on
        # the content would re-read here, and the point of the key is that it
        # does not have to.
        st = path.stat()
        path.write_text("v2", encoding="utf-8")
        os.utime(path, (st.st_atime, st.st_mtime))
        assert project_instructions() == first

    def test_a_real_change_is_picked_up(self, tmp_path):
        path = write(tmp_path / "AGENTS.md", "before")
        assert "before" in project_instructions()
        path.write_text("after a rule was added\n", encoding="utf-8")
        assert "after a rule was added" in project_instructions()


class TestItIsBounded:
    def test_a_large_file_is_cut_and_says_so(self, tmp_path):
        body = "x" * 5000
        write(tmp_path / "AGENTS.md", body)
        text = project_instructions(limit=100)
        assert text.count("x") == 100
        assert "truncated" in text
        assert "5000 chars" in text

    def test_a_file_under_the_limit_is_not_marked_truncated(self, tmp_path):
        write(tmp_path / "AGENTS.md", "short")
        assert "truncated" not in project_instructions()

    def test_an_unreadable_file_is_an_absent_one_not_a_crash(self, tmp_path,
                                                            monkeypatch):
        write(tmp_path / "AGENTS.md", "x")

        def boom(*a, **k):
            raise OSError("denied")

        monkeypatch.setattr("builtins.open", boom)
        assert project_instructions() == ""
