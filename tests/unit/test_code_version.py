"""The code version a training run records (provenance ``git_commit``)."""

from __future__ import annotations

import json

import pytest

from strataocr.core import env
from strataocr.core.errors import ValidationFailed

A, B = "a" * 40, "b" * 40


@pytest.mark.parametrize(("commits", "want"), [
    ([A], A), ([f"{A}-dirty"], f"{A}-dirty"),
    ([A, B], f"{A}-dirty"),  # finished with other code than it was started with: no commit makes these weights
    ([f"{A}-dirty", B], f"{A}-dirty"), ([A, "unknown"], "unknown")])
def test_weights_made_with_two_versions_have_no_clean_commit(commits, want):
    assert env.one_commit(commits) == want


def test_a_run_keeps_the_versions_it_was_worked_on_with(tmp_path, monkeypatch):
    now = {"commit": f"{A}-dirty"}
    monkeypatch.setattr(env, "git_commit", lambda: now["commit"])
    assert env.run_commits(tmp_path) == [f"{A}-dirty"]
    # written before 2026-12-26: one name only
    (tmp_path / "environment.json").write_text(json.dumps({"git_commit": f"{A}-dirty"}), encoding="utf-8")
    assert env.run_commits(tmp_path) == [f"{A}-dirty"]
    now["commit"] = B  # the owner commits while the run is stopped
    commits = env.run_commits(tmp_path)
    assert commits == [f"{A}-dirty", B]
    text = json.dumps({"git_commit": env.one_commit(commits), "git_commits": commits})
    (tmp_path / "environment.json").write_text(text, encoding="utf-8")
    assert env.run_commits(tmp_path) == commits


def test_a_release_training_stops_at_the_start_when_its_commit_is_not_the_expected_one(tmp_path, monkeypatch):
    now = {"commit": A}
    monkeypatch.setattr(env, "git_commit", lambda: now["commit"])
    monkeypatch.setenv(env.EXPECTED_COMMIT, A)
    assert env.run_commits(tmp_path) == [A]
    for other in ("unknown", f"{A}-dirty", B):
        now["commit"] = other
        with pytest.raises(ValidationFailed, match="one clean commit"):
            env.run_commits(tmp_path)
    now["commit"] = A
    (tmp_path / "environment.json").write_text(json.dumps({"git_commit": "unknown"}), encoding="utf-8")
    with pytest.raises(ValidationFailed, match="one clean commit"):  # a resumed run that began without a known commit
        env.run_commits(tmp_path)
