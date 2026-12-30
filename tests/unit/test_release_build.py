"""A release build runs for a day: what stops it, what continues it, and what it can know before it starts."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from strataocr.core.errors import StrataError, ValidationFailed
from strataocr.release import candidate
from strataocr.release.candidate import RCBuild, replacement_decision, validate_replacement_settings

MAIN, PARTNER = "strataocr-recognition-ctc", "strataocr-recognition-partner"
SAVES_ON_STOP = """
import pathlib, signal, sys, time
def save(*_): pathlib.Path("saved").write_text("x"); sys.exit(2)
signal.signal(signal.SIGTERM, save)
pathlib.Path("ready").write_text("x")
time.sleep(60)
"""


def _build(tmp_path: Path, plan: dict | None = None, **kwargs) -> RCBuild:
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump({"name": "rc0", "datasets": [], "models": []} | (plan or {})), encoding="utf-8")
    build = RCBuild(tmp_path, path, tmp_path / "artifacts", **kwargs)
    build.rc_dir = tmp_path / "rc"
    build.src.mkdir(parents=True, exist_ok=True)
    return build


def _repository(root: Path) -> tuple[Path, list[str]]:
    """A repository with two commits; returns it and their names."""
    def git(*args: str) -> str:
        name = ("-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false")
        done = subprocess.run(["git", *name, *args], cwd=root, check=True, stdout=subprocess.PIPE, text=True)
        return done.stdout.strip()

    root.mkdir()
    git("init", "-q")
    commits = []
    for text in ("one", "two"):
        (root / "file").write_text(text, encoding="utf-8")
        git("add", "file")
        git("commit", "-q", "-m", text)
        commits.append(git("rev-parse", "HEAD"))
    return root, commits


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_a_stop_reaches_the_training_and_waits_until_it_has_saved(tmp_path, sig):
    build = _build(tmp_path)

    def stop() -> None:
        while not (build.src / "ready").exists():
            time.sleep(0.05)
        os.kill(os.getpid(), sig)

    before = signal.getsignal(sig)
    threading.Thread(target=stop, daemon=True).start()
    with pytest.raises(KeyboardInterrupt):
        build.run(["-c", SAVES_ON_STOP], "train-x")
    assert (build.src / "saved").is_file()
    assert "stopped during train-x" in (build.rc_dir / "build.log").read_text(encoding="utf-8")
    assert signal.getsignal(sig) == before


DEAF = """
import pathlib, signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
pathlib.Path("ready").write_text("x")
time.sleep(60)
"""


@pytest.mark.parametrize(("step", "saved"), [(SAVES_ON_STOP, True), (DEAF, False)])
def test_a_step_that_takes_too_long_may_save_itself_before_it_is_killed(tmp_path, monkeypatch, step, saved):
    build = _build(tmp_path)

    class Slow(subprocess.Popen):
        def wait(self, timeout: float | None = None) -> int:
            if timeout == 3600.0:  # the time of the step is over as soon as it can be stopped
                while not (build.src / "ready").exists():
                    time.sleep(0.05)
                raise subprocess.TimeoutExpired("step", timeout)
            return super().wait(timeout)

    monkeypatch.setattr(candidate.subprocess, "Popen", Slow)
    monkeypatch.setattr(candidate, "SAVE_TIMEOUT_S", 30.0 if saved else 0.2)
    started = time.monotonic()
    with pytest.raises(ValidationFailed, match="step x did not end within 1 hours"):
        build.run(["-c", step], "x", timeout=3600.0)
    assert (build.src / "saved").is_file() == saved and time.monotonic() - started < 50


def test_a_training_that_outlived_its_build_blocks_the_next_one(tmp_path):
    repo, _ = _repository(tmp_path / "repo")

    def start() -> RCBuild:
        build = _build(tmp_path)
        build.repo = repo
        build.preflight()
        return build

    first = start()
    with pytest.raises(ValidationFailed, match="is being built already"):
        start()
    first.src.mkdir()
    first.run(["-c", "import os, sys; os.fstat(int(sys.argv[1]))", str(first.lock)], "step")  # it has the lock too
    with subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE, pass_fds=(first.lock,)) as orphan:
        os.close(first.lock)  # the build was killed
        with pytest.raises(ValidationFailed, match="a step of it still runs"):
            start()
        orphan.communicate(b"\n")
    os.close(start().lock)


def test_a_new_commit_does_not_silently_start_the_trainings_again(tmp_path):
    repo, (old, new) = _repository(tmp_path / "repo")

    def start(commit: str | None) -> RCBuild:
        build = _build(tmp_path, commit=commit)
        build.repo = repo
        build.preflight()
        os.close(build.lock)
        return build

    started = start(old)
    assert started.rc_dir.name == f"rc0-{old[:8]}"
    assert start(None).commit == new  # nothing was trained yet
    (started.rc_dir / "experiments").mkdir()
    started.mark("dataset:x")
    with pytest.raises(ValidationFailed, match=f"--commit {old[:8]}"):
        start(None)
    again = start(old[:8])
    assert (again.commit, again.done("dataset:x")) == (old, True)
    assert start("HEAD").commit == new
    state = started.rc_dir / "state.json"
    state.rename(tmp_path / "old-state.json")  # to repeat all steps: its trainings are still there
    with pytest.raises(ValidationFailed, match=f"--commit {old[:8]}"):
        start(None)
    started.state["finished_at"] = "now"
    started.save()
    assert start(None).commit == new


def test_a_named_commit_is_built_with_its_own_plan(tmp_path):
    """The plan in the checkout may have changed since: the build would mix two commits."""
    repo, _ = _repository(tmp_path / "repo")
    plan = repo / "file"
    plan.write_text(yaml.safe_dump({"name": "newer", "datasets": [], "models": []}), encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.org", "-c",
                    "commit.gpgsign=false", "commit", "-qam", "plan"], check=True)
    plan.write_text(yaml.safe_dump({"name": "edited", "datasets": [], "models": []}), encoding="utf-8")

    def start(commit: str | None) -> RCBuild:
        build = RCBuild(repo, plan, tmp_path / "artifacts", commit=commit)
        build.preflight()
        assert build.lock is not None
        os.close(build.lock)
        return build

    assert start(None).plan["name"] == "edited"
    named = start("HEAD")
    assert named.plan["name"] == "newer" and "newer" in (named.rc_dir / "plan.yaml").read_text(encoding="utf-8")
    with pytest.raises(ValidationFailed, match="nowhere is not a commit"):
        start("nowhere")


def test_finished_steps_are_not_mixed_with_another_plan(tmp_path):
    repo, _ = _repository(tmp_path / "repo")

    def start(**plan) -> RCBuild:
        build = _build(tmp_path, plan)
        build.repo = repo
        try:
            build.preflight()
        finally:
            os.close(build.lock)
        return build

    start(replacement_rule="strict")
    first = start(replacement_rule="real_first")  # nothing is finished yet
    first.mark("dataset:x")
    with pytest.raises(ValidationFailed, match="finished steps of another plan"):
        start(replacement_rule="strict")
    assert "real_first" in (first.rc_dir / "plan.yaml").read_text(encoding="utf-8")
    assert start(replacement_rule="real_first").done("dataset:x")
    (first.rc_dir / "state.json").rename(tmp_path / "old-state.json")
    assert not start(replacement_rule="strict").done("dataset:x")


def test_a_plan_with_a_longer_name_does_not_block_this_one(tmp_path):
    repo, (old, new) = _repository(tmp_path / "repo")

    def start(name: str, commit: str | None = None) -> RCBuild:
        build = _build(tmp_path, {"name": name}, commit=commit)
        build.repo = repo
        build.preflight()
        os.close(build.lock)
        return build

    (start("rc0-wide", old).rc_dir / "experiments").mkdir()
    assert start("rc0").commit == new


def _with_recipe(tmp_path: Path, real: dict | None = None) -> RCBuild:
    build = _build(tmp_path, {
        "datasets": [{"base": "synthetic.yaml", "id": "made", "version": "1"}],
        "models": [{"name": "m", "base": "recipe.yaml",
                    "overrides": {"data.validation_manifest": "/not/there/manifest.yaml"},
                    "evaluate": [{"dataset": "made"}, {"manifest": "datasets/synthetic/lines/manifest.yaml"}]}],
        "real_evaluation": real})
    (build.src / "synthetic.yaml").write_text("output_dir: datasets/synthetic/old\n", encoding="utf-8")
    (build.src / "recipe.yaml").write_text(
        "# datasets/real/only-in-a-comment/manifest.yaml\n"
        "data:\n  train_manifest: datasets/synthetic/old/manifest.yaml\n"
        "  extra_train:\n    - {manifest: datasets/real/words/manifest.yaml, split: train}\n", encoding="utf-8")
    return build


@pytest.fixture
def _free_disk(monkeypatch) -> None:
    monkeypatch.setattr(candidate.shutil, "disk_usage", lambda _: SimpleNamespace(free=100 * 10**9))


@pytest.mark.usefixtures("_free_disk")
def test_missing_datasets_are_found_before_the_first_training(tmp_path):
    build = _with_recipe(tmp_path, {"manifest": "datasets/real/pages/manifest.yaml"})
    build.artifacts.mkdir()
    build.plan["pipeline_evaluation"] = {"layout_dataset": "layout", "pages_dataset": "made"}
    names = ("real/pages", "real/words", "synthetic/layout", "synthetic/lines")
    needed = [tmp_path.resolve() / "datasets" / name / "manifest.yaml" for name in names]
    with pytest.raises(ValidationFailed) as error:
        build.check_inputs()
    missing = error.value.message.split("missing: ")[1].split(", ")
    assert sorted(missing) == sorted(["/not/there/manifest.yaml", *map(str, needed)])
    del build.plan["models"][0]["overrides"]
    for path in needed:
        path.parent.mkdir(parents=True)
        path.write_text("", encoding="utf-8")
    build.check_inputs()  # the generated dataset is made by the build


@pytest.mark.usefixtures("_free_disk")
def test_a_full_disk_and_unknown_settings_are_found_before_the_first_training(tmp_path, monkeypatch):
    build = _with_recipe(tmp_path)
    del build.plan["models"][0]["overrides"]
    build.artifacts.mkdir()
    for name in ("real/words", "synthetic/lines"):
        (tmp_path / "datasets" / name).mkdir(parents=True)
        (tmp_path / "datasets" / name / "manifest.yaml").write_text("", encoding="utf-8")
    build.check_inputs()
    with monkeypatch.context() as m:
        m.setattr(candidate.shutil, "disk_usage", lambda _: SimpleNamespace(free=3 * 10**9))
        with pytest.raises(ValidationFailed, match="3 GB of disk space"):
            build.check_inputs()
    for options, message in (({"word_count": "x"}, "unknown pipeline option"),
                             ({"word_counts": "x"}, "missing or unreadable")):
        with pytest.raises(StrataError, match=message):
            build._check_real_options(options)
    build._check_real_options({"word_counts": "active"})
    with pytest.raises(ValidationFailed, match="options"):
        validate_replacement_settings({"real_evaluation": {"manifest": "m", "options": ["word_counts"]}})


def _fake_comparison(monkeypatch, build: RCBuild, active: dict[str, str]) -> list[tuple[str, str]]:
    """Lets every candidate win. Returns the real checks: (model, active recognizer at that time)."""
    from strataocr.registry import registry

    monkeypatch.setattr(registry, "ModelRegistry", lambda root: SimpleNamespace(
        active=lambda f: {"version": active[f], "artifact_dir": "a"} if f in active else None))
    build.state = {"steps": {f"model:{name}": {"family": family, "version": f"new {name}", "artifact": "a"}
                             for name, family in (("partner", PARTNER), ("main", MAIN))}}
    checks: list[tuple[str, str]] = []

    def real_check(name: str, rc: dict, cur: dict | None) -> dict:
        checks.append((name, active[MAIN]))
        return {"verdict": "better", "split": "v", "cer": {"delta": -0.1, "ci95": [-0.2, -0.1]}}

    def cli(*args: str, log_name: str) -> str:
        if args[:2] == ("models", "activate"):
            active[{"new main": MAIN, "new partner": PARTNER}[args[2]]] = args[2]
        return json.dumps({"metrics": {"strict": {"overall": {"cer": 0.04}}}})

    build.real_check, build.cli = real_check, cli  # type: ignore[method-assign,assignment]
    return checks


TWO_MODELS = {"replacement_rule": "real_first", "models": [
    {"name": "partner", "evaluate": [{"manifest": "m.yaml"}]}, {"name": "main", "evaluate": [{"manifest": "m.yaml"}]}]}


def test_a_partner_trained_first_is_judged_beside_the_new_recognizer(monkeypatch, tmp_path):
    build = _build(tmp_path, TWO_MODELS)
    active = {MAIN: "old main", PARTNER: "old partner"}
    checks = _fake_comparison(monkeypatch, build, active)
    build.compare_and_activate()
    assert checks == [("main", "old main"), ("partner", "new main")]
    assert [d["model"] for d in build.state["steps"]["compare"]] == ["main", "partner"]
    assert active == {MAIN: "new main", PARTNER: "new partner"}


def test_a_decision_survives_a_stop_during_the_next_comparison(monkeypatch, tmp_path):
    """Compared again, the new model would only meet itself, and the record would say so."""
    build = _build(tmp_path, TWO_MODELS)
    checks = _fake_comparison(monkeypatch, build, {MAIN: "old main", PARTNER: "old partner"})
    judge = build.real_check

    def stopped(name: str, rc: dict, cur: dict | None) -> dict:
        if name == "partner":
            raise KeyboardInterrupt
        return judge(name, rc, cur)

    build.real_check = stopped  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        build.compare_and_activate()
    build.state = json.loads((build.rc_dir / "state.json").read_text(encoding="utf-8"))
    build.real_check = judge  # type: ignore[method-assign]
    build.compare_and_activate()
    assert [name for name, _ in checks] == ["main", "partner"]
    assert build.state["steps"]["compare"][0]["active_version"] == "old main"


def test_a_stop_during_the_activation_loses_neither_the_decision_nor_the_activation(monkeypatch, tmp_path):
    build = _build(tmp_path, TWO_MODELS)
    active = {MAIN: "old main", PARTNER: "old partner"}
    checks = _fake_comparison(monkeypatch, build, active)
    cli = build.cli

    def stopped(*args: str, log_name: str) -> str:
        if args[:2] == ("models", "activate"):
            raise KeyboardInterrupt
        return cli(*args, log_name=log_name)

    build.cli = stopped  # type: ignore[method-assign,assignment]
    with pytest.raises(KeyboardInterrupt):
        build.compare_and_activate()
    build.state = json.loads((build.rc_dir / "state.json").read_text(encoding="utf-8"))
    build.cli = cli  # type: ignore[method-assign]
    build.compare_and_activate()
    assert checks == [("main", "old main"), ("partner", "new main")]  # the recognizer was judged once
    assert active == {MAIN: "new main", PARTNER: "new partner"}
    assert not {"to_activate", "decisions"} & build.state.keys()


def test_both_sides_are_read_with_the_settings_that_will_be_served(monkeypatch, tmp_path):
    from strataocr.evaluation import pagetext_eval

    group = {"books": 1, "cer": {"delta": -0.1, "ci95": [-0.2, -0.1]}, "word_recall": {}, "verdict": "better"}
    monkeypatch.setattr(pagetext_eval, "compare_page_reports",
                        lambda a, b: {"dataset": "d", "groups": {"overall": group}})
    build, ran = _build(tmp_path, {"real_evaluation": {"manifest": "m", "options": {"word_counts": "old"}}}), []

    def cli(*args: str, log_name: str) -> str:
        ran.append(args)
        out = Path(args[args.index("--out-dir") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / f"d-validation-{args[args.index('--label') + 1]}.json").write_text("{}", encoding="utf-8")
        return ""

    build.cli = cli  # type: ignore[method-assign,assignment]
    result = build.real_check("m", {"family": MAIN, "artifact": "new"}, {"version": "old"})
    assert result is not None and result["options"] == {"word_counts": "old"}
    assert [args[args.index("--set") + 1] for args in ran] == ['word_counts="old"'] * 2
    assert "--recognizer" not in ran[0] and ran[1][-2:] == ("--recognizer", "new")


def test_only_the_owner_can_let_a_model_pass_a_collapse_on_generated_words():
    """RC11's partner: 5 -> 11 wrong Malayalam characters of 1102 block it whatever its margin is."""
    evidence = {"test": "paired_bootstrap", "ci95": [0.009136, 0.014997], "warnings": [
        "by_language ml: cer 0.0045 -> 0.0100 (significantly worse, n=1102); the aggregate metric can hide this"]}

    def decide(**model) -> dict:
        return replacement_decision(False, evidence, {"replacement_rule": "real_first"}, model, higher=False,
                                    active_traceable=True, rc_traceable=True, real_verdict="better", point_change=0.012)

    assert not decide(non_inferiority_margin=0.01)["activate"]
    assert decide(non_inferiority_margin=0.02)["blocked_by_collapse"]
    assert decide(non_inferiority_margin=0.02, block_on_collapse=False)["activate"]
    assert not decide(non_inferiority_margin=0.01, block_on_collapse=False)["activate"]
    for plan in ({"block_on_collapse": None}, {"models": [{"name": "m", "block_on_collapse": None}]}):
        with pytest.raises(ValidationFailed, match="true or false"):  # an empty value must not switch the rule off
            validate_replacement_settings(plan)


def test_one_stop_that_arrives_twice_still_saves(monkeypatch):
    from strataocr.training import recognition

    now = [100.0]
    monkeypatch.setattr(recognition.time, "monotonic", lambda: now[0])
    flag = recognition._StopFlag()
    flag._handle(signal.SIGINT, None)
    now[0] += 1
    flag._handle(signal.SIGTERM, None)
    assert flag.stop
    now[0] += recognition.SAME_STOP_S
    with pytest.raises(KeyboardInterrupt):
        flag._handle(signal.SIGTERM, None)


def test_release_tests_that_take_too_long_fail_their_gate_only(monkeypatch, tmp_path):
    from strataocr.release import gates

    def slow(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(gates.subprocess, "run", slow)
    gate = gates._run_tests(tmp_path)
    assert gate.status == "fail" and "not finished after 90 minutes" in gate.detail


def test_the_report_names_the_reason_and_real_validation(tmp_path):
    build = _build(tmp_path, {"models": [{"name": "partner"}]})
    real = {"split": "real:validation", "books": 80, "options": {"word_counts": "old"}, "verdict": "better",
            "cer": {"delta": -0.0062, "ci95": [-0.008, -0.004]}}
    decision = {"model": "partner", "metric": "cer", "higher_is_better": False, "split": "s:test", "rc_value": 0.04,
                "active_value": 0.03, "activated": False, "reason": "blocked by a collapse", "real_evaluation": real}
    build.state = {"started_at": "then", "steps": {"model:partner": {"version": "0.1.0+x", "onnx_parity": True},
                                                   "compare": [decision, {**decision, "real_evaluation": None}]}}
    older = {k: v for k, v in decision.items() if k != "reason"}  # RC1 to RC11 recorded less
    older["real_evaluation"] = {k: v for k, v in real.items() if k != "options"}
    text = build.report().read_text(encoding="utf-8")
    build.state["steps"]["compare"] = [older]
    assert "no reason recorded" in build.report().read_text(encoding="utf-8")
    assert "**partner** not activated: blocked by a collapse" in text
    assert text.count("CER -0.0062 [-0.0080, -0.0040], better") == 1 and "'word_counts': 'old'" in text
