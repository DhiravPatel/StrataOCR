"""The steps after a release candidate (scripts/after_rc.py): order, checks, and nothing on the test split."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from strataocr.pipeline import profiles
from strataocr.pipeline.calibration import CALIBRATION_VERSION, calibration_path
from strataocr.recognition.word_counts import FORMAT, activate_counts
from strataocr.registry.registry import ModelRegistry

SPEC = importlib.util.spec_from_file_location(
    "after_rc", Path(__file__).resolve().parents[2] / "scripts" / "after_rc.py")
assert SPEC and SPEC.loader
after_rc = importlib.util.module_from_spec(SPEC)
sys.modules["after_rc"] = after_rc  # its dataclass looks itself up
SPEC.loader.exec_module(after_rc)

REC, PARTNER, DET = after_rc.REC_FAMILY, after_rc.PARTNER_FAMILY, after_rc.DET_FAMILY


class Lab:
    """A registry, a finished candidate, and a command line that writes what the real one would."""

    def __init__(self, root: Path, monkeypatch):
        self.root, self.ran, self.fits, self.valid, self.load = root, [], True, True, 1.0
        ModelRegistry(root)  # creates the tables
        for n, (family, version) in enumerate([(REC, "old"), (REC, "new"), (PARTNER, "p-old"), (PARTNER, "p-new"),
                                               (DET, "det")]):
            (root / version).mkdir()
            self.sql("INSERT INTO model_versions VALUES(?,?,'t','candidate',?,?,'{}',0,0)", family, version,
                     str(root / version), f"sha-{version}")
            self.activate(family, version, n)
        index = root / "word-counts/old-books-v2/counts.json"
        index.parent.mkdir(parents=True)
        index.write_text(json.dumps({"format": FORMAT, "files": {}}))
        self.rc = root / "rc/rc12-abc"
        self.rc.mkdir(parents=True)
        self.state(finished_at="now")
        monkeypatch.setattr(profiles, "PROFILES", profiles.AFTER_RC12)
        monkeypatch.setattr(after_rc.AfterRC, "cli", lambda job, *args: self.cli(job, *args))
        monkeypatch.setattr(after_rc.AfterRC, "free_gpu", lambda job: None)
        monkeypatch.setattr(after_rc.os, "getloadavg", lambda: (self.load, 1.0, 1.0))
        monkeypatch.setattr(after_rc.os, "cpu_count", lambda: 10)

    def sql(self, text: str, *values) -> None:
        with sqlite3.connect(self.root / "registry.sqlite") as c:
            c.execute(text, values)

    def activate(self, family: str, version: str, when: int) -> None:
        self.sql("INSERT OR REPLACE INTO active_models VALUES(?,?,?)", family, version, when)
        self.sql("INSERT INTO registry_audit VALUES(?,?,?,'activate','cli',NULL)", when, family, version)

    def state(self, **over) -> None:
        steps = {"model:recognizer": {"version": "new"}, "model:partner": {"version": "p-new"}}
        (self.rc / "state.json").write_text(json.dumps({"steps": steps, **over}))

    def cli(self, job, *args: str) -> None:
        self.ran.append(args)
        if args[:2] == ("models", "word-counts"):
            activate_counts(self.root, args[-1])
        elif args[0] == "calibrate" and self.fits:
            det, rec, settings, partners, layout = job.served("balanced")
            path = calibration_path(self.root / "new")
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps({"version": CALIBRATION_VERSION, "report_id": "r1", "params": {"a": 1, "b": 0},
                                        "fitted_on": {"detector_sha256": det, "recognizer_sha256": rec,
                                                      "config_fingerprint": settings, "partner_sha256": partners,
                                                      "layout_sha256": layout}}))
        elif args[:2] == ("models", "latency-ab"):
            Path(args[-1]).write_text(json.dumps({
                "valid": self.valid, "a": {"version": args[2]}, "b": {"version": args[3]}, "ratio_b_over_a": 1.5,
                "ci95": [1.4, 1.6], "verdict": "slower"}))
        elif args[0] == "benchmark":
            Path(args[-1]).write_text(json.dumps({"machine_load_avg_1m_at_end": self.load, "latency_ms": {"p50": 900}}))

    def run(self, *options: str) -> int:
        return after_rc.main(["--artifacts", str(self.root), "--wait", "0", *options])

    def files(self) -> dict[Path, bytes]:
        """All files, the registry by its content: SQLite moves its journal whenever a connection closes."""
        db = self.root / "registry.sqlite"
        with closing(sqlite3.connect(db)) as c:
            content = "\n".join(c.iterdump()).encode()
        return {db: content} | {p: p.read_bytes() for p in self.root.rglob("*")
                                if p.is_file() and not p.name.startswith(db.name)}


@pytest.fixture
def lab(tmp_path, monkeypatch) -> Lab:
    monkeypatch.chdir(tmp_path)  # restored afterwards: the script goes to the repository
    return Lab(tmp_path, monkeypatch)


def test_all_steps_run_once_in_order_and_stop_before_the_test_split(lab, capsys):
    assert lab.run() == 0
    kinds = [a[1] if a[0] == "models" else a[0] for a in lab.ran]
    assert kinds == ["word-counts", "calibrate", "latency-ab", "benchmark", "benchmark", "benchmark"]
    assert lab.ran[2][2:4] == ("old", "new")
    assert all(args[args.index("--split") + 1] == "validation" for args in lab.ran if "--split" in args)
    assert "test" not in {x for args in lab.ran for x in args} and "STOP." in capsys.readouterr().out
    lab.ran.clear()
    assert lab.run() == 0 and lab.ran == []  # nothing is left to do


def test_looking_changes_nothing(lab, capsys):
    before = lab.files()
    assert lab.run("--look") == 0
    assert lab.ran == [] and lab.files() == before
    out = capsys.readouterr().out
    assert out.count("OPEN") == 4 and "STOP." not in out
    assert "note: profile accurate will read without 1 of 2 partner recognizer(s)" in out  # there is no third reader
    assert out.count("note:") == 1


def test_what_a_step_rests_on_makes_it_open_again(lab):
    assert lab.run() == 0
    lab.ran.clear()
    lab.sql("UPDATE model_versions SET checkpoint_sha256 = 'other' WHERE version = 'p-new'")  # another partner
    assert lab.run() == 0
    kinds = [a[0] for a in lab.ran]  # fast reads without a partner; the two recognizers are the same
    assert kinds == ["calibrate", "benchmark", "benchmark"]


def test_people_decide_first(lab, monkeypatch, capsys):
    lab.state()
    assert lab.run() == 1 and "candidate" in capsys.readouterr().out  # the build is not finished
    lab.state(finished_at="now")
    lab.activate(PARTNER, "p-old", 9)
    assert lab.run() == 1 and "--partner-ok" in capsys.readouterr().out
    monkeypatch.setattr(profiles, "PROFILES", profiles.BEFORE_RC12)
    assert lab.run("--partner-ok") == 1 and "AFTER_RC12" in capsys.readouterr().out
    assert lab.ran == []
    assert lab.run("--partner-ok", "--keep-settings") == 0
    lab.activate(REC, "old", 10)
    assert lab.run("--partner-ok") == 1  # there is no way around the recognizer


def test_a_calibration_that_does_not_fit_stops_everything(lab, capsys):
    lab.fits = False
    assert lab.run() == 1
    assert [a[0] for a in lab.ran] == ["models", "calibrate"] and "calibration" in capsys.readouterr().out


def test_timing_waits_for_a_quiet_host(lab, capsys):
    lab.load = 9.0
    assert lab.run() == after_rc.NOT_NOW and lab.ran[-1][0] == "calibrate"
    lab.load, lab.valid = 1.0, False
    assert lab.run() == after_rc.NOT_NOW and lab.ran[-1][1] == "latency-ab"
    lab.valid = True
    assert lab.run() == 0
    assert "NOT NOW" in capsys.readouterr().out


def test_without_a_build(lab, capsys):
    assert lab.run("--name", "rc13", "--look") == 1 and "no build of rc13" in capsys.readouterr().out
