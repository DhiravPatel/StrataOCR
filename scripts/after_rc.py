"""The steps between a finished release candidate and the reading of the test split, in the right order (ADR-0028 am.).

    .venv/bin/python scripts/after_rc.py --look      only look: what is done, what comes next; nothing runs or changes
    caffeinate -i .venv/bin/python scripts/after_rc.py       do what is missing, then stop before the test split

1. candidate    its build is finished, its recognizer and its partner are active
2. settings     the owner has switched the profiles (``PROFILES = AFTER_RC12`` in pipeline/profiles.py)
3. word counts  activate them: the served output changes from here on
4. calibration  fit it on validation, for exactly the models, counts and settings that are active now
5. recognizer   time the new recognizer against the one before (``models latency-ab``) on a quiet host
6. profiles     time per page of every profile on the same generated book pages

Every step looks at the real state first (registry, active word counts, the calibration's own record, the timing
reports), so a rerun does only what is missing, and a step is done again when something it rests on has changed. The
test split is never read here: that is done once, by hand, on the owner's word. No step activates a model.

Exit codes: 0 all steps are done (with --look: also when some are open), 1 a check failed, 75 not now (on battery, the
Mac is busy, or not quiet enough for timing): run it again later.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from strataocr.pipeline import profiles  # noqa: E402
from strataocr.pipeline.calibration import Calibration, config_fingerprint, load_calibration  # noqa: E402
from strataocr.pipeline.ocr import (  # noqa: E402
    DET_FAMILY,
    LAYOUT_FAMILY,
    PARTNER_2_FAMILY,
    PARTNER_FAMILY,
    REC_FAMILY,
    PipelineConfig,
)
from strataocr.recognition.word_counts import active_counts  # noqa: E402

REAL = "datasets/real/strata-real-wikisource/manifest.yaml"
CROPS = "datasets/synthetic/strata-synth-crops-v2-r9/manifest.yaml"
PAGES = "datasets/synthetic/strata-synth-pages-v3-book/manifest.yaml"
NOT_NOW = 75
# What uses the GPU, also as "python -m strataocr.cli.main --artifacts X --json train", a step of a release build
BUSY = (r"^[^ ]*[Pp]ython[^ ]* ([^ ]*bin/strataocr|-m strataocr\.cli\.main) (--[^ ]+ ([^- ][^ ]* )?)*"
        r"(train|evaluate-pages|calibrate|benchmark|dataset (label|align)-pages|release (build-rc|decide)) ")


class Stop(Exception):
    """The steps cannot go on: a check failed (code 1), or not now (code 75)."""

    def __init__(self, why: str, code: int = 1):
        super().__init__(why)
        self.code = code


@dataclass
class Step:
    name: str
    done: Callable[[], str | None]  # what was found when the step is done, None when it is still to do
    todo: str
    run: Callable[[], None] | None = None  # None: the step is somebody's decision, not this script's


class AfterRC:
    def __init__(self, a: argparse.Namespace):
        self.a, self.artifacts = a, Path(a.artifacts)
        self.rc = Path(a.rc_dir) if a.rc_dir else self._latest()
        self.reports = self.rc / "after"

    def _latest(self) -> Path:
        found = sorted(self.artifacts.glob(f"rc/{self.a.name}-*/state.json"), key=lambda p: p.stat().st_mtime)
        if not found:
            raise Stop(f"no build of {self.a.name} under {self.artifacts / 'rc'}")
        return found[-1].parent

    # ------------------------------------------------------------------ what is active now (read only)
    def _query(self, sql: str, *values: str) -> list[tuple]:
        db = self.artifacts / "registry.sqlite"
        with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)) as c:
            return c.execute(sql, values).fetchall()

    def active(self) -> dict[str, dict[str, str]]:
        """Version, artifact directory and checksum of the active model of every family."""
        rows = self._query("SELECT a.family, m.version, m.artifact_dir, m.checkpoint_sha256 FROM active_models a "
                           "JOIN model_versions m ON m.family = a.family AND m.version = a.version")
        # a relocated registry holds paths relative to it; an absolute path stays as it is
        return {family: {"version": v, "dir": str(self.artifacts / d), "sha256": s} for family, v, d, s in rows}

    def config(self, profile: str) -> PipelineConfig:
        """The settings a pipeline of this profile runs with now (``OCRPipeline._with_counts``)."""
        return replace(profiles.profile_config(profile), word_counts=active_counts(self.artifacts))

    def served(self, profile: str) -> tuple[str, str, str, str | None, str | None]:
        """What a calibration is valid for: checksums of detector and recognizer, settings, partners and layout."""
        cfg, act = self.config(profile), self.active()
        readers = [act[f]["sha256"] for f in (PARTNER_FAMILY, PARTNER_2_FAMILY) if f in act][:cfg.max_partners]
        partners = "+".join(sorted(readers)) if cfg.use_partner and cfg.lm_weight is not None else ""
        layout = act[LAYOUT_FAMILY]["sha256"] if cfg.use_layout and LAYOUT_FAMILY in act else None
        return act[DET_FAMILY]["sha256"], act[REC_FAMILY]["sha256"], config_fingerprint(cfg), partners or None, layout

    # ------------------------------------------------------------------ the steps
    def steps(self) -> list[Step]:
        a = self.a
        return [
            Step("candidate", self.candidate, "finish the build, then activate its models (strataocr release decide); "
                 "--partner-ok goes on although its partner is not active"),
            Step("settings", self.settings, "the owner sets PROFILES = AFTER_RC12 in pipeline/profiles.py; "
                 "--keep-settings goes on with the present ones"),
            Step("word counts", self.counts, f"activate {a.word_counts}",
                 lambda: self.cli("models", "word-counts", "--activate", a.word_counts)),
            Step("calibration", self.calibration, "fit it on validation (reads 220 pages)", self.calibrate),
            Step("recognizer", self.latency, "time the new recognizer against the one before, on a quiet host",
                 self.time_recognizer),
            Step("profiles", self.page_times, "time every profile on generated book pages, on a quiet host",
                 self.time_profiles),
        ]

    def candidate(self) -> str | None:
        state = json.loads((self.rc / "state.json").read_text(encoding="utf-8"))
        if not state.get("finished_at"):
            return None
        act, said = self.active(), []
        for name, family in (("recognizer", REC_FAMILY), ("partner", PARTNER_FAMILY)):
            built = state["steps"].get(f"model:{name}")
            if built is None:
                continue
            now = act.get(family, {}).get("version", "none")
            if now != built["version"]:
                if name == "recognizer" or not self.a.partner_ok:
                    print(f"  the active {name} is {now}, not {built['version']}")
                    return None
                said.append(f"partner stays {now}")
            else:
                said.append(f"{name} {now}")
        return ", ".join(said)

    def settings(self) -> str | None:
        if profiles.PROFILES is profiles.AFTER_RC12:
            act = self.active()
            for name in profiles.PROFILES:  # word counts are the next step, so only readers can be missing here
                cfg = profiles.profile_config(name)
                readers = [f for f in (PARTNER_FAMILY, PARTNER_2_FAMILY) if f in act][:cfg.max_partners]
                if missing := profiles.missing_parts(name, len(readers) if cfg.use_partner else 0, True):
                    print(f"  note: profile {name} will read without {' and '.join(missing)}, as every result will say")
            return "AFTER_RC12"
        return "the present ones (--keep-settings)" if self.a.keep_settings else None

    def counts(self) -> str | None:
        name = active_counts(self.artifacts)
        return name if name == self.a.word_counts else None

    def fitted(self) -> Calibration | None:
        return load_calibration(Path(self.active()[REC_FAMILY]["dir"]), *self.served(profiles.DEFAULT_PROFILE))

    def calibration(self) -> str | None:
        cal = self.fitted()
        return f"{cal.report_id}, valid for what is active now" if cal is not None else None

    def calibrate(self) -> None:
        self.free_gpu()
        self.cli("calibrate", "--manifest", self.a.manifest, "--split", "validation")

    def _versions(self) -> tuple[str, str]:
        """The recognizer that was active before, and the one that is active now."""
        new = self.active()[REC_FAMILY]["version"]
        rows = self._query("SELECT version FROM registry_audit WHERE family = ? AND version <> ? "
                           "AND action = 'activate' ORDER BY ts DESC LIMIT 1", REC_FAMILY, new)
        if not rows:
            raise Stop("the registry knows no recognizer that was active before")
        return rows[0][0], new

    def latency(self) -> str | None:
        report = _json(self.reports / "latency-ab.json")
        if (not report or not report["valid"]
                or (report["a"]["version"], report["b"]["version"]) != self._versions()):
            return None
        return f"{report['ratio_b_over_a']}x the time per batch, 95% CI {report['ci95']} ({report['verdict']})"

    def time_recognizer(self) -> None:
        self.quiet()
        self.cli("models", "latency-ab", *self._versions(), "--manifest", CROPS, "--split", "validation",
                 "-o", str(self.reports / "latency-ab.json"))
        if self.latency() is None:
            raise Stop("the host did not stay quiet, the comparison does not count", NOT_NOW)

    def _page_report(self, profile: str) -> Path:
        """The name says what was timed, so other models or settings are timed again."""
        what = hashlib.sha256(json.dumps(self.served(profile)).encode()).hexdigest()[:10]
        return self.reports / f"pages-{profile}-{what}.json"

    def _page_time(self, profile: str) -> float | None:
        report = _json(self._page_report(profile))
        if not report or report["machine_load_avg_1m_at_end"] > (os.cpu_count() or 1):
            return None
        return report["latency_ms"]["p50"] / 1000

    def page_times(self) -> str | None:
        times = {p: self._page_time(p) for p in profiles.PROFILES}
        if any(t is None for t in times.values()):
            return None
        return ", ".join(f"{p} {t:.2f} s" for p, t in times.items()) + " per page (median)"

    def time_profiles(self) -> None:
        for p in profiles.PROFILES:
            if self._page_time(p) is None:
                self.quiet()
                self.cli("benchmark", "--profile", p, "--manifest", PAGES, "--split", "validation", "--max-pages", "20",
                         "-o", str(self._page_report(p)))
                if self._page_time(p) is None:
                    raise Stop("the host did not stay quiet, this time does not count", NOT_NOW)

    # ------------------------------------------------------------------ helpers
    def cli(self, *args: str) -> None:
        print(f"  $ strataocr {' '.join(args)}", flush=True)
        command = [sys.executable, "-m", "strataocr.cli.main", "--artifacts", str(self.artifacts), *args]
        code = subprocess.call(command, cwd=ROOT)  # noqa: S603 - no shell; our own command line
        if code:
            raise Stop(f"strataocr {args[0]} ended with code {code}")

    def free_gpu(self) -> None:
        """Long GPU work needs mains power, and must not run beside a training or another reading."""
        if sys.platform == "darwin" and "AC Power" not in _output("pmset", "-g", "batt"):
            raise Stop("the Mac is on battery", NOT_NOW)
        if busy := _output("pgrep", "-fl", BUSY).strip():
            raise Stop(f"the GPU is in use: {busy.splitlines()[0][:150]}", NOT_NOW)

    def quiet(self) -> None:
        """Wait until the Mac has little else to do; a timing beside other work measures that work."""
        most, end = self.a.max_load * (os.cpu_count() or 1), time.monotonic() + 60 * self.a.wait
        while True:
            self.free_gpu()
            load = os.getloadavg()[0]
            if load <= most:
                return
            if time.monotonic() >= end:
                raise Stop(f"the load is {load:.1f}, timing needs {most:.1f} or less", NOT_NOW)
            time.sleep(15)

    def go(self) -> int:
        print(f"{self.rc.name}{' (only looking)' if self.a.look else ''}")
        blocked = False
        for step in self.steps():
            found = step.done()
            if found is None and not self.a.look:
                if step.run is None:
                    raise Stop(f"{step.name}: {step.todo}")
                print(f"  run   {step.name}: {step.todo}", flush=True)
                self.reports.mkdir(exist_ok=True)
                step.run()
                found = step.done()
                if found is None:
                    raise Stop(f"{step.name}: the step ran but its result is not there or does not fit what is active")
            print(f"  {'done' if found else 'OPEN'}  {step.name}: {found or step.todo}", flush=True)
            blocked = blocked or found is None
        if not blocked:
            print(LAST.format(manifest=self.a.manifest))
        return 0


LAST = """\
STOP. Everything before the test split is done. Restart the API server: it keeps the old code until then.
Still for people to decide:
- Do the new settings help the new models too? They were chosen with other models. Read validation both ways:
    strataocr evaluate-pages --manifest {manifest} --split validation --label rc-served
    the same with --label rc-plain --set strip_words=null --set join_line_ends=null, then strataocr compare-pages
- The test split is read ONCE, and only when the owner says so (then rescore-pages for references 0.3.0, ADR-0049):
    strataocr evaluate-pages --manifest {manifest} --split test"""


def _json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _output(*command: str) -> str:
    return subprocess.run(command, capture_output=True, text=True).stdout  # noqa: S603 - no shell; fixed commands


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("--look", action="store_true", help="only say what is done and what is open")
    p.add_argument("--name", default="rc12", help="release candidate (its newest build is used)")
    p.add_argument("--rc-dir", help="a certain build: artifacts/rc/<name>-<commit>")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--word-counts", default="old-books-v2")
    p.add_argument("--manifest", default=REAL, help="real pages; only their validation split is read")
    p.add_argument("--partner-ok", action="store_true", help="go on although the candidate's partner is not active")
    p.add_argument("--keep-settings", action="store_true", help="go on with the profiles as they are")
    p.add_argument("--max-load", type=float, default=0.4, help="load per CPU core that still counts as quiet")
    p.add_argument("--wait", type=float, default=30, help="minutes to wait for a quiet host")
    a = p.parse_args(argv)
    os.chdir(ROOT)
    try:
        after = AfterRC(a)
        if a.look:
            return after.go()
        with (after.rc / "after.lock").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise Stop("it is running already", NOT_NOW) from None
            return after.go()
    except Stop as why:
        print(f"{'NOT NOW' if why.code == NOT_NOW else 'STOPPED'}: {why}")
        return why.code


if __name__ == "__main__":
    raise SystemExit(main())
