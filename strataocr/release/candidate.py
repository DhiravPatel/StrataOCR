"""Release-candidate (RC) build orchestrator: reproducible data -> clean-commit training -> evaluation -> decision.

Why a separate checkout: model provenance must name the exact code that trained the model. Training runs inside a
detached ``git worktree`` at the current HEAD (the tree must be clean), so edits made in the main checkout while an
RC builds can never leak into training, evaluation or export. Data, fonts and artifacts are shared by absolute
path; the worktree itself is never modified (so provenance records a clean commit, not ``-dirty``).

Steps (each recorded in ``<rc_dir>/state.json``; a rerun resumes after the last completed step):
  1. preflight: clean tree, HEAD commit
  2. worktree at that commit (+ symlink to the approved fonts, which are not in git)
  3. datasets: regenerate from configs (with an RC-specific id/version/output) and validate
  4. per model: train -> held-out evaluation(s) -> model card -> ONNX parity -> promote to *candidate*
  5. comparison: evaluate the currently active model on the same held-out split; the RC replaces it only if it
     is at least as good on the primary metric, or (``replacement_rule: prefer_traceable``) non-inferior within a
     stated margin while replacing an untraceable model (no automatic *stable* promotion — a human decision); a
     partner recognizer that replaces none needs a significant gain on real validation. Partners come last, whatever
     was trained first: they are judged beside the recognizer that is active by then
  6. pipeline evaluation with the RC models: E2E words + reading order, tables, fields, benchmark
  7. release-gate snapshot and a report (JSON + Markdown)
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess  # noqa: S404 - fixed argv, no shell
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import Any

import yaml

from strataocr.core.env import EXPECTED_COMMIT
from strataocr.core.errors import ValidationFailed
from strataocr.core.io import atomic_write_json, atomic_write_text

PRIMARY_METRIC = {  # task -> (path into the evaluation report, higher_is_better)
    "detection": (("metrics", "f_score"), True),
    "recognition": (("metrics", "strict", "overall", "cer"), False),
    "layout": (("metrics", "f_score"), True),
    "classification": (("metrics", "accuracy"), True),
    "table": (("hybrid", "metrics", "cell_structure_f1"), True),  # the pipeline runs the hybrid reader
}
DET_FAMILY_NAME, REC_FAMILY_NAME = "strataocr-detection-seg", "strataocr-recognition-ctc"
PARTNER_FAMILY_NAMES = ("strataocr-recognition-partner", "strataocr-recognition-partner-2")
FAMILY_TASK = {
    "strataocr-detection-seg": "detection",
    "strataocr-recognition-ctc": "recognition",
    "strataocr-recognition-partner": "recognition",
    "strataocr-recognition-partner-2": "recognition",
    "strataocr-layout-seg": "layout",
    "strataocr-doc-classifier": "classification",
    "strataocr-table-split": "table",
}


def _is_subset(want: object, have: object) -> bool:
    """Every key/value of ``want`` (the config the RC would train with now) is present and equal in ``have`` (the
    config recorded in a model's provenance, which also contains defaults)."""
    if isinstance(want, dict):
        return isinstance(have, dict) and all(k in have and _is_subset(v, have[k]) for k, v in want.items())
    if isinstance(want, (list, tuple)) and isinstance(have, (list, tuple)):
        return len(want) == len(have) and all(_is_subset(a, b) for a, b in zip(want, have, strict=True))
    return want == have


def completed_stage_artifact(exp_dir: Path, tracking_db: Path, config: dict) -> Path | None:
    """Artifact of a run of this RC stage whose training already COMPLETED (a later step such as evaluation failed),
    so a rerun continues after training instead of retraining. Reused only if the artifact verifies and its recorded
    training config matches ``config`` (an edited plan or recipe forces retraining)."""
    import sqlite3
    from contextlib import closing

    from strataocr.registry.checkpoint import load_artifact

    if not (exp_dir.is_dir() and tracking_db.is_file()):
        return None
    names = [d.name for d in exp_dir.iterdir() if d.is_dir()]
    if not names:
        return None
    marks = ",".join("?" * len(names))
    q = f"SELECT summary_json FROM runs WHERE status='completed' AND run_id IN ({marks}) ORDER BY updated_at DESC"  # noqa: S608
    with closing(sqlite3.connect(f"file:{tracking_db}?mode=ro", uri=True, timeout=10)) as c:
        rows = [r[0] for r in c.execute(q, names)]
    for summary in rows:
        art = (json.loads(summary or "{}") or {}).get("artifact")
        if not art or not Path(art).is_dir():
            continue
        try:
            _, _, prov = load_artifact(art)  # checksum + provenance verification
        except Exception:  # noqa: BLE001, S112 - an unverifiable artifact is skipped, never reused
            continue
        if _is_subset(config, prov.training_config):
            return Path(art)
    return None


def resumable_run(exp_dir: Path, tracking_db: Path) -> Path | None:
    """Latest unfinished run of an RC training stage: it has resume state (``checkpoints/last.pt``) and the experiment
    tracker does not record it as completed. The trainer itself refuses a resume whose config differs (config
    SHA-256 check), so a changed recipe can never be continued silently."""
    import sqlite3
    from contextlib import closing

    if not exp_dir.is_dir():
        return None
    runs = sorted((d for d in exp_dir.iterdir() if d.is_dir() and (d / "checkpoints" / "last.pt").is_file()),
                  key=lambda d: d.stat().st_mtime, reverse=True)
    completed: set[str] = set()
    if runs and tracking_db.is_file():
        with closing(sqlite3.connect(f"file:{tracking_db}?mode=ro", uri=True, timeout=10)) as c:
            marks = ",".join("?" * len(runs))
            q = f"SELECT run_id FROM runs WHERE status='completed' AND run_id IN ({marks})"  # noqa: S608 - placeholders
            completed = {r[0] for r in c.execute(q, [d.name for d in runs])}
    return next((d for d in runs if d.name not in completed), None)


REPLACEMENT_RULES = ("strict", "prefer_traceable", "real_first")
MAX_NON_INFERIORITY_MARGIN = 0.05  # metric units; a plan may not tolerate a larger possible loss


def activation_decision(better: bool, evidence: dict | None, plan: dict) -> tuple[bool, bool, list[str]]:
    """(activate, blocked_by_collapse, collapse warnings) under the strict rule. The aggregate rule ("at least as
    good", ADR-0019) is necessary; a significant collapse of a breakdown group (paired test, ADR-0023) blocks
    activation unless the plan sets ``block_on_collapse: false``."""
    d = replacement_decision(better, evidence, plan | {"replacement_rule": "strict"}, {}, higher=True,
                             active_traceable=True, rc_traceable=True)
    return d["activate"], d["blocked_by_collapse"], d["collapses"]


def traceability(artifact_dir: str | Path) -> tuple[bool, str]:
    """True when an artifact was trained from a clean, known commit and is not a smoke model (release gates M6 and
    M8). Unreadable provenance counts as untraceable."""
    from strataocr.registry.checkpoint import read_provenance

    try:
        prov = read_provenance(artifact_dir)
    except Exception as exc:  # noqa: BLE001 - any failure means "not traceable"
        return False, f"provenance unreadable ({type(exc).__name__})"
    commit = prov.git_commit or "unknown"
    ok = commit != "unknown" and not commit.endswith("-dirty") and not prov.smoke_test
    return ok, f"git_commit={commit[:12]} smoke_test={bool(prov.smoke_test)}"


def worst_case_bound(evidence: dict | None, higher: bool) -> float | None:
    """The paired 95% CI bound of (RC - active) in the 'worse' direction, or None without paired evidence."""
    if not evidence or evidence.get("test") != "paired_bootstrap" or not evidence.get("ci95"):
        return None
    lo, hi = evidence["ci95"]
    return float(lo) if higher else float(hi)


def validate_replacement_settings(plan: dict) -> None:
    real = plan.get("real_evaluation")
    if real is not None:
        if not isinstance(real, dict) or not real.get("manifest"):
            raise ValidationFailed("real_evaluation needs a manifest")
        if not isinstance(real.get("options") or {}, dict):
            raise ValidationFailed("real_evaluation: options must be pipeline settings, e.g. {word_counts: <name>}")
        if real.get("split", "validation") == "test":
            raise ValidationFailed("real_evaluation must not use a test split: it drives an activation decision")
    rule = plan.get("replacement_rule", "strict")
    if rule not in REPLACEMENT_RULES:
        raise ValidationFailed(f"replacement_rule must be one of {', '.join(REPLACEMENT_RULES)}")
    if not all(isinstance(x.get("block_on_collapse", True), bool) for x in (plan, *plan.get("models", []))):
        raise ValidationFailed("block_on_collapse must be true or false")  # an empty value would switch the rule off
    for m in plan.get("models", []):
        margin = m.get("non_inferiority_margin")
        if margin is None:
            continue
        if isinstance(margin, bool) or not isinstance(margin, (int, float)) \
                or not 0 < margin <= MAX_NON_INFERIORITY_MARGIN:
            raise ValidationFailed(f"{m.get('name')}: non_inferiority_margin must be in (0, "
                                   f"{MAX_NON_INFERIORITY_MARGIN}]")


def replacement_decision(better: bool, evidence: dict | None, plan: dict, model: dict, *, higher: bool,
                         active_traceable: bool, rc_traceable: bool, real_verdict: str | None = None,
                         point_change: float | None = None, first_partner: bool = False) -> dict:
    """Decide whether an RC model replaces the active one (ADR-0019, amended 2026-11-30).

    - ``strict`` (default): the RC must be at least as good on the aggregate primary metric.
    - ``prefer_traceable``: as strict, and additionally an RC trained from a clean commit (not smoke) replaces an
      active model that is *not* traceable when it is non-inferior: the worst-case bound of the paired 95% CI of
      (RC - active) loses at most the model's ``non_inferiority_margin``. Without paired evidence or a margin this
      path is closed. It cannot replace a traceable model, so it cannot be used to drift accuracy down step by step.
    - ``real_first`` (ADR-0044): when the plan's real evaluation finds the RC significantly better, that decides,
      provided the synthetic primary metric loses at most ``non_inferiority_margin`` (paired worst case, else the
      point change). Significantly worse on real never activates. Otherwise ``prefer_traceable`` applies.
    - ``first_partner``: a partner model (ADR-0041) whose family has no active model. It replaces nothing, so there is
      no metric to compare, and the pipeline works without it but every page takes longer with it. Under every rule
      only a significant gain on real validation activates it; without a real evaluation it stays off.
    A significant collapse of a breakdown group blocks every path (unless the plan or the model's own entry in it says
    ``block_on_collapse: false``)."""
    rule = plan.get("replacement_rule", "strict")
    if rule not in REPLACEMENT_RULES:
        raise ValidationFailed(f"replacement_rule must be one of {', '.join(REPLACEMENT_RULES)}")
    collapses = [w for w in (evidence or {}).get("warnings", []) if "hide" in w]
    margin = model.get("non_inferiority_margin")
    bound = worst_case_bound(evidence, higher)
    guard = bound if bound is not None else point_change
    if first_partner:
        eligible = real_verdict == "better"
        reason = ("significantly better on real validation" if eligible else
                  f"not proven better on real validation ({real_verdict or 'no real evaluation'})")
        reason += "; first model of an optional partner family"
    elif rule == "real_first" and real_verdict == "worse":
        eligible, reason = False, "significantly worse on real validation"
    elif rule == "real_first" and real_verdict == "better":
        if better:
            eligible, reason = True, "significantly better on real validation and at least as good on synthetic"
        elif margin is None or guard is None:
            eligible, reason = False, "better on real validation, but no synthetic non-inferiority margin or evidence"
        elif (guard >= -margin) if higher else (guard <= margin):
            eligible = True
            reason = (f"significantly better on real validation; synthetic change {guard:+.6f} within margin "
                      f"{margin}")
        else:
            eligible = False
            reason = f"better on real validation, but synthetic change {guard:+.6f} exceeds margin {margin}"
    elif better:
        eligible, reason = True, "at least as good on the aggregate primary metric"
    elif rule == "strict":
        eligible, reason = False, "worse on the aggregate primary metric (strict rule)"
    elif active_traceable:
        eligible, reason = False, "worse on aggregate and the active model is already traceable"
    elif not rc_traceable:
        eligible, reason = False, "the RC model is not traceable (smoke or unknown/dirty commit)"
    elif margin is None or bound is None:
        eligible, reason = False, "no non-inferiority margin or no paired evidence"
    elif (bound >= -margin) if higher else (bound <= margin):
        eligible = True
        reason = (f"non-inferior: paired CI95 worst-case change {bound:+.6f} within margin {margin}; replaces an "
                  "untraceable active model")
    else:
        eligible = False
        reason = f"not non-inferior: paired CI95 worst-case change {bound:+.6f} exceeds margin {margin}"
    blocked = bool(eligible and collapses and model.get("block_on_collapse", plan.get("block_on_collapse", True)))
    if blocked:
        reason += "; blocked by a breakdown-group collapse"
    activate = bool(eligible and not blocked and plan.get("activate_if_better", True))
    return {"activate": activate, "blocked_by_collapse": blocked, "collapses": collapses, "rule": rule,
            "reason": reason, "worst_case_change": bound, "non_inferiority_margin": margin,
            "active_traceable": active_traceable, "rc_traceable": rc_traceable}


def _is_first_partner(family: str, active: dict | None) -> bool:
    """A partner model that would add a recognizer to the pipeline instead of replacing one."""
    return active is None and family in PARTNER_FAMILY_NAMES


def redecide(rc_dir: Path, artifacts: Path, *, rule: str | None = None, margins: dict[str, float] | None = None,
             apply: bool = False, repo: Path | None = None) -> list[dict]:
    """Re-apply a replacement rule to an RC's recorded comparison evidence without retraining. A model whose active
    version changed since the RC compared it is skipped (its evidence is stale). With ``apply`` the eligible RC
    models are activated (audited as ``release-decide``). The result is written next to the RC state."""
    from strataocr.registry.registry import ModelRegistry

    rc_dir, artifacts = rc_dir.resolve(), artifacts.resolve()  # real checks run with the worktree as cwd
    state = json.loads((rc_dir / "state.json").read_text(encoding="utf-8"))
    plan = yaml.safe_load((rc_dir / "plan.yaml").read_text(encoding="utf-8"))
    if rule is not None:
        plan["replacement_rule"] = rule
    for m in plan["models"]:
        if margins and m["name"] in margins:
            m["non_inferiority_margin"] = margins[m["name"]]
    validate_replacement_settings(plan)
    models = {m["name"]: m for m in plan["models"]}
    reg = ModelRegistry(artifacts)
    out = []
    for d in state["steps"].get("compare", []):
        cur = reg.active(d["family"])
        row: dict[str, Any] = {"model": d["model"], "family": d["family"], "rc_version": d["rc_version"],
                               "active_version": cur["version"] if cur else None}
        if cur is not None and cur["version"] == d["rc_version"]:
            out.append(row | {"activate": False, "reason": "already active"})
            continue
        if (cur["version"] if cur else None) != d["active_version"]:
            out.append(row | {"activate": False, "reason": "active model changed since the RC comparison (stale)"})
            continue
        higher = bool(d["higher_is_better"])
        rc_val, cur_val = d["rc_value"], d["active_value"]
        better = cur_val is None or (rc_val >= cur_val if higher else rc_val <= cur_val)
        rc_art = reg.get(d["family"], d["rc_version"])["artifact_dir"]
        rc_tr, rc_why = traceability(rc_art)
        cur_tr, cur_why = traceability(cur["artifact_dir"]) if cur else (False, "none active")
        real, first = None, _is_first_partner(d["family"], cur)
        if first or plan.get("replacement_rule") == "real_first":
            b = RCBuild(repo or Path.cwd(), rc_dir / "plan.yaml", artifacts)
            b.rc_dir, b.state = rc_dir, state
            b.plan = plan
            real = b.real_check(d["model"], {"family": d["family"], "artifact": str(rc_art),
                                             "version": d["rc_version"]}, cur)
        dec = replacement_decision(better, d.get("evidence"), plan, models.get(d["model"], {}), higher=higher,
                                   active_traceable=cur_tr, rc_traceable=rc_tr,
                                   real_verdict=(real or {}).get("verdict"),
                                   point_change=None if cur_val is None else rc_val - cur_val, first_partner=first)
        row |= dec | {"real_evaluation": real} | {"metric": d["metric"], "rc_value": rc_val, "active_value": cur_val,
                      "rc_provenance": rc_why, "active_provenance": cur_why, "applied": False}
        if apply and dec["activate"]:
            reg.activate(d["family"], d["rc_version"], actor="release-decide")
            row["applied"] = True
        out.append(row)
    record = {"created_at": datetime.now(UTC).isoformat(timespec="seconds"), "rc": state.get("name"),
              "commit": state.get("commit"), "rule": plan.get("replacement_rule", "strict"),
              "margins": {k: v.get("non_inferiority_margin") for k, v in models.items()}, "applied": apply,
              "decisions": out}
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    atomic_write_json(rc_dir / "reports" / f"redecide-{stamp}.json", record)
    return out


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,  # noqa: S603,S607
        timeout=600,  # a checkout on a busy host; one that breaks off leaves an RC directory that never builds
    ).stdout.strip()


def _last_json(stdout: str) -> Any:
    """Commands may print progress lines before their JSON result: parse the last top-level JSON object/array."""
    lines = stdout.rstrip().splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if lines[i][:1] in ("{", "["):
            try:
                return json.loads("\n".join(lines[i:]))
            except json.JSONDecodeError:
                continue
    raise ValidationFailed("command produced no JSON result")


def _same_generator_config(manifest: Path, cfg: dict) -> bool:
    """True if ``manifest`` exists and records the SHA-256 of exactly this (default-resolved) generator config."""
    if not manifest.is_file():
        return False
    from strataocr.core.hashing import sha256_json
    from strataocr.data.manifest import load_manifest

    gen = cfg.get("generator", "lines")
    if gen == "pages":
        from strataocr.synthetic.pages import PagesConfig as C
    elif gen == "crops":
        from strataocr.synthetic.crops import CropsConfig as C  # type: ignore[assignment]
    else:
        from strataocr.synthetic.lines import LinesConfig as C  # type: ignore[assignment]
    from strataocr.synthetic.pages import config_dict

    model = C.model_validate(cfg)
    resolved = sha256_json(config_dict(model) if gen in ("pages", "crops") else model.model_dump(mode="json"))
    return load_manifest(manifest).origin.generator_config_sha256 == resolved


def _dig(d: dict, path: tuple[str, ...]) -> Any:
    for k in path:
        d = d[k]
    return d


def _strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, (dict, list)):
        for value in node.values() if isinstance(node, dict) else node:
            yield from _strings(value)


@contextlib.contextmanager
def _stops_passed_to(proc: subprocess.Popen) -> Iterator[list[int]]:
    """Pass a stop on to the running step instead of ending before it: a training saves its state first, and one that
    outlives its build would be trained twice by the next one. Yields the signals received."""
    stops: list[int] = []

    def forward(signum: int, frame: object) -> None:  # noqa: ARG001
        stops.append(signum)
        proc.terminate()

    previous: dict[signal.Signals, Any] = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(ValueError):  # not in the main thread
            previous[sig] = signal.signal(sig, forward)
    try:
        yield stops
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


# A training step only stops here if it hangs: the wide recognizer needs 17 to 29 hours on a busy host (T-115), and a
# stopped build resumes from its last checkpoint.
TRAIN_TIMEOUT_S = 72 * 3600.0
SAVE_TIMEOUT_S = 900.0  # what a step gets to save itself when its time is over; a validation may have to end first
MIN_FREE_BYTES = 5 * 10**9  # an RC needs about 1 GB; swap files of a busy host can take the rest
# Used after hours of training. Loaded at the start, so that edits of this checkout cannot mix two versions of the code.
LATER_MODULES = ("registry.registry", "registry.checkpoint", "evaluation.compare", "evaluation.samples",
                 "evaluation.pagetext_eval")


class RCBuild:
    def __init__(self, repo: Path, plan_path: Path, artifacts: Path, python: str | None = None,
                 commit: str | None = None):
        """``commit``: build this commit instead of HEAD, e.g. to go on with a build after new commits."""
        self.repo = repo.resolve()
        self.wanted_commit = commit
        self.lock: int | None = None
        self.plan_path = plan_path.resolve()
        self.plan_text = self.plan_path.read_text(encoding="utf-8")
        self.plan = yaml.safe_load(self.plan_text)
        self.artifacts = artifacts.resolve()
        self.python = python or sys.executable
        self.commit = ""
        self.rc_dir = Path()
        self.state: dict[str, Any] = {}

    # ------------------------------------------------------------------ plumbing
    def log(self, msg: str) -> None:
        line = f"{datetime.now(UTC).isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        with open(self.rc_dir / "build.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def save(self) -> None:
        atomic_write_json(self.rc_dir / "state.json", self.state)

    def done(self, key: str) -> bool:
        return key in self.state.get("steps", {})

    def mark(self, key: str, value: Any = True) -> None:
        self.state.setdefault("steps", {})[key] = value
        self.save()

    def run(self, args: list[str], log_name: str, timeout: float = 4 * 3600, ok: tuple[int, ...] = (0,),
            env: dict[str, str] | None = None) -> str:
        """Run ``python -m strataocr.cli.main ...`` (or ``python -c``) inside the clean worktree."""
        out = self.rc_dir / "logs" / f"{log_name}.log"
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        stdout_path = self.rc_dir / "logs" / f"{log_name}.stdout"
        # stdout is streamed to a file (live progress for long trainings), then read back for the JSON result.
        with open(out, "w", encoding="utf-8") as fh, open(stdout_path, "w", encoding="utf-8") as so:
            proc = subprocess.Popen(  # noqa: S603
                [self.python, *args], cwd=self.src, stdout=so, stderr=fh, env=env and {**os.environ, **env},
                pass_fds=() if self.lock is None else (self.lock,))
            with _stops_passed_to(proc) as stops:
                try:
                    proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=SAVE_TIMEOUT_S)
                    proc.kill()
                    proc.wait()
                    raise ValidationFailed(f"step {log_name} did not end within {timeout / 3600:g} hours; "
                                           f"see {out}") from None
        self.log(f"{log_name}: exit {proc.returncode} in {time.time() - t0:.0f}s")
        if stops:
            self.log(f"stopped during {log_name}; the same command goes on from here")
            raise KeyboardInterrupt
        stdout = stdout_path.read_text(encoding="utf-8")
        if proc.returncode not in ok:
            raise ValidationFailed(f"step {log_name} failed (exit {proc.returncode}); see {out}")
        return stdout

    def cli(self, *args: str, log_name: str, timeout: float = 4 * 3600, ok: tuple[int, ...] = (0,),
            env: dict[str, str] | None = None) -> str:
        return self.run(["-m", "strataocr.cli.main", "--artifacts", str(self.artifacts), *args], log_name, timeout, ok,
                        env)

    @property
    def src(self) -> Path:
        return self.rc_dir / "src"

    # ------------------------------------------------------------------ steps
    def preflight(self) -> None:
        # Everything that trains, evaluates or configures the RC comes from HEAD via a clean worktree. Local edits
        # in this checkout cannot affect it; they are recorded (orchestrator provenance) rather than blocking.
        dirty = _git(self.repo, "status", "--porcelain")
        self.commit = self._find_commit(self.wanted_commit or "HEAD")
        if self.wanted_commit is not None:
            self._use_plan_of_commit()
        self.rc_dir = self.artifacts / "rc" / f"{self.plan['name']}-{self.commit[:8]}"
        if self.wanted_commit is None:
            self._refuse_second_start()
        self.rc_dir.mkdir(parents=True, exist_ok=True)
        self._take_lock()
        state_file = self.rc_dir / "state.json"
        self.state = (
            json.loads(state_file.read_text())
            if state_file.is_file()
            else {
                "name": self.plan["name"],
                "commit": self.commit,
                "started_at": datetime.now(UTC).isoformat(),
                "plan_sha256": hashlib.sha256(self.plan_text.encode("utf-8")).hexdigest(),
                "orchestrator_checkout_dirty_files": dirty.splitlines()[:200],
            }
        )
        self._refuse_other_plan()
        atomic_write_text(self.rc_dir / "plan.yaml", self.plan_text)
        self.save()
        self.log(f"RC {self.plan['name']} at commit {self.commit}")

    def _find_commit(self, name: str) -> str:
        try:
            return _git(self.repo, "rev-parse", "--verify", f"{name}^{{commit}}")
        except subprocess.CalledProcessError as exc:
            raise ValidationFailed(f"{name} is not a commit of {self.repo}") from exc

    def _use_plan_of_commit(self) -> None:
        """``--commit`` means the plan of that commit as well: the file in this checkout may belong to newer ones."""
        try:
            name = self.plan_path.relative_to(self.repo).as_posix()
            self.plan_text = _git(self.repo, "show", f"{self.commit}:{name}") + "\n"
        except (ValueError, subprocess.CalledProcessError):
            return  # not a committed plan: the file counts
        self.plan = yaml.safe_load(self.plan_text)
        validate_replacement_settings(self.plan)

    def _refuse_second_start(self) -> None:
        """A new commit gives a new RC directory, and hours of training in the old one would silently start again."""
        for other in sorted((self.artifacts / "rc").glob(f"{self.plan['name']}-*")):
            if other == self.rc_dir or not (other / "experiments").is_dir():
                continue
            name, commit = other.name.rsplit("-", 1)
            file = other / "state.json"  # moved away: all steps run again (_refuse_other_plan)
            state = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
            if "finished_at" not in state and name == self.plan["name"]:  # "rc1-*" also finds rc1-x
                raise ValidationFailed(f"{other.name} has trainings and is not finished. Go on with it: --commit "
                                       f"{commit}. Start again from the newest commit: --commit HEAD")

    def _refuse_other_plan(self) -> None:
        """Finished steps are not repeated, so the rest of the build must follow the plan they were made with."""
        stored = self.rc_dir / "plan.yaml"
        if (self.state.get("steps") and stored.is_file()
                and yaml.safe_load(stored.read_text(encoding="utf-8")) != self.plan):
            raise ValidationFailed(f"{self.rc_dir.name} has finished steps of another plan ({stored}). Go on with that "
                                   "plan, or move state.json away to repeat all steps with the new one (trainings with "
                                   "an unchanged recipe are kept)")

    def _take_lock(self) -> None:
        """One build per RC directory. Every step inherits the lock: a training that outlived its build holds it."""
        self.lock = os.open(self.rc_dir / "build.lock", os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValidationFailed(f"{self.rc_dir.name} is being built already, or a step of it still runs. Find it: "
                                   f"pgrep -fl {self.rc_dir.name}; it saves itself after pkill -TERM") from None

    def check_inputs(self) -> None:
        """What the build reads after hours of training must be there now."""
        made = {self.dataset_dir(spec["id"]) / "manifest.yaml" for spec in self.plan["datasets"]}
        needed = {self._manifest(ev) for m in self.plan["models"] for ev in m["evaluate"]}
        for m in self.plan["models"]:
            needed |= {text for text in _strings(self._recipe(m)) if text.endswith("/manifest.yaml")}
        for name in (self.plan.get("pipeline_evaluation") or {}).values():
            needed.add(str(self.dataset_dir(name) / "manifest.yaml"))
        if real := self.plan.get("real_evaluation"):
            needed.add(str((self.repo / real["manifest"]).resolve()))
            self._check_real_options(real.get("options") or {})
        if missing := sorted(p for p in needed if Path(p).resolve() not in made and not Path(p).is_file()):
            raise ValidationFailed("the build needs datasets that are missing: " + ", ".join(missing))
        if (free := shutil.disk_usage(self.artifacts).free) < MIN_FREE_BYTES:
            raise ValidationFailed(f"{free / 1e9:.0f} GB of disk space are free, {MIN_FREE_BYTES / 1e9:.0f} are needed")

    def _check_real_options(self, options: dict[str, Any]) -> None:
        from strataocr.pipeline.ocr import pipeline_config_with
        from strataocr.recognition.word_counts import ACTIVE, WordCounts, counts_dir

        try:
            pipeline_config_with(options)
        except ValueError as exc:
            raise ValidationFailed(f"real_evaluation: {exc}") from exc
        if (name := options.get("word_counts")) and name != ACTIVE:
            WordCounts(counts_dir(self.artifacts, name))

    def worktree(self) -> None:
        if not self.src.exists():
            _git(self.repo, "worktree", "add", "--detach", str(self.src), self.commit)
        # Approved font binaries are gitignored (fetched + SHA-verified by `make fonts`): link them in one by one.
        # *.ttf is ignored, so the worktree stays clean; FontRegistry re-verifies every SHA-256 on load.
        fonts = self.src / "assets" / "fonts"
        fonts.mkdir(parents=True, exist_ok=True)
        for ttf in sorted((self.repo / "assets" / "fonts").glob("*.ttf")):
            link = fonts / ttf.name
            if not link.exists():
                link.symlink_to(ttf)
        head = _git(self.src, "rev-parse", "HEAD")
        status = _git(self.src, "status", "--porcelain", "--untracked-files=no")
        if head != self.commit or status:
            raise ValidationFailed("RC worktree is not a clean checkout of the RC commit. If its checkout broke off: "
                                   f"git worktree remove --force {self.src}, then start again (trainings are kept)")

    def dataset_dir(self, ds_id: str) -> Path:
        root = (
            Path(self.plan["datasets_root"]) if self.plan.get("datasets_root") else self.repo / "datasets" / "synthetic"
        )
        return root.resolve() / ds_id

    def datasets(self) -> None:
        for spec in self.plan["datasets"]:
            key = f"dataset:{spec['id']}"
            if self.done(key):
                continue
            cfg = yaml.safe_load((self.src / spec["base"]).read_text(encoding="utf-8"))
            cfg["dataset"]["id"] = spec["id"]
            cfg["dataset"]["version"] = spec["version"]
            cfg["dataset"]["name"] = f"{cfg['dataset']['name']} [{spec['id']} {spec['version']}]"
            cfg["output_dir"] = str(self.dataset_dir(spec["id"]))
            cfg.update(spec.get("overrides") or {})
            path = self.rc_dir / "configs" / "datasets" / f"{spec['id']}.yaml"
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(path, yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
            manifest = self.dataset_dir(spec["id"]) / "manifest.yaml"
            if _same_generator_config(manifest, cfg) and self._same_generator_code(manifest, cfg):
                # Identical resolved generator config already produced this dataset (byte-reproducible since r2):
                # validate it instead of regenerating.
                self.cli("dataset", "validate", str(manifest), log_name=f"validate-{spec['id']}")
            else:
                self.cli("synthetic", "generate", "--config", str(path), "--overwrite",
                         log_name=f"generate-{spec['id']}")
            self.mark(key, str(manifest))

    def _same_generator_code(self, manifest: Path, cfg: dict) -> bool:
        """The dataset must have been produced by the generator version of the RC commit (asked in the worktree)."""
        from strataocr.data.manifest import load_manifest

        module = {"pages": "pages", "crops": "crops"}.get(cfg.get("generator", "lines"), "lines")
        gen_id = self.run(["-c", f"from strataocr.synthetic.{module} import GENERATOR_ID; print(GENERATOR_ID)"],
                          f"generator-id-{module}").strip().splitlines()[-1]
        return load_manifest(manifest).origin.generator == gen_id

    def _rewrite(self, text: str) -> str:
        """Point training configs at the regenerated datasets (old output_dir -> new absolute dir)."""
        for spec in self.plan["datasets"]:
            old = yaml.safe_load((self.src / spec["base"]).read_text(encoding="utf-8"))["output_dir"].rstrip("/")
            text = text.replace(old + "/", str(self.dataset_dir(spec["id"])) + "/")
        # Datasets that are not regenerated (line datasets, real training words) live in the main checkout.
        import re

        return re.sub(r"(?<![\w/.-])datasets/(synthetic|real)/", lambda m: f"{self.repo / 'datasets' / m[1]}/", text)

    def _recipe(self, m: dict) -> dict:
        """The training config of a model with the plan's datasets and overrides."""
        cfg = yaml.safe_load(self._rewrite((self.src / m["base"]).read_text(encoding="utf-8")))
        for k, v in (m.get("overrides") or {}).items():
            sec, field = k.split(".", 1)
            cfg[sec][field] = v
        return cfg

    def _manifest(self, ev: dict) -> str:
        if "dataset" in ev:
            return str(self.dataset_dir(ev["dataset"]) / "manifest.yaml")
        return str((self.repo / ev["manifest"]).resolve())

    def train_models(self) -> None:
        for m in self.plan["models"]:
            key = f"model:{m['name']}"
            if self.done(key):
                continue
            cfg = self._recipe(m)
            cfg["experiment"]["name"] = f"{self.plan['name']}-{m['name']}"
            cfg["experiment"]["output_dir"] = str(self.rc_dir / "experiments")
            cfg["experiment"]["artifact_root"] = str(self.artifacts)
            cfg["experiment"]["smoke_test"] = bool(self.plan.get("smoke_test", False))
            path = self.rc_dir / "configs" / "models" / f"{m['name']}.yaml"
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(path, yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
            exp_dir = self.rc_dir / "experiments" / cfg["experiment"]["name"]
            tracking = self.artifacts / "tracking.sqlite"
            reused = completed_stage_artifact(exp_dir, tracking, cfg)
            resumed = None if reused is not None else resumable_run(exp_dir, tracking)
            if reused is not None:  # training finished earlier; a later step (e.g. evaluation) failed
                from strataocr.registry.checkpoint import read_provenance

                prov = read_provenance(reused)
                self.log(f"{m['name']}: reusing completed training {reused.name} (verified; same config)")
                # idempotent for the identical artifact; a different artifact under the same version fails loudly
                self.cli("models", "register", str(reused), log_name=f"register-{m['name']}")
                out = {"status": "completed", "artifact": str(reused),
                       "registered": f"{prov.model_family}@{prov.model_version} (reused)"}
            else:
                # A release rests on a check of the bytes themselves, not on "unchanged since then" (ADR-0048).
                args = ["--json", "train", "--config", str(path), "--full-validation"]
                if resumed is not None:  # an interrupted stage continues from its checkpoint instead of restarting
                    self.log(f"{m['name']}: resuming interrupted training from {resumed.name}")
                    args += ["--resume", str(resumed)]
                out = _last_json(self.cli(*args, log_name=f"train-{m['name']}", timeout=TRAIN_TIMEOUT_S,
                                          env={EXPECTED_COMMIT: self.commit}))
            if out.get("status") != "completed" or not out.get("artifact"):
                raise ValidationFailed(f"training {m['name']} did not complete: {out}")
            version = out["registered"].split("@", 1)[1].split(" ", 1)[0]
            family = out["registered"].split("@", 1)[0]
            reports = []
            for ev in m["evaluate"]:
                rep = _last_json(
                    self.cli(
                        "--json",
                        "evaluate",
                        "--model",
                        out["artifact"],
                        "--manifest",
                        self._manifest(ev),
                        "--split",
                        ev.get("split", "test"),
                        log_name=f"eval-{m['name']}-{Path(self._manifest(ev)).parent.name}",
                    )
                )
                reports.append(rep)
            self.cli("models", "card", version, log_name=f"card-{m['name']}")
            # exit 4 = parity failed: recorded (ONNX is an optional format), never silently deployed
            onnx = _last_json(self.cli("models", "export-onnx", version, log_name=f"onnx-{m['name']}", ok=(0, 4)))
            self.cli("models", "promote", version, "--to", "candidate", log_name=f"promote-{m['name']}")
            self.mark(
                key,
                {
                    "family": family,
                    "version": version,
                    "artifact": out["artifact"],
                    "onnx_parity": onnx.get("passed"),
                    "resumed_from": resumed.name if resumed is not None else None,
                    "reused_training": reused.name if reused is not None else None,
                    "evaluations": [
                        {"dataset": r.get("dataset", {}).get("id"), "split": r.get("split"), "file": None}
                        for r in reports
                    ],
                },
            )

    def compare_and_activate(self) -> None:
        if self.done("compare"):
            return
        from strataocr.registry.registry import ModelRegistry

        reg = ModelRegistry(self.artifacts)
        self._activate()  # a stop may have come between the last decision and its activation
        # Kept after every model, before it is activated: a decision cannot be made again once its model is active.
        decisions = self.state.setdefault("decisions", [])
        decided = {d["model"] for d in decisions}
        built = {m["name"]: self.state["steps"][f"model:{m['name']}"] for m in self.plan["models"]}
        for m in sorted(self.plan["models"], key=lambda m: built[m["name"]]["family"] in PARTNER_FAMILY_NAMES):
            if m["name"] in decided:
                continue
            rc = built[m["name"]]
            task = FAMILY_TASK[rc["family"]]
            path, higher = PRIMARY_METRIC[task]
            ev = m["evaluate"][0]
            manifest = self._manifest(ev)
            cur = reg.active(rc["family"])
            rc_rep = _last_json(
                self.cli(
                    "--json",
                    "evaluate",
                    "--model",
                    rc["artifact"],
                    "--manifest",
                    manifest,
                    "--split",
                    ev.get("split", "test"),
                    log_name=f"cmp-rc-{m['name']}",
                )
            )
            rc_val = _dig(rc_rep, path)
            cur_val = None
            if cur is not None and cur["version"] != rc["version"]:
                try:
                    cur_rep = _last_json(
                        self.cli(
                            "--json",
                            "evaluate",
                            "--model",
                            cur["artifact_dir"],
                            "--manifest",
                            manifest,
                            "--split",
                            ev.get("split", "test"),
                            log_name=f"cmp-active-{m['name']}",
                        )
                    )
                    cur_val = _dig(cur_rep, path)
                except ValidationFailed as exc:  # e.g. the split was used to train the active model
                    self.log(f"active {rc['family']} not comparable on this split: {exc.message}")
            better = cur_val is None or (rc_val >= cur_val if higher else rc_val <= cur_val)
            evidence = None  # informational (ADR-0023): paired statistics and collapse warnings; rule unchanged
            if cur is not None and cur_val is not None:
                try:
                    from strataocr.evaluation.compare import compare_artifacts

                    cmp = compare_artifacts(cur["artifact_dir"], rc["artifact"])
                    want = Path(manifest).parent.name
                    for c in cmp["comparisons"]:
                        if c["dataset"]["id"] and want.startswith(c["dataset"]["id"]) and c["primary"]:
                            pr = c["primary"]
                            evidence = {"change": pr["change"], "test": pr.get("test"),
                                        "ci95": (pr.get("paired") or {}).get("ci95"),
                                        "p_value": (pr.get("paired") or {}).get("p_value"),
                                        "warnings": c["warnings"]}
                except Exception as exc:  # noqa: BLE001 - evidence must never break a build
                    self.log(f"comparison evidence unavailable for {m['name']}: {type(exc).__name__}")
            rc_tr, rc_why = traceability(rc["artifact"])
            cur_tr, cur_why = traceability(cur["artifact_dir"]) if cur is not None else (False, "none active")
            first = _is_first_partner(rc["family"], cur)
            real_first = first or self.plan.get("replacement_rule") == "real_first"  # it decides, so it runs first
            real = self.real_check(m["name"], rc, cur) if real_first else None
            point = None if cur_val is None else (rc_val - cur_val)
            dec = replacement_decision(better, evidence, self.plan, m, higher=higher, active_traceable=cur_tr,
                                       rc_traceable=rc_tr, real_verdict=(real or {}).get("verdict"),
                                       point_change=point, first_partner=first)
            activate, blocked, collapses = dec["activate"], dec["blocked_by_collapse"], dec["collapses"]
            if not real_first and activate:
                real = self.real_check(m["name"], rc, cur)
            if real is not None and real.get("verdict") == "worse":
                activate = False
                dec = {**dec, "reason": dec["reason"] + "; blocked: significantly worse on real "
                       f"{real['split']} (CER {real['cer']['delta']:+.4f}, CI95 {real['cer']['ci95']})"}
            self.log(f"{m['name']}: {'activate' if activate else 'keep active'} ({dec['reason']})")
            if blocked:
                self.log(f"{m['name']}: not activated despite the aggregate rule: {'; '.join(collapses)}")
            decisions.append(
                {
                    "model": m["name"],
                    "family": rc["family"],
                    "metric": ".".join(path),
                    "higher_is_better": higher,
                    "rc_version": rc["version"],
                    "rc_value": rc_val,
                    "active_version": cur["version"] if cur else None,
                    "active_value": cur_val,
                    "activated": bool(activate),
                    "blocked_by_collapse": blocked,
                    "split": f"{Path(manifest).parent.name}:{ev.get('split', 'test')}",
                    "evidence": evidence,
                    "rule": dec["rule"],
                    "reason": dec["reason"],
                    "rc_provenance": rc_why,
                    "active_provenance": cur_why,
                    "real_evaluation": real,
                }
            )
            if activate:
                self.state["to_activate"] = rc["version"]
            self.save()
            self._activate()
        self.mark("compare", self.state.pop("decisions"))

    def _activate(self) -> None:
        """Activate the model that the last decision chose, if that is still to be done."""
        if version := self.state.get("to_activate"):
            self.cli("models", "activate", version, log_name=f"activate-{version}")
            del self.state["to_activate"]
            self.save()

    def real_check(self, name: str, rc: dict, cur: dict | None) -> dict | None:
        """Real-data non-regression check (ADR-0026): the served pipeline with the RC model swapped in vs the active
        pipeline on the plan's ``real_evaluation`` split (never a test split), paired over books. Detector, recognizer
        and partner recognizers only; None when not configured or not applicable. A first partner (none active yet) is
        compared with the pipeline without one."""
        spec = self.plan.get("real_evaluation")
        flags = {DET_FAMILY_NAME: "--detector", REC_FAMILY_NAME: "--recognizer"}
        partner = rc["family"] in PARTNER_FAMILY_NAMES
        if not spec or not (partner or (rc["family"] in flags and cur is not None)):
            return None
        if spec.get("split", "validation") == "test":
            raise ValidationFailed("real_evaluation must not use a test split (it drives a decision)")
        manifest = str((self.repo / spec["manifest"]).resolve())
        out = self.rc_dir / "reports" / "real"
        partners = self._partners_with(rc) if partner else []
        swap = ([x for ref in partners for x in ("--partner", ref)] if partner
                else [flags[rc["family"]], rc["artifact"]])
        options = spec.get("options") or {}  # settings both sides are read with, e.g. word counts that will be served
        settings = [x for k, v in options.items() for x in ("--set", f"{k}={json.dumps(v)}")]
        split = spec.get("split", "validation")
        reports = {}
        # A profile may leave out the second partner; with it named on one side, the other side must read with it too.
        now = self._partners_with() if partner else []
        both = [x for ref in now for x in ("--partner", ref)] if len(now) > 1 else []
        for arm, extra in (("active", both), ("rc", swap)):
            label = f"{name}-{arm}"
            self.cli("--json", "evaluate-pages", "--manifest", manifest, "--split", split, "--label", label,
                     "--out-dir", str(out), *settings, *extra, log_name=f"real-{name}-{arm}")
            found = sorted(out.glob(f"*-{split}-{label}.json"))
            if not found:
                raise ValidationFailed(f"real evaluation report for {label} not written")
            reports[arm] = json.loads(found[-1].read_text(encoding="utf-8"))
        if partner:
            self._require_partners(partners, reports["rc"], name)
        from strataocr.evaluation.pagetext_eval import compare_page_reports

        cmp = compare_page_reports(reports["active"], reports["rc"])
        o = cmp["groups"]["overall"]
        res = {"split": f"{cmp['dataset']}:{split}", "options": options, "books": o["books"], "cer": o["cer"],
               "word_recall": o["word_recall"], "verdict": o["verdict"],
               "per_language": {g: v["verdict"] for g, v in cmp["groups"].items() if g != "overall"}}
        atomic_write_json(out / f"compare-{name}.json", cmp)
        self.log(f"{name}: real {split} CER {o['cer']['delta']:+.4f} CI95 {o['cer']['ci95']} ({o['verdict']})")
        return res

    def _partners_with(self, *rcs: dict) -> list[str]:
        """The active partners (versions) with the artifacts of ``rcs`` in their families' places. Partners given to
        the pipeline or to evaluate-pages replace all active ones, so those that stay are named too."""
        from strataocr.registry.registry import ModelRegistry

        reg, new = ModelRegistry(self.artifacts), {rc["family"]: rc["artifact"] for rc in rcs}
        active = {f: reg.active(f) for f in PARTNER_FAMILY_NAMES if f not in new}
        refs = {f: new[f] if f in new else (active[f] or {}).get("version") for f in PARTNER_FAMILY_NAMES}
        return [ref for ref in refs.values() if ref]

    def _require_partners(self, refs: list[str], report: dict, name: str) -> None:
        """Refuse a page report that was not read with exactly the partners ``refs`` (versions or artifacts). The
        evaluation runs the code of the release candidate, and older code takes one ``--partner``: of several it
        silently uses the last."""
        from strataocr.registry.checkpoint import read_provenance
        from strataocr.registry.registry import ModelRegistry

        reg = ModelRegistry(self.artifacts)
        wanted = sorted(read_provenance(ref).checkpoint_sha256 if Path(ref).is_dir()
                        else reg.find_version(ref)["checkpoint_sha256"] for ref in refs)
        used = sorted(m["checkpoint_sha256"] for key, m in report.get("models", {}).items()
                      if key.startswith("recognizer_partner"))
        if used != wanted:
            raise ValidationFailed(f"the real evaluation of {name} did not read with the requested partners: "
                                   f"requested {[s[:12] for s in wanted]}, used {[s[:12] for s in used]}; the code of "
                                   "this release candidate may take only one partner")

    def pipeline_eval(self) -> None:
        if self.done("pipeline"):
            return
        pe = self.plan["pipeline_evaluation"]
        refs = {m["name"]: self.state["steps"][f"model:{m['name']}"]["version"] for m in self.plan["models"]}
        built = [self.state["steps"][f"model:{m['name']}"] for m in self.plan["models"]]
        new = [{**rc, "artifact": rc["version"]} for rc in built if rc["family"] in PARTNER_FAMILY_NAMES]
        partners = self._partners_with(*new) if new else None  # None: all active ones
        out_dir = self.rc_dir / "reports"
        script = f"""
import json
from pathlib import Path
from strataocr.pipeline.ocr import OCRPipeline
from strataocr.pipeline.profiles import DEFAULT_PROFILE, profile_config
from strataocr.evaluation.e2e_eval import evaluate_end_to_end
from strataocr.evaluation.fields_eval import evaluate_fields
from strataocr.tables.evaluate import evaluate_tables_end_to_end, evaluate_table_structure
from strataocr.evaluation.benchmark import run_benchmark
art = {str(self.artifacts)!r}
out = Path({str(out_dir)!r}); out.mkdir(parents=True, exist_ok=True)
p = OCRPipeline.from_registry(art, recognizer_ref={refs.get("recognizer")!r}, detector_ref={refs.get("detector")!r},
                              layout_ref={refs.get("layout")!r}, partner_ref={partners!r},
                              table_ref={refs.get("table")!r}, config=profile_config(DEFAULT_PROFILE))
lay = {str(self.dataset_dir(pe["layout_dataset"]) / "manifest.yaml")!r}
pages = {str(self.dataset_dir(pe["pages_dataset"]) / "manifest.yaml")!r}
tables = {str(self.dataset_dir(pe["tables_dataset"]) / "manifest.yaml")!r}
res = {{}}
res["e2e_layout_test"] = evaluate_end_to_end(p, lay, "test", out_file=out / "e2e-layout-test.json")["metrics"]
res["e2e_pages_en_test"] = evaluate_end_to_end(p, pages, "test", languages={{"en"}},
                                               out_file=out / "e2e-pages-en-test.json")["metrics"]
t = evaluate_tables_end_to_end(p, lay, "test"); json.dump(t, open(out / "tables-e2e-layout-test.json", "w"), indent=2)
res["tables_e2e_layout_test"] = t
ts = evaluate_table_structure(tables, "test", structure_fn=p.table_model.recognize_hybrid if p.table_model else None)
json.dump(ts, open(out / "tables-structure-test.json", "w"), indent=2)
res["tables_structure_test"] = {{k: v for k, v in ts.items() if not isinstance(v, (list, dict))}}
f = evaluate_fields(p, lay, "test", out_file=out / "fields-layout-test.json")
res["fields_layout_test"] = {{k: f[k] for k in ("precision", "recall", "f_score", "key_recall")}}
b = run_benchmark(p, lay, "test", max_pages=30, artifacts=art, out_file=out / "benchmark.json")
res["benchmark"] = {{"pages_per_second": b["throughput"]["pages_per_second"], "latency_ms": b["latency_ms"],
                    "peak_rss_gb": b["resources"]["peak_rss_gb"], "load": b["machine_load_avg_1m_at_end"]}}
print(json.dumps(res))
"""
        res = json.loads(self.run(["-c", script], "pipeline-eval").strip().splitlines()[-1])
        self.mark("pipeline", res)

    def gates(self) -> None:
        out = self.rc_dir / "reports" / "release-gates.json"
        # exit 5 = "not production ready" — an expected outcome to record, not a build failure
        args = ["release", "check", "--output", str(out)] + (
            ["--run-tests"] if self.plan.get("run_tests", True) else []
        )
        self.cli(*args, log_name="release-check", timeout=7200, ok=(0, 5))
        rep = json.loads(out.read_text(encoding="utf-8"))
        self.mark("gates", {"production_ready": rep["production_ready"], "summary": rep["summary"]})

    def report(self) -> Path:
        s = self.state["steps"]
        lines = [
            f"# Release candidate {self.plan['name']} @ `{self.commit[:12]}`",
            "",
            f"Built {self.state['started_at']} → {datetime.now(UTC).isoformat(timespec='seconds')}. "
            "The comparison table, the pipeline numbers and the benchmark are on generated pages and say nothing about "
            "real documents; only the real validation under each decision does.",
            "",
            "## Models",
            "| model | version | ONNX parity |",
            "|---|---|---|",
        ]
        for m in self.plan["models"]:
            r = s[f"model:{m['name']}"]
            lines.append(f"| {m['name']} | `{r['version']}` | {r['onnx_parity']} |")
        lines += [
            "",
            "## Comparison with the previously active model (same held-out split)",
            "| model | metric | RC | previous | activated | paired evidence (ADR-0023) |",
            "|---|---|---|---|---|---|",
        ]
        for d in s.get("compare", []):
            ev = d.get("evidence") or {}
            ci = ev.get("ci95")
            evtxt = "n/a"
            if ev:
                ci_txt = f", 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}], p={ev.get('p_value')}" if ci else ""
                evtxt = f"{ev.get('change')}{ci_txt}" + "".join(f"; {w}" for w in ev.get("warnings", []) if "hide" in w)
            lines.append(
                f"| {d['model']} | {d['metric']} ({'higher' if d['higher_is_better'] else 'lower'} better, "
                f"{d['split']}) | {d['rc_value']} | {d['active_value']} | {d['activated']} | {evtxt} |"
            )
        lines += ["", "## Decisions"]
        for d in s.get("compare", []):
            lines.append(f"- **{d['model']}** {'activated' if d['activated'] else 'not activated'}: "
                         f"{d.get('reason', 'no reason recorded')}")
            if real := d.get("real_evaluation"):
                ci = real["cer"]["ci95"]
                lines.append(f"  - real validation ({real['split']}, {real['books']} books, options "
                             f"{real.get('options') or 'none'}): CER {real['cer']['delta']:+.4f} "
                             f"[{ci[0]:+.4f}, {ci[1]:+.4f}], {real['verdict']}")
        lines += [
            "",
            "## Pipeline",
            "```json",
            json.dumps(s.get("pipeline", {}), indent=2),
            "```",
            "",
            "## Release gates",
            "```json",
            json.dumps(s.get("gates", {}), indent=2),
            "```",
        ]
        path = self.rc_dir / "report.md"
        atomic_write_text(path, "\n".join(lines) + "\n")
        return path

    def build(self) -> Path:
        validate_replacement_settings(self.plan)  # fail before hours of training, not at the comparison step
        for name in LATER_MODULES:
            import_module(f"strataocr.{name}")
        self.preflight()
        self.worktree()
        self.check_inputs()
        self.datasets()
        self.train_models()
        self.compare_and_activate()
        self.pipeline_eval()
        self.gates()
        path = self.report()
        self.state["finished_at"] = datetime.now(UTC).isoformat()
        self.save()
        self.log(f"RC report: {path}")
        return path
