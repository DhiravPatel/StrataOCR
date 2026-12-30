import json

import pytest
import yaml

from strataocr.core.errors import ValidationFailed
from strataocr.release.candidate import RCBuild, _last_json


def test_last_json_skips_progress_lines():
    out = 'step 1/3 loss 2.0\n[val] step 3 CER 0.5\n{\n  "status": "completed",\n  "steps": 3\n}\n'
    assert _last_json(out) == {"status": "completed", "steps": 3}
    assert _last_json('noise\n[{"a": 1}]') == [{"a": 1}]
    with pytest.raises(ValidationFailed):
        _last_json("only progress lines\nno json here")


def test_rewrite_points_regenerated_and_shared_datasets_to_absolute_paths(tmp_path):
    src = tmp_path / "src"
    (src / "configs").mkdir(parents=True)
    (src / "configs" / "base.yaml").write_text(yaml.safe_dump({"output_dir": "datasets/synthetic/old-pages"}))
    plan = tmp_path / "plan.yaml"
    plan.write_text(
        yaml.safe_dump(
            {
                "name": "t",
                "datasets_root": str(tmp_path / "ds"),
                "datasets": [{"base": "configs/base.yaml", "id": "new-pages", "version": "0.2.0"}],
                "models": [],
            }
        )
    )
    b = RCBuild(tmp_path / "repo", plan, tmp_path / "art")
    b.rc_dir = tmp_path / "rc"
    (b.rc_dir).mkdir()
    (b.rc_dir / "src").symlink_to(src)
    text = (
        "train_manifest: datasets/synthetic/old-pages/manifest.yaml\n"
        "extra: datasets/synthetic/lines/manifest.yaml\n"
        "absolute: /x/datasets/synthetic/keep/manifest.yaml\n"
        "real: datasets/real/words/manifest.yaml\n"
    )
    out = b._rewrite(text)
    assert f"train_manifest: {tmp_path / 'ds' / 'new-pages'}/manifest.yaml" in out
    assert f"extra: {(tmp_path / 'repo').resolve()}/datasets/synthetic/lines/manifest.yaml" in out
    assert "absolute: /x/datasets/synthetic/keep/manifest.yaml" in out  # already absolute: untouched
    assert f"real: {(tmp_path / 'repo').resolve()}/datasets/real/words/manifest.yaml" in out


@pytest.mark.parametrize("plan", sorted(__import__("pathlib").Path("configs/release").glob("*.yaml")), ids=str)
def test_committed_release_plans_reference_known_configs_datasets_and_tasks(plan, tmp_path):
    """A typo in a plan must fail here, not hours into an RC build."""
    from pathlib import Path

    from strataocr.release.candidate import FAMILY_TASK, PRIMARY_METRIC
    from strataocr.training.classification import load_classification_config
    from strataocr.training.config import load_train_config
    from strataocr.training.detection import load_detection_config
    from strataocr.training.layout import load_layout_config
    from strataocr.training.tables import load_table_config

    loaders = {
        "detection": load_detection_config,
        "layout": load_layout_config,
        "table": load_table_config,
        "classification": load_classification_config,
        "recognition": load_train_config,
    }
    p = yaml.safe_load(plan.read_text(encoding="utf-8"))
    ids = {d["id"] for d in p["datasets"]}
    # Datasets are gitignored, so a clean RC worktree or a fresh clone has none: a manifest the plan does not
    # regenerate must be reproducible from a committed generator config (its output_dir), not merely present here.
    generated = {
        str(Path((yaml.safe_load(c.read_text(encoding="utf-8")) or {}).get("output_dir", "")).as_posix()).rstrip("/")
        for c in Path("configs/synthetic").glob("*.yaml")
    }
    for d in p["datasets"]:
        assert Path(d["base"]).is_file(), d
    for m in p["models"]:
        base = Path(m["base"])
        task = (yaml.safe_load(base.read_text(encoding="utf-8")) or {}).get("task", "recognition")
        cfg = loaders[task](base)
        assert FAMILY_TASK[cfg.model.family] == task and task in PRIMARY_METRIC
        if m.get("overrides"):  # apply exactly like RCBuild.train_models, then validate the resulting config
            raw = yaml.safe_load(base.read_text(encoding="utf-8"))
            for k, v in m["overrides"].items():
                sec, field = k.split(".", 1)
                assert sec in raw, f"{plan.name}:{m['name']}: override section {sec!r} not in {base}"
                raw[sec][field] = v
            tmp = tmp_path / f"{m['name']}.yaml"
            tmp.write_text(yaml.safe_dump(raw), encoding="utf-8")
            over = loaders[task](tmp)  # extra="forbid": a misspelled field fails here
            for k, v in m["overrides"].items():
                sec, field = k.split(".", 1)
                assert getattr(getattr(over, sec), field) == v, k
        for ev in m["evaluate"]:
            assert ev.get("dataset") in ids or Path(ev["manifest"]).parent.as_posix() in generated, ev
    for key in ("layout_dataset", "pages_dataset", "tables_dataset"):
        assert p["pipeline_evaluation"][key] in ids


def test_activation_requires_the_aggregate_rule_and_no_significant_collapse():
    from strataocr.release.candidate import activation_decision

    collapse = {
        "warnings": [
            "synthetic data: ...",
            "per_class page_number: f_score 0.96 -> 0.00 (significantly worse, "
            "n=27); the aggregate metric can hide this",
        ]
    }
    assert activation_decision(True, None, {}) == (True, False, [])
    assert activation_decision(False, None, {}) == (False, False, [])
    act, blocked, why = activation_decision(True, collapse, {})
    assert (act, blocked) == (False, True) and "page_number" in why[0]
    assert activation_decision(True, collapse, {"block_on_collapse": False})[:2] == (True, False)
    assert activation_decision(True, None, {"activate_if_better": False})[0] is False


def test_prefer_traceable_rule_replaces_only_untraceable_models_within_margin():
    from strataocr.release.candidate import replacement_decision, validate_replacement_settings

    plan = {"replacement_rule": "prefer_traceable"}
    det = {"name": "detector", "non_inferiority_margin": 0.01}
    ev = {"test": "paired_bootstrap", "ci95": [-0.00692, 0.002643], "warnings": ["synthetic data: ..."]}

    def dec(better=False, evidence=ev, model=det, higher=True, active_tr=False, rc_tr=True, p=plan):
        return replacement_decision(better, evidence, p, model, higher=higher, active_traceable=active_tr,
                                    rc_traceable=rc_tr)

    assert dec()["activate"] is True  # RC2 detector vs the untraceable smoke detector
    assert dec(active_tr=True)["activate"] is False  # never replaces a traceable model with a worse one
    assert dec(rc_tr=False)["activate"] is False
    assert dec(model={"name": "detector"})["activate"] is False  # no margin -> closed
    assert dec(evidence={"test": "unpaired_normal_approx", "ci95": None})["activate"] is False
    assert dec(model={"name": "d", "non_inferiority_margin": 0.005})["activate"] is False  # -0.0069 < -0.005
    assert dec(p={"replacement_rule": "strict"})["activate"] is False
    # lower-is-better metrics use the upper bound: CER +0.0066 worst case
    cer = {"test": "paired_bootstrap", "ci95": [-7.3e-05, 0.006619], "warnings": []}
    assert dec(evidence=cer, higher=False, model={"non_inferiority_margin": 0.01})["activate"] is True
    assert dec(evidence=cer, higher=False, model={"non_inferiority_margin": 0.005})["activate"] is False
    # a collapse blocks the non-inferiority path too
    col = ev | {"warnings": ["per_class x: 0.9 -> 0.0 (significantly worse); the aggregate metric can hide this"]}
    d = dec(evidence=col)
    assert d["activate"] is False and d["blocked_by_collapse"] is True
    # plan validation
    validate_replacement_settings({"replacement_rule": "prefer_traceable", "models": [det]})
    for bad in ({"replacement_rule": "lenient"}, {"models": [{"name": "x", "non_inferiority_margin": 0.5}]},
                {"models": [{"name": "x", "non_inferiority_margin": True}]}):
        with pytest.raises(ValidationFailed):
            validate_replacement_settings(bad)


def test_real_first_rule_lets_real_validation_decide_within_the_synthetic_margin():
    """ADR-0044: a recognizer trained on real words reads real pages better and generated words slightly worse."""
    from strataocr.release.candidate import replacement_decision

    plan = {"replacement_rule": "real_first"}
    rec = {"name": "recognizer", "non_inferiority_margin": 0.01}

    def dec(verdict, better=False, point=0.0031, model=rec, active_tr=True, evidence=None):
        return replacement_decision(better, evidence, plan, model, higher=False, active_traceable=active_tr,
                                    rc_traceable=True, real_verdict=verdict, point_change=point)

    assert dec("better")["activate"] is True  # RC11: synthetic CER +0.0031, real significantly better
    assert dec("better", point=0.02)["activate"] is False  # too much worse on generated words
    assert dec("better", model={"name": "recognizer"})["activate"] is False  # no margin -> closed
    paired = {"test": "paired_bootstrap", "ci95": [0.001, 0.012], "warnings": []}
    assert dec("better", evidence=paired)["activate"] is False  # paired worst case +0.012 beats the point change
    assert dec("worse", better=True)["activate"] is False  # real regression always blocks
    assert dec("within_noise")["activate"] is False  # falls back to prefer_traceable: traceable active stays
    assert dec("within_noise", better=True)["activate"] is True
    assert dec(None, active_tr=False, evidence=paired | {"ci95": [-0.001, 0.004]})["activate"] is True
    col = {"test": "paired_bootstrap", "ci95": [-0.01, 0.0],
           "warnings": ["per_language x: 0.1 -> 0.6 (significantly worse); the aggregate metric can hide this"]}
    assert dec("better", better=True, evidence=col)["activate"] is False  # a collapse still blocks


def test_interrupted_training_stage_is_resumed_not_restarted(tmp_path):
    """RC builds take hours: an interrupted stage continues from its checkpoint (tracker status decides)."""
    import os
    import sqlite3

    from strataocr.release.candidate import resumable_run

    exp = tmp_path / "experiments" / "rc9-detector"

    def run(name, mtime, ckpt=True):
        d = exp / name
        (d / "checkpoints").mkdir(parents=True)
        if ckpt:
            (d / "checkpoints" / "last.pt").write_bytes(b"x")
        os.utime(d, (mtime, mtime))
        return d

    db = tmp_path / "tracking.sqlite"
    assert resumable_run(exp, db) is None  # nothing trained yet
    old, mid = run("rc9-detector-1", 100), run("rc9-detector-2", 200)
    run("rc9-detector-3", 300, ckpt=False)  # crashed before any checkpoint: cannot be resumed
    assert resumable_run(exp, db) == mid  # no tracker DB: newest run with resume state
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE runs (run_id TEXT PRIMARY KEY, status TEXT NOT NULL)")
        c.executemany(
            "INSERT INTO runs VALUES (?, ?)", [("rc9-detector-1", "interrupted"), ("rc9-detector-2", "completed")]
        )
    assert resumable_run(exp, db) == old  # a completed run is never resumed
    with sqlite3.connect(db) as c:
        c.execute("UPDATE runs SET status='completed' WHERE run_id='rc9-detector-1'")
    assert resumable_run(exp, db) is None


def test_completed_training_is_reused_only_when_verified_and_config_matches(tmp_path, tiny_models):
    """A stage whose training completed but whose evaluation failed must not retrain (hours) - unless the recipe
    changed or the artifact does not verify."""
    import json
    import shutil
    import sqlite3

    from strataocr.registry.checkpoint import read_provenance
    from strataocr.release.candidate import _is_subset, completed_stage_artifact

    art = tiny_models["det"].artifact_dir
    cfg = read_provenance(art).training_config
    want = {"experiment": {"name": cfg["experiment"]["name"]}, "data": {"batch_size": cfg["data"]["batch_size"]}}
    assert _is_subset(want, cfg) and not _is_subset({"data": {"batch_size": 999}}, cfg)
    assert _is_subset({"a": [1, {"b": 2}]}, {"a": [1, {"b": 2, "c": 3}], "x": 0})
    exp = tmp_path / "experiments" / "rc9-detector"
    (exp / "rc9-detector-1").mkdir(parents=True)
    db = tmp_path / "tracking.sqlite"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE runs (run_id TEXT, status TEXT, summary_json TEXT, updated_at REAL)")
        c.execute(
            "INSERT INTO runs VALUES ('rc9-detector-1', 'completed', ?, 1.0)", (json.dumps({"artifact": str(art)}),)
        )
    assert completed_stage_artifact(exp, db, want) == art
    assert completed_stage_artifact(exp, db, {"data": {"batch_size": 999}}) is None  # recipe changed: retrain
    broken = tmp_path / "broken"
    shutil.copytree(art, broken)
    (broken / "model.safetensors").write_bytes(b"tampered")
    with sqlite3.connect(db) as c:
        c.execute("UPDATE runs SET summary_json=?", (json.dumps({"artifact": str(broken)}),))
    assert completed_stage_artifact(exp, db, want) is None  # does not verify: never reused


def test_real_evaluation_setting_never_uses_a_test_split():
    from strataocr.release.candidate import validate_replacement_settings

    validate_replacement_settings({"real_evaluation": {"manifest": "m.yaml"}, "models": []})  # validation default
    for bad in ({"manifest": "m.yaml", "split": "test"}, {"split": "validation"}, "m.yaml"):
        with pytest.raises(ValidationFailed):
            validate_replacement_settings({"real_evaluation": bad, "models": []})


@pytest.mark.parametrize("resumed", [False, True])
def test_release_trainings_validate_their_data_in_full(tmp_path, resumed):
    """Plain trainings may reuse a passed check of unchanged files (ADR-0048); a release must not."""
    from strataocr.cli.main import build_parser

    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump({"name": "rc0", "datasets": [], "models": [
        {"name": "rec", "base": "base.yaml", "evaluate": []}]}))
    rc = RCBuild(tmp_path, plan, tmp_path / "art")
    rc.rc_dir = tmp_path / "rc"
    rc.src.mkdir(parents=True)
    (rc.src / "base.yaml").write_text(yaml.safe_dump({"experiment": {"name": "x"}}))
    if resumed:
        last = rc.rc_dir / "experiments" / "rc0-rec" / "run-1" / "checkpoints" / "last.pt"
        last.parent.mkdir(parents=True)
        last.write_bytes(b"x")
    calls = []

    def cli(*args, **kwargs):
        calls.append(args)
        return json.dumps({"status": "interrupted"})

    rc.cli = cli
    with pytest.raises(ValidationFailed, match="did not complete"):
        rc.train_models()
    args = build_parser().parse_args(list(calls[0]))
    assert args.full_validation and bool(args.resume) is resumed


def test_a_new_partner_is_judged_beside_the_other_active_partner(monkeypatch, tmp_path):
    """Naming one partner replaces every active one, so the one that stays must be named too."""
    from types import SimpleNamespace

    from strataocr.registry import registry

    first, second = "strataocr-recognition-partner", "strataocr-recognition-partner-2"
    active, ran = {}, []
    monkeypatch.setattr(registry, "ModelRegistry", lambda root: SimpleNamespace(
        active=active.get, find_version=lambda version: {"checkpoint_sha256": f"sha of {version}"}))
    build = RCBuild.__new__(RCBuild)
    build.artifacts, build.rc_dir, build.repo, build.state = "unused", tmp_path, tmp_path, {"steps": {}}
    assert build._partners_with({"family": first, "artifact": "new"}) == ["new"]
    active.update({first: {"version": "a"}, second: {"version": "b"}})
    assert build._partners_with({"family": first, "artifact": "new"}) == ["new", "b"]
    assert build._partners_with({"family": second, "artifact": "new"}) == ["a", "new"]
    both = {"family": first, "artifact": "x"}, {"family": second, "artifact": "y"}
    assert build._partners_with(*both) == ["x", "y"]

    # the comparison on real pages
    build.plan = {"real_evaluation": {"manifest": "m.yaml"}}
    build.cli = lambda *args, log_name: ran.append(args)
    (tmp_path / "reports/real").mkdir(parents=True)
    models = {"recognizer_partner": {"checkpoint_sha256": "sha of new"},
              "recognizer_partner_2": {"checkpoint_sha256": "sha of a"}}  # their order does not matter
    for arm in ("active", "rc"):
        (tmp_path / f"reports/real/x-validation-p-{arm}.json").write_text(json.dumps({"models": models}), "utf-8")
    with pytest.raises(KeyError):  # reports without pages cannot be compared
        build.real_check("p", {"family": second, "artifact": "new"}, None)
    assert ran[0][-4:] == ("--partner", "a", "--partner", "b")  # a profile may use fewer partners than are active
    assert ran[1][-4:] == ("--partner", "a", "--partner", "new")

    # the evaluation of the finished candidate
    build.plan = {"models": [{"name": "partner"}], "pipeline_evaluation": dict.fromkeys(
        ("layout_dataset", "pages_dataset", "tables_dataset"), "d")}
    build.dataset_dir = lambda name: tmp_path / name
    build.run = lambda args, log_name: ran.append(args[1]) or "{}"
    build.mark = lambda *_: None
    for family, version, expected in ((first, "new", "['new', 'b']"), ("strataocr-layout-seg", "l", "None")):
        build.state["steps"] = {"model:partner": {"family": family, "version": version, "artifact": "dir"}}
        build.pipeline_eval()
        assert f"partner_ref={expected}" in ran[-1]


@pytest.mark.parametrize("used", [["new"], ["b"], ["new", "b", "b"], ["old", "b"], []])
def test_a_verdict_about_other_partners_than_the_requested_ones_is_refused(monkeypatch, tmp_path, used):
    """The evaluation runs the candidate's own code. Older code takes one --partner and silently uses the last."""
    from types import SimpleNamespace

    from strataocr.evaluation import pagetext_eval
    from strataocr.registry import checkpoint, registry

    first, second = "strataocr-recognition-partner", "strataocr-recognition-partner-2"
    active = {first: {"version": "old"}, second: {"version": "b"}}
    monkeypatch.setattr(registry, "ModelRegistry", lambda root: SimpleNamespace(
        active=active.get, find_version=lambda version: {"checkpoint_sha256": version}))
    monkeypatch.setattr(checkpoint, "read_provenance", lambda d: SimpleNamespace(checkpoint_sha256=d.split("/")[-1]))
    group = {"books": 1, "cer": {"delta": -0.1, "ci95": [-0.2, -0.1]}, "word_recall": {}, "verdict": "better"}
    monkeypatch.setattr(pagetext_eval, "compare_page_reports",
                        lambda a, b: {"dataset": "d", "groups": {"overall": group}})
    artifact = tmp_path / "new"
    artifact.mkdir()
    build = RCBuild.__new__(RCBuild)
    build.artifacts, build.rc_dir, build.repo, build.log = "unused", tmp_path, tmp_path, lambda _: None
    build.plan = {"real_evaluation": {"manifest": "m.yaml"}}
    read_by = {"real-p-active": ["old", "b"], "real-p-rc": used}

    def cli(*args, log_name):
        names = ["recognizer_partner", *(f"recognizer_partner_{n}" for n in range(2, 9))]
        report = {"models": {"recognizer": {"checkpoint_sha256": "r"}} | {
            name: {"checkpoint_sha256": sha} for name, sha in zip(names, read_by[log_name], strict=False)}}
        path = tmp_path / f"reports/real/x-validation-{log_name.removeprefix('real-')}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report), encoding="utf-8")

    build.cli = cli
    rc = {"family": first, "artifact": str(artifact)}
    with pytest.raises(ValidationFailed, match="requested partners"):
        build.real_check("p", rc, active[first])
    read_by["real-p-rc"] = ["b", "new"]
    assert build.real_check("p", rc, active[first])["verdict"] == "better"


@pytest.mark.parametrize("verdict", ["better", "within_noise", "worse", None])
@pytest.mark.parametrize("rule", ["strict", "prefer_traceable", "real_first"])
@pytest.mark.parametrize("family", ["strataocr-recognition-partner", "strataocr-recognition-partner-2",
                                    "strataocr-doc-classifier"])
def test_a_first_partner_needs_a_proven_gain_on_real_pages(monkeypatch, tmp_path, family, rule, verdict):
    """The pipeline works without it and every page takes longer with it. Other first models have nothing to beat."""
    from types import SimpleNamespace

    from strataocr.registry import registry
    from strataocr.release.candidate import redecide

    partner, activated = "partner" in family, []
    if not partner:
        verdict = None  # no page evaluation for the other models
    real = verdict and {"verdict": verdict, "split": "d:validation", "cer": {"delta": 0.0, "ci95": [0.0, 0.0]}}
    monkeypatch.setattr(RCBuild, "real_check", lambda *_: real)  # None: no real evaluation in the plan
    monkeypatch.setattr(registry, "ModelRegistry", lambda root: SimpleNamespace(
        active=lambda family: None, get=lambda *_: {"artifact_dir": str(tmp_path)},
        activate=lambda family, version, actor: activated.append(version)))
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump({"name": "rc0", "replacement_rule": rule, "models": [
        {"name": "m", "evaluate": [{"manifest": "m.yaml"}], "non_inferiority_margin": 0.01}]}))
    build = RCBuild(tmp_path, plan, tmp_path)
    build.rc_dir, build.state = tmp_path, {"steps": {"model:m": {"family": family, "version": "v", "artifact": "a"}}}

    def cli(*args, log_name):
        if args[:2] == ("models", "activate"):
            activated.append(args[2])
        return json.dumps({"metrics": {"accuracy": 0.9, "strict": {"overall": {"cer": 0.04}}}})

    build.cli = cli
    build.compare_and_activate()
    expected = ["v"] if verdict == "better" or not partner else []
    assert activated == expected and build.state["steps"]["compare"][0]["activated"] is bool(expected)
    activated.clear()
    [row] = redecide(tmp_path, tmp_path, apply=True)  # the same from the recorded comparison
    assert activated == expected and row["applied"] is bool(expected), row
