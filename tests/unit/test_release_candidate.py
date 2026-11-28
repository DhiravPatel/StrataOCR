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
    plan.write_text(yaml.safe_dump({"name": "t", "datasets_root": str(tmp_path / "ds"),
                                    "datasets": [{"base": "configs/base.yaml", "id": "new-pages", "version": "0.2.0"}],
                                    "models": []}))
    b = RCBuild(tmp_path / "repo", plan, tmp_path / "art")
    b.rc_dir = tmp_path / "rc"
    (b.rc_dir).mkdir()
    (b.rc_dir / "src").symlink_to(src)
    text = ("train_manifest: datasets/synthetic/old-pages/manifest.yaml\n"
            "extra: datasets/synthetic/lines/manifest.yaml\n"
            "absolute: /x/datasets/synthetic/keep/manifest.yaml\n")
    out = b._rewrite(text)
    assert f"train_manifest: {tmp_path / 'ds' / 'new-pages'}/manifest.yaml" in out
    assert f"extra: {(tmp_path / 'repo').resolve()}/datasets/synthetic/lines/manifest.yaml" in out
    assert "absolute: /x/datasets/synthetic/keep/manifest.yaml" in out  # already absolute: untouched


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

    loaders = {"detection": load_detection_config, "layout": load_layout_config, "table": load_table_config,
               "classification": load_classification_config, "recognition": load_train_config}
    p = yaml.safe_load(plan.read_text(encoding="utf-8"))
    ids = {d["id"] for d in p["datasets"]}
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
            assert ev.get("dataset") in ids or Path(ev["manifest"]).is_file(), ev
    for key in ("layout_dataset", "pages_dataset", "tables_dataset"):
        assert p["pipeline_evaluation"][key] in ids


def test_activation_requires_the_aggregate_rule_and_no_significant_collapse():
    from strataocr.release.candidate import activation_decision

    collapse = {"warnings": ["synthetic data: ...", "per_class page_number: f_score 0.96 -> 0.00 (significantly worse, "
                             "n=27); the aggregate metric can hide this"]}
    assert activation_decision(True, None, {}) == (True, False, [])
    assert activation_decision(False, None, {}) == (False, False, [])
    act, blocked, why = activation_decision(True, collapse, {})
    assert (act, blocked) == (False, True) and "page_number" in why[0]
    assert activation_decision(True, collapse, {"block_on_collapse": False})[:2] == (True, False)
    assert activation_decision(True, None, {"activate_if_better": False})[0] is False
