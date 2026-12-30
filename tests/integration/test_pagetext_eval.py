"""Page-level end-to-end evaluation on page-text datasets, and the gates that read it (ADR-0026)."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from strataocr.core.errors import LicenseRejected, ValidationFailed
from strataocr.data.wikisource import ImportReport, write_dataset


def _rec(root, lang, cluster, rid, text):
    seed = int(hashlib.sha256(rid.encode()).hexdigest()[:8], 16)
    arr = np.full((300, 420), 245, np.uint8)
    arr[100:130, 40:380] = (np.random.default_rng(seed).random((30, 340)) * 80).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    data = buf.getvalue()
    rel = f"images/{lang}/{rid}.png"
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_bytes(data)
    return {"id": rid, "image": rel, "sha256": hashlib.sha256(data).hexdigest(), "width": 420, "height": 300,
            "language": lang, "lines": [text], "meta": {"cluster": cluster, "scan_license": "public domain"}}


@pytest.fixture()
def artifacts(tiny_models, tmp_path):
    """A private copy: these tests write evaluations/e2e reports, which must not leak into the shared fixture."""
    import shutil
    import sqlite3

    art = tmp_path / "artifacts"
    shutil.copytree(tiny_models["artifacts"], art)
    with sqlite3.connect(art / "registry.sqlite") as c:
        c.execute("UPDATE model_versions SET artifact_dir = replace(artifact_dir, ?, ?)",
                  (str(tiny_models["artifacts"].resolve()), str(art.resolve())))
    return art


@pytest.fixture()
def pagetext(tmp_path):
    root = tmp_path / "ds"
    recs = {"validation": [_rec(root, "en", "en:v", "v1", "hello world")],
            "test": [_rec(root, "en", f"en:b{i}", f"t{i}", "hello world again") for i in range(3)]}
    return write_dataset(root, recs, [ImportReport("en")], "strata-real-unit", "0.1.0")


def test_evaluate_pages_writes_reports_for_both_models(artifacts, pagetext, tmp_path):
    from strataocr.evaluation.pagetext_eval import evaluate_pages
    from strataocr.registry.registry import ModelRegistry

    rep = evaluate_pages(pagetext, "test", artifacts=artifacts, device="cpu",
                         out_dir=tmp_path / "reports")
    o = rep["metrics"]["overall"]
    assert rep["task"] == "e2e_page" and rep["dataset"]["origin"] == "public" and rep["split"] == "test"
    assert o["pages"] == 3 and o["clusters"] == 3 and o["cer"] is not None and 0 <= o["word_recall"] <= 1
    en = rep["metrics"]["by_language"]["en"]
    assert en["comparable"] is False and len(en["cer_ci95"]) == 2  # 3 books < 10
    assert (tmp_path / "reports" / "strata-real-unit-0.1.0-test.json").is_file()
    reg = ModelRegistry(artifacts)
    for fam in ("strataocr-detection-seg", "strataocr-recognition-ctc"):
        e2e = Path(reg.active(fam)["artifact_dir"]) / "evaluations/e2e/strata-real-unit-0.1.0-test.json"
        assert json.loads(e2e.read_text())["models"]

    # gates: M5 now sees real held-out evidence for these models; P8 still fails (3 books < 10)
    from strataocr.release.gates import language_evidence

    claimed, ok, thin = language_evidence(reg)
    assert "en" in thin and "en" not in ok


def test_line_separators_in_the_credits_do_not_end_a_row(artifacts, tmp_path):
    """JSON may hold U+2028 inside a string, and the validator accepts it there."""
    from strataocr.evaluation.calibration_eval import fit_calibration
    from strataocr.evaluation.pagetext_eval import evaluate_pages

    root = tmp_path / "ds"
    rec = _rec(root, "en", "en:v", "v1", "hello world")
    rec["meta"]["scan_author"] = "First\u2028Second\u0085Third"
    manifest = write_dataset(root, {"validation": [rec]}, [ImportReport("en")], "strata-real-unit", "0.1.0")
    rep = evaluate_pages(manifest, "validation", artifacts=artifacts, device="cpu", write_report=False)
    assert rep["metrics"]["overall"]["pages"] == 1
    with pytest.raises(ValidationFailed, match="too few words"):  # it read the page
        fit_calibration(manifest, artifacts=artifacts, device="cpu", write=False)


def test_unverified_license_is_refused(artifacts, pagetext, tmp_path):
    from strataocr.evaluation.pagetext_eval import evaluate_pages

    m = yaml.safe_load(pagetext.read_text())
    m["license"]["spdx"] = "UNVERIFIED"
    pagetext.write_text(yaml.safe_dump(m, allow_unicode=True))
    with pytest.raises(LicenseRejected):
        evaluate_pages(pagetext, "test", artifacts=artifacts, device="cpu", write_report=False)


def test_quality_gate_needs_owner_targets_and_judges_the_upper_bound(artifacts, pagetext, tmp_path, monkeypatch):
    """P10: evidence (P8) is not quality; no declared targets -> fail; the CI upper bound must meet the target."""
    from strataocr.evaluation.pagetext_eval import evaluate_pages
    from strataocr.registry.registry import ModelRegistry
    from strataocr.release import gates

    rep = evaluate_pages(pagetext, "test", artifacts=artifacts, device="cpu", out_dir=tmp_path / "reports")
    upper = rep["metrics"]["by_language"]["en"]["cer_ci95"][1]
    reg = ModelRegistry(artifacts)
    repo = tmp_path / "repo"
    status, detail = gates.quality_evidence(reg, repo)
    assert status == "fail" and "no quality targets" in detail

    target = repo / gates.QUALITY_TARGETS
    target.parent.mkdir(parents=True)
    target.write_text("max_page_cer: {default: 2.0}\n")
    status, detail = gates.quality_evidence(reg, repo)
    assert status == "fail" and "en: no real test evaluation" in detail  # 3 books < MIN_REAL_CLUSTERS

    monkeypatch.setattr(gates, "MIN_REAL_CLUSTERS", 3)
    claimed, _, _ = gates.language_evidence(reg)
    target.write_text(f"max_page_cer: {{default: 2.0, en: {max(0.0, upper - 1e-3)!r}}}\n")
    status, detail = gates.quality_evidence(reg, repo)
    assert status == "fail" and "en: CER upper95" in detail
    target.write_text("max_page_cer: {default: 2.0}\n")
    status, detail = gates.quality_evidence(reg, repo)
    # en meets its target; other languages the shared fixture may have been evaluated for (synthetic only) still
    # lack real evidence and keep the gate failing
    assert "en:" not in detail and (status == "pass") == (claimed == {"en"}), detail
    target.write_text("max_page_cer: [1, 2]\n")
    assert gates.quality_evidence(reg, repo)[0] == "fail"


def test_unregistered_candidate_reports_stay_out_of_artifacts_and_compare_paired(artifacts, pagetext, tmp_path):
    """A candidate recognizer (artifact directory, not registered) is evaluated on the same pages and compared with
    the active model book by book; its report never lands in any model's evaluations."""
    from strataocr.evaluation.pagetext_eval import compare_page_reports, evaluate_pages
    from strataocr.registry.registry import ModelRegistry

    reg = ModelRegistry(artifacts)
    active = reg.active("strataocr-recognition-ctc")
    cand = tmp_path / "candidate"
    import shutil

    shutil.copytree(active["artifact_dir"], cand)
    shutil.rmtree(cand / "evaluations", ignore_errors=True)
    out = tmp_path / "reports"
    ra = evaluate_pages(pagetext, "test", artifacts=artifacts, device="cpu", out_dir=out)
    rb = evaluate_pages(pagetext, "test", artifacts=artifacts, device="cpu", out_dir=out,
                        recognizer_ref=str(cand), label="cand")
    assert rb["models"]["recognizer"]["status"] == "unregistered" and rb["model_refs"]["recognizer"] == str(cand)
    assert (out / "strata-real-unit-0.1.0-test-cand.json").is_file()
    assert not (cand / "evaluations").exists()
    cmp = compare_page_reports(ra, rb)
    o = cmp["groups"]["overall"]
    assert o["books"] == 3 and o["cer"]["delta"] == 0 and o["verdict"] == "within_noise"  # same weights
    bad = {**rb, "dataset": {**rb["dataset"], "version": "9"}}
    with pytest.raises(Exception, match="different datasets"):
        compare_page_reports(ra, bad)


def test_pipeline_option_experiments_are_recorded_and_kept_out_of_model_evaluations(artifacts, pagetext, tmp_path):
    """--set experiments do not measure the served configuration: the options are in the report, and the report
    never lands in the active models' evaluations. Bad option names or types are refused before any work."""
    from strataocr.core.errors import ValidationFailed
    from strataocr.evaluation.pagetext_eval import evaluate_pages
    from strataocr.registry.registry import ModelRegistry

    reg = ModelRegistry(artifacts)
    dirs = [Path(reg.active(f)["artifact_dir"]) / "evaluations/e2e/strata-real-unit-0.1.0-test-merge.json"
            for f in ("strataocr-detection-seg", "strataocr-recognition-ctc")]
    r = evaluate_pages(pagetext, "test", artifacts=artifacts, device="cpu", out_dir=tmp_path,
                       pipeline_options={"word_merge_gap": 0.15}, label="merge")
    assert r["pipeline_options"] == {"word_merge_gap": 0.15} and (tmp_path / dirs[0].name).is_file()
    assert not any(d.exists() for d in dirs)
    with pytest.raises(ValidationFailed, match="unknown pipeline option"):
        evaluate_pages(pagetext, "test", artifacts=artifacts, device="cpu", out_dir=tmp_path,
                       pipeline_options={"word_merge": 0.15})


def test_rotation_robustness_report_is_separate_and_scores_deskew(artifacts, pagetext, tmp_path):
    """REQ-OCR-008 evidence: a rotated run reports the deskew error and never lands in model evaluations."""
    from strataocr.evaluation.pagetext_eval import compare_page_reports, evaluate_pages
    from strataocr.registry.registry import ModelRegistry

    out = tmp_path / "reports"
    base = evaluate_pages(pagetext, "test", artifacts=artifacts, device="cpu", out_dir=out)
    rot = evaluate_pages(pagetext, "test", artifacts=artifacts, device="cpu", out_dir=out, rotate_deg=-7.5)
    assert rot["perturbation"]["rotate_deg"] == -7.5 and base["perturbation"] is None
    assert (out / "strata-real-unit-0.1.0-test-rot-7.5.json").is_file()
    assert all("skew_estimate" in p for p in base["per_page"]) and "skew_error" not in base["per_page"][0]
    for p in rot["per_page"]:
        if p["skew_estimate"] is not None:
            assert p["skew_error"] == round(abs(p["skew_estimate"] - 7.5), 3)
    assert rot["skew"]["rotate_deg"] == -7.5 and 0 <= rot["skew"]["within_2deg"] <= 1
    assert base["metrics"]["overall"]["aer"] is not None  # aksara error rate reported (R-59)
    reg = ModelRegistry(artifacts)
    for fam in ("strataocr-detection-seg", "strataocr-recognition-ctc"):
        e2e = Path(reg.active(fam)["artifact_dir"]) / "evaluations/e2e"
        assert not any("rot" in f.name for f in e2e.iterdir())
    cmp = compare_page_reports(base, rot)  # same pages: a paired degradation report
    assert cmp["groups"]["overall"]["books"] == 3 and "aer" in cmp["groups"]["overall"]
    with pytest.raises(ValidationFailed):
        evaluate_pages(pagetext, "test", artifacts=artifacts, device="cpu", write_report=False, rotate_deg=60)


def test_language_status_comes_from_served_real_test_evidence(artifacts, pagetext, tmp_path, monkeypatch):
    """/capabilities languages (spec §24): maturity from real held-out evidence, `supported` only with a met target."""
    from strataocr.evaluation.pagetext_eval import evaluate_pages
    from strataocr.registry.registry import ModelRegistry
    from strataocr.release import gates

    reg = ModelRegistry(artifacts)
    repo = tmp_path / "repo"
    before = gates.language_status(reg, repo)
    assert before["en"]["maturity"] == "experimental" and before["en"]["real_test"] is None
    rep = evaluate_pages(pagetext, "test", artifacts=artifacts, device="cpu", out_dir=tmp_path / "reports")
    thin = gates.language_status(reg, repo)["en"]
    assert thin["real_test"]["books"] == 3 and thin["real_test"]["comparable"] is False
    assert thin["maturity"] == "experimental" and thin["status"] == "experimental"  # 3 books < MIN_REAL_CLUSTERS
    monkeypatch.setattr(gates, "MIN_REAL_CLUSTERS", 3)
    alpha = gates.language_status(reg, repo)["en"]
    assert alpha["maturity"] == "alpha" and alpha["status"] == "experimental"  # no targets: never supported
    upper = rep["metrics"]["by_language"]["en"]["cer_ci95"][1]
    (repo / "configs/release").mkdir(parents=True)
    (repo / gates.QUALITY_TARGETS).write_text(f"max_page_cer:\n  en: {upper}\n", encoding="utf-8")
    assert gates.language_status(reg, repo)["en"]["status"] == "supported"
    (repo / gates.QUALITY_TARGETS).write_text(f"max_page_cer:\n  en: {upper / 2}\n", encoding="utf-8")
    assert gates.language_status(reg, repo)["en"]["status"] == "experimental"
    assert gates.language_status(reg, repo)["hi"]["real_test"] is None  # not evaluated: no numbers invented


def _another_reader(artifacts: Path, tmp_path: Path, name: str, family: str) -> Path:
    """The active recognizer's artifact under another name and family, with weights of its own."""
    import shutil

    from safetensors.torch import load_file, save_file

    from strataocr.core.hashing import sha256_file
    from strataocr.registry.registry import ModelRegistry

    out = tmp_path / name
    shutil.copytree(ModelRegistry(artifacts).active("strataocr-recognition-ctc")["artifact_dir"], out)
    weights = load_file(out / "model.safetensors")
    save_file({k: v * (1 + len(name) / 100) if v.is_floating_point() else v for k, v in weights.items()},
              out / "model.safetensors")
    prov = json.loads((out / "provenance.json").read_text())
    prov |= {"model_version": name, "model_family": family,
             "checkpoint_sha256": sha256_file(out / "model.safetensors")}
    (out / "provenance.json").write_text(json.dumps(prov))
    return out


def _after_rc_knows_what_is_served(artifacts: Path) -> None:
    """scripts/after_rc.py looks up a calibration without loading a model, by the same key as the pipeline."""
    import argparse
    import importlib.util
    import sys

    from strataocr.pipeline.calibration import config_fingerprint
    from strataocr.pipeline.ocr import OCRPipeline
    from strataocr.pipeline.profiles import AFTER_RC12, BEFORE_RC12, PROFILES, profile_config

    path = Path(__file__).resolve().parents[2] / "scripts/after_rc.py"
    spec = importlib.util.spec_from_file_location("after_rc", path)
    assert spec and spec.loader
    module = sys.modules["after_rc"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    job = module.AfterRC(argparse.Namespace(artifacts=str(artifacts), rc_dir=str(artifacts)))
    base = OCRPipeline.from_registry(artifacts, device="cpu")
    with pytest.MonkeyPatch.context() as m:
        for settings in (BEFORE_RC12, AFTER_RC12):
            m.setattr(module.profiles, "PROFILES", settings)
            for name in PROFILES:
                pipe = base.with_config(profile_config(name))
                assert job.served(name) == (pipe.det_ref.checkpoint_sha256, pipe.rec_ref.checkpoint_sha256,
                                            config_fingerprint(pipe.cfg), pipe.partners_sha256, pipe.layout_sha256)


def test_several_partners_are_read_with_and_named(artifacts, pagetext, tmp_path):
    from strataocr.cli.main import build_parser
    from strataocr.core.errors import NotFound, ProvenanceError
    from strataocr.evaluation.pagetext_eval import evaluate_pages
    from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig
    from strataocr.pipeline.profiles import profile_config
    from strataocr.registry.registry import ModelRegistry

    families = "strataocr-recognition-partner", "strataocr-recognition-partner-2"
    a, bb = (_another_reader(artifacts, tmp_path, n, f) for n, f in zip(("0.1.0+a", "0.1.0+bb"), families, strict=True))
    sha = {p.name: json.loads((p / "provenance.json").read_text())["checkpoint_sha256"] for p in (a, bb)}

    def names(pipe) -> dict[str, str]:
        return {k: ref.version for k, ref in pipe.partner_refs.items()}

    args = build_parser().parse_args(["evaluate-pages", "--manifest", str(pagetext), "--partner", str(a),
                                      "--partner", str(bb)])
    assert args.partner == [str(a), str(bb)]
    r = evaluate_pages(args.manifest, "test", artifacts=artifacts, device="cpu", out_dir=tmp_path / "out",
                       partner_ref=args.partner)
    assert {k: v["checkpoint_sha256"] for k, v in r["models"].items() if "partner" in k} == {
        "recognizer_partner": sha[a.name], "recognizer_partner_2": sha[bb.name]}
    assert r["model_refs"]["recognizer_partner"] == [str(a), str(bb)]
    served = Path(ModelRegistry(artifacts).active("strataocr-recognition-ctc")["artifact_dir"])
    assert not (served / "evaluations/e2e/strata-real-unit-0.1.0-test.json").exists()  # not the served pipeline

    reg = ModelRegistry(artifacts)
    assert names(OCRPipeline.from_registry(artifacts, device="cpu")) == {}  # no partner family is no error
    for path, family in zip((bb, a), reversed(families), strict=True):  # each of the two may be the only one
        reg.register(path)
        reg.activate(family, path.name)
        expected = {"recognizer_partner": bb.name} if path is bb else {"recognizer_partner": a.name,
                                                                       "recognizer_partner_2": bb.name}
        assert names(OCRPipeline.from_registry(artifacts, device="cpu")) == expected
    one = PipelineConfig(max_partners=1)
    assert names(OCRPipeline.from_registry(artifacts, device="cpu", config=one)) == {"recognizer_partner": a.name}
    both = OCRPipeline.from_registry(artifacts, device="cpu", config=one, partner_ref=[str(bb), str(a)])
    assert list(names(both).values()) == [bb.name, a.name]  # partners named by hand all read
    _after_rc_knows_what_is_served(artifacts)
    assert names(OCRPipeline.from_registry(artifacts, device="cpu", partner_ref=str(bb))) == {
        "recognizer_partner": bb.name}
    assert names(OCRPipeline.from_registry(artifacts, device="cpu", config=profile_config("fast"))) == {}
    with pytest.raises(NotFound):
        OCRPipeline.from_registry(artifacts, device="cpu", partner_ref=[str(a), "not-there"])
    (bb / "provenance.json").unlink()
    with pytest.raises(ProvenanceError):
        OCRPipeline.from_registry(artifacts, device="cpu")


def test_variants_read_at_once_load_every_model_once_and_report_like_their_own_runs(artifacts, pagetext, tmp_path,
                                                                                    monkeypatch):
    import gzip

    from strataocr.core import env
    from strataocr.detection.inference import Detector
    from strataocr.detection.postprocess import DetectedBox
    from strataocr.evaluation.pagetext_eval import Variant, evaluate_pages, evaluate_variants
    from strataocr.recognition.inference import Recognizer
    from strataocr.registry.registry import ModelRegistry

    boxes = [np.array([(x, 100), (x + 70, 100), (x + 70, 130), (x, 130)], float) for x in (40, 125, 210, 295)]
    monkeypatch.setattr(Detector, "detect", lambda *_, **__: [DetectedBox(b, 0.9) for b in boxes])  # the tiny one: none
    monkeypatch.setattr(env, "git_commit", lambda: "c0de")  # on a busy machine git takes too long and gives "unknown"
    other = str(_another_reader(artifacts, tmp_path, "0.1.0+a", "strataocr-recognition-partner"))
    served = ModelRegistry(artifacts).active("strataocr-recognition-ctc")["artifact_dir"]
    variants = [Variant("served"), Variant("other", recognizer=other), Variant("both", partners=[other]),
                Variant("other-both", recognizer=other, partners=[served], options={"crop_pad": 0.2})]

    def files(folder: Path) -> dict:
        reports = {f.name: json.loads(f.read_text()) for f in folder.glob("*.json")}
        texts = {f.name: gzip.decompress(f.read_bytes()).decode().split("\n", 1)[1]
                 for f in (artifacts / "page-texts").iterdir()}
        summary = Path(served) / "evaluations/e2e/strata-real-unit-0.1.0-test-served.json"
        reports["summary"] = json.loads(summary.read_text())
        summary.unlink()
        for r in reports.values():
            del r["created_at"], r["performance"]
        return reports | texts

    for v in variants:
        evaluate_pages(pagetext, "test", artifacts=artifacts, device="cpu", out_dir=tmp_path / "alone", label=v.label,
                       recognizer_ref=v.recognizer, partner_ref=v.partners, pipeline_options=v.options)
    alone = files(tmp_path / "alone")
    assert '"words": [{' in alone["strata-real-unit-0.1.0-test-served.jsonl.gz"]
    loaded = []
    load = Recognizer.from_artifact
    monkeypatch.setattr(Recognizer, "from_artifact", lambda *a: loaded.append(a[0]) or load(*a))
    evaluate_variants(pagetext, "test", variants, artifacts=artifacts, device="cpu", out_dir=tmp_path / "together")
    assert files(tmp_path / "together") == alone and len(alone) == 9
    assert sorted(map(str, loaded)) == sorted(str(Path(p).resolve()) for p in (other, served))
