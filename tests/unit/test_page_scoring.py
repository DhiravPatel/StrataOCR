"""Ignore regions, drawn rules, stored page texts and rescoring in page-level evaluation (ADR-0049). Without a model."""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.data.wikisource import ImportReport, write_dataset
from strataocr.evaluation.pagetext_eval import (
    _in_ignore_region,
    _page_string,
    _rotated_png,
    evaluate_pages,
    rescore_pages,
)
from strataocr.pipeline.schema import Block, Line, ModelRef, Page, PageQuality, Word

STAMP = {"box": [200, 300, 290, 390], "kind": "stamp", "reason": "stamp of the library"}
REFERENCE = {"p0": ["hello world"], "p1": ["one ____ two", "three ..... 4"], "p2": ["a third page"]}
READ = {  # page: [(text, box of the line)]
    "p0": [("hello world", (10, 10, 200, 30)), ("CITY LIBRARY", (210, 330, 280, 350))],
    "p1": [("one two", (10, 10, 200, 30)), ("three 4", (10, 40, 200, 60))],
    "p2": [("a thlrd page", (10, 10, 200, 30))],
}


def _box(x0: float, y0: float, x1: float, y1: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _words(text: str, box: tuple[int, int, int, int]) -> list[Word]:
    """The words of a line, all of the same width."""
    x0, y0, x1, y1 = box
    parts = text.split()
    wide = (x1 - x0) / len(parts)
    return [Word(polygon=_box(x0 + n * wide, y0, x0 + (n + 1) * wide, y1), text=t, score=0.9, detection_score=0.9,
                 script=None) for n, t in enumerate(parts)]


class Reader:
    """Stands in for the pipeline: knows by name what is on a page."""

    det_ref = rec_ref = ModelRef(family="f", version="v", checkpoint_sha256="0" * 64, status="unregistered",
                                 smoke_test=True, track="t")
    partner_refs: dict = {}
    layout_ref = None
    cfg = SimpleNamespace(lm_weight=0.0, word_counts="", lm_letters=0.0)
    word_counts_ref = None

    def process_bytes(self, data: bytes, filename: str) -> SimpleNamespace:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
        lines = [Line(id=f"l{n}", polygon=_box(*box), text=text, words=_words(text, box), reading_order=n,
                      script=None, language_hints=[], score=0.9, low_confidence=False)
                 for n, (text, box) in enumerate(READ[filename])]
        blocks = [Block(id=f"b{n}", polygon=x.polygon, reading_order=n, lines=[x]) for n, x in enumerate(lines)]
        return SimpleNamespace(pages=[Page(
            index=0, width=w, height=h, quality=PageQuality(blur_variance=1, contrast=1, skew_degrees=0.25),
            blocks=blocks, text="\n\n".join(x.text for x in lines), warnings=[], timings_ms={})])


@pytest.fixture(autouse=True)
def reader(monkeypatch):
    from strataocr.pipeline.ocr import OCRPipeline

    monkeypatch.setattr(OCRPipeline, "from_registry", lambda *a, **k: Reader())


def _dataset(root: Path, version: str = "0.2.0", scoring: dict | None = None, ignore: dict | None = None,
             dataset_id: str = "strata-real-unit", shade: int = 30) -> Path:
    records = []
    for n, (page, lines) in enumerate(REFERENCE.items()):
        image = root / f"images/{page}.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(n)
        Image.fromarray((rng.random((400, 300)) * shade).astype(np.uint8)).save(image)
        records.append({"id": page, "image": f"images/{page}.png", "sha256": sha256_file(image), "width": 300,
                        "height": 400, "language": "en", "lines": lines,
                        **({"ignore": ignore[page]} if ignore and page in ignore else {}),
                        "meta": {"cluster": f"en:{page}", "scan_license": "public domain"}})
    path = write_dataset(root, {"validation": records}, [ImportReport("en")], dataset_id, version)
    if scoring:
        path.write_text(yaml.safe_dump(yaml.safe_load(path.read_text("utf-8")) | {"scoring": scoring}), "utf-8")
    return path


def _evaluate(tmp_path: Path, manifest: Path, **options) -> dict:
    return evaluate_pages(manifest, "validation", artifacts=tmp_path / "artifacts", device="cpu",
                          out_dir=tmp_path / "reports", **options)


def _page(report: dict, page: str) -> dict:
    return next(p for p in report["per_page"] if p["id"] == page)


def test_a_dataset_without_regions_is_scored_and_reported_as_before(tmp_path):
    r = _evaluate(tmp_path, _dataset(tmp_path / "set"))
    assert set(r) == {
        "report_version", "task", "created_at", "models", "model_refs", "language_model", "profile", "pipeline_options",
        "word_counts_sha256", "perturbation", "dataset", "split", "samples", "methodology", "hardware", "runtime",
        "evaluator_git_commit", "metrics", "skew", "performance", "limitations", "per_page"}
    assert set(r["methodology"]) == {"pipeline", "normalization", "cer", "word_overlap", "uncertainty"}
    assert _page(r, "p0") == {
        "id": "p0", "language": "en", "cluster": "en:p0", "char_err": 13, "chars": 11, "graph_err": 13, "graphs": 11,
        "aks_err": 13, "aks": 11, "word_err": 2, "words": 2, "exact": 0, "words_matched": 2, "ref_words": 2,
        "hyp_words": 4, "page_error": None, "warnings": [], "skew_estimate": 0.25}
    assert _page(r, "p1")["words"] == 6 and _page(r, "p1")["word_err"] == 2  # the rule and the dot leader both count


def test_words_in_an_ignore_region_are_not_scored(tmp_path):
    r = _evaluate(tmp_path, _dataset(tmp_path / "set", "0.3.0", ignore={"p0": [STAMP]}))
    assert _page(r, "p0")["char_err"] == 0 and _page(r, "p0")["hyp_words"] == 2 and _page(r, "p0")["words_ignored"] == 2
    assert _page(r, "p2")["words_ignored"] == 0 and _page(r, "p2")["char_err"] == 1
    assert r["ignore_regions"] == {"pages": 1, "regions": 1, "by_kind": {"stamp": 1}, "words_ignored": 2}
    assert "ignore region" in r["methodology"]["ignore_regions"]
    plain = _evaluate(tmp_path, _dataset(tmp_path / "plain"))
    assert r["metrics_without_ignore_regions"] == plain["metrics"]
    assert r["metrics"]["overall"]["cer"] < plain["metrics"]["overall"]["cer"]
    # a word that only reaches into the region, with its centre outside, counts
    narrow = {**STAMP, "box": [270, 300, 290, 390]}
    edge = _evaluate(tmp_path, _dataset(tmp_path / "edge", "0.3.0", ignore={"p0": [narrow]}))
    assert edge["ignore_regions"]["words_ignored"] == 0 and edge["metrics"] == plain["metrics"]


def test_a_region_can_cover_a_part_of_a_line(tmp_path):
    """The transcriber skipped "CITY" but typed "LIBRARY" on the same printed line."""
    part = {**STAMP, "box": [205, 325, 240, 355], "kind": "other_print"}
    r = _evaluate(tmp_path, _dataset(tmp_path / "set", "0.3.0", ignore={"p0": [part]}))
    assert r["ignore_regions"]["words_ignored"] == 1
    assert _page(r, "p0")["hyp_words"] == 3 and _page(r, "p0")["char_err"] == len(" LIBRARY")


@pytest.mark.parametrize("angle", [None, 12.0, -30.0])
def test_a_region_is_found_on_a_rotated_page(angle):
    """The reader sees the rotated page; the region is in pixels of the page in the dataset."""
    page = np.full((400, 300), 255, np.uint8)
    page[340:351, 230:241] = 0
    buf = io.BytesIO()
    Image.fromarray(page).save(buf, "PNG")
    data = buf.getvalue() if angle is None else _rotated_png(buf.getvalue(), angle)
    with Image.open(io.BytesIO(data)) as im:
        seen = np.asarray(im)
    y, x = (int(v.mean()) for v in np.nonzero(seen < 128))
    polygon = [(x - 20, y - 5), (x + 20, y - 5), (x + 20, y + 5), (x - 20, y + 5)]
    reading = {"width": seen.shape[1], "height": seen.shape[0]}
    for box, inside in (((232, 342, 238, 348), True), ((40, 40, 60, 60), False), ((232, 100, 238, 330), False)):
        record = SimpleNamespace(width=300, height=400, ignore=[SimpleNamespace(box=box)])
        assert _in_ignore_region(polygon, record, reading, angle) is inside


def test_drawn_rules_are_dropped_only_where_the_dataset_asks_for_it(tmp_path):
    text = "a ____ b -- c \u2014\u2014\u2014 d \u2500\u2501\u2550 e -=- f ..... g __x"
    assert _page_string(text) == text
    assert _page_string(text, drop_rules=True) == "a b -- c d e f ..... g __x"
    r = _evaluate(tmp_path, _dataset(tmp_path / "set", "0.3.0", scoring={"drop_drawn_rules": True}))
    assert _page(r, "p1")["words"] == 5 and _page(r, "p1")["word_err"] == 1  # the dot leader is still missed
    assert "drawn_rules" in r["methodology"] and "ignore_regions" not in r


SCORED = ("samples", "metrics", "per_page", "skew", "limitations", "methodology", "performance", "models", "split",
          "profile", "perturbation")


@pytest.mark.parametrize("options", [{}, {"label": "x", "rotate_deg": 5.0}, {"max_pages": 2}])
def test_rescoring_the_same_version_gives_the_same_numbers(tmp_path, options):
    manifest = _dataset(tmp_path / "set", "0.3.0", {"drop_drawn_rules": True}, {"p0": [STAMP]})
    r = _evaluate(tmp_path, manifest, **options)
    name = "strata-real-unit-0.3.0-validation" + ("-x-rot+5" if "label" in options else "")
    texts = tmp_path / "artifacts/page-texts" / f"{name}.jsonl.gz"
    header, first, *_ = (json.loads(x) for x in gzip.decompress(texts.read_bytes()).decode("utf-8").splitlines())
    assert header["report"]["dataset"] == r["dataset"] and header["report"]["created_at"] == r["created_at"]
    assert "metrics" not in header["report"] and first["text"] == "hello world\n\nCITY LIBRARY"
    stamp = first["lines"][1]
    assert (stamp["text"], stamp["score"], stamp["polygon"][2]) == ("CITY LIBRARY", 0.9, [280, 350])
    assert stamp["words"][0] == {"text": "CITY", "score": 0.9,
                                 "polygon": [[210, 330], [245, 330], [245, 350], [210, 350]]}

    again = rescore_pages(texts, manifest, out_dir=tmp_path / "reports")
    assert all(again[k] == r[k] for k in (*SCORED, "metrics_without_ignore_regions", "ignore_regions", "dataset"))
    assert again["rescored"] == {
        "page_texts": texts.name, "page_texts_sha256": sha256_file(texts), "report_name": name,
        "report_created_at": r["created_at"], "evaluator_git_commit": r["evaluator_git_commit"],
        "dataset": r["dataset"], "pages_not_read": 3 - r["samples"]}
    assert "rescored" not in r
    written = json.loads((tmp_path / "reports" / f"{name}-rescored.json").read_text("utf-8"))
    assert written == json.loads(json.dumps(again))


def test_rescoring_against_a_new_version_equals_evaluating_on_it(tmp_path, capsys):
    from strataocr.cli.main import main

    old = _dataset(tmp_path / "old")
    new = _dataset(tmp_path / "new", "0.3.0", {"drop_drawn_rules": True}, {"p0": [STAMP]})
    _evaluate(tmp_path, old)
    texts = tmp_path / "artifacts/page-texts/strata-real-unit-0.2.0-validation.jsonl.gz"
    assert main(["rescore-pages", str(texts), "--manifest", str(new), "--out-dir", str(tmp_path / "reports")]) == 0
    assert "2 word(s) in 1 ignore region(s) are not scored above" in capsys.readouterr().out
    again = json.loads((tmp_path / "reports/strata-real-unit-0.3.0-validation-rescored.json").read_text("utf-8"))
    direct = json.loads(json.dumps(_evaluate(tmp_path, new)))
    assert all(again[k] == direct[k] for k in (*(k for k in SCORED if k != "performance"), "ignore_regions", "dataset",
                                               "metrics_without_ignore_regions"))
    assert again["rescored"]["dataset"]["version"] == "0.2.0"


def test_page_texts_of_other_pages_or_damaged_files_are_refused(tmp_path):
    manifest = _dataset(tmp_path / "set")
    _evaluate(tmp_path, manifest)
    texts = tmp_path / "artifacts/page-texts/strata-real-unit-0.2.0-validation.jsonl.gz"
    for other in (_dataset(tmp_path / "id", dataset_id="strata-real-other"), _dataset(tmp_path / "image", shade=60)):
        with pytest.raises(ValidationFailed, match="not read from the pages"):
            rescore_pages(texts, other, write_report=False)
    raw = texts.read_bytes()
    for bad in (raw[:-20], b"text", gzip.compress(b'{"format": "x"}\n'), gzip.compress(b"[1]\n")):
        texts.write_bytes(bad)
        with pytest.raises(ValidationFailed, match="not a file of page texts"):
            rescore_pages(texts, manifest, write_report=False)


def test_without_a_report_nothing_is_stored(tmp_path):
    _evaluate(tmp_path, _dataset(tmp_path / "set"), write_report=False)
    assert not (tmp_path / "artifacts/page-texts").exists() and not (tmp_path / "reports").exists()
