"""T-039: key-value extraction measured on ground-truth OCR (isolates the extraction logic)."""

from __future__ import annotations

import pytest

from strataocr.document.fields import extract_fields
from strataocr.evaluation.fields_eval import evaluate_fields_oracle, gt_pairs, oracle_result
from strataocr.pipeline.schema import OCRResult
from strataocr.training.detection import load_page_records
from tests.unit.test_tables import _pages_cfg


@pytest.fixture(scope="module")
def form_pages(tmp_path_factory):
    from strataocr.synthetic.pages import generate_pages

    out = tmp_path_factory.mktemp("fields") / "kv"
    return generate_pages(
        _pages_cfg(out, seed=21, layouts={"form": 1, "invoice": 1, "receipt": 1}, splits={"test": 6}, emit_blocks=True),
        overwrite=True,
    )


def test_oracle_result_is_a_valid_ocr_result_with_gt_text(form_pages):
    _, recs = load_page_records(form_pages, "test")
    r = next(x for x in recs if gt_pairs(x))
    res = OCRResult.model_validate(oracle_result(r).model_dump())
    words = [w.text for p in res.pages for b in p.blocks for ln in b.lines for w in ln.words]
    gt_words = [g.text for g in r.regions if g.level == "word" and g.group and g.text]
    assert sorted(words) == sorted(gt_words)
    assert any(b.type == "form_field" for b in res.pages[0].blocks)


def test_extraction_ceiling_on_ground_truth_is_high_and_misses_are_classified(form_pages, tmp_path):
    rep = evaluate_fields_oracle(form_pages, "test", out_file=tmp_path / "o.json")
    assert rep["pages"] > 0 and rep["gt_pairs"] > 0
    assert rep["precision"] >= 0.95 and rep["recall"] >= 0.9  # measured ceiling on r2 test: P 1.0, R 0.993
    assert sum(rep["misses"].values()) == rep["gt_pairs"] - round(rep["recall"] * rep["gt_pairs"])
    assert (tmp_path / "o.json").is_file() and "GROUND-TRUTH" in rep["methodology"]


def test_oracle_extraction_finds_colon_and_gap_separated_pairs(form_pages):
    _, recs = load_page_records(form_pages, "test")
    hits = 0
    for r in recs:
        gt = gt_pairs(r)
        pred = {(kv.key.casefold(), (kv.value or "").casefold()) for kv in extract_fields(oracle_result(r)).key_values}
        hits += len(gt & pred)
    assert hits > 0
