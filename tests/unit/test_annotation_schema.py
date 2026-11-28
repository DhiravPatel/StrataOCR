"""T-035: annotation content is untrusted input; prefill and export keep the dataset formats."""

from __future__ import annotations

import math

import pytest

from strataocr.api import annotations as A
from strataocr.core.errors import ValidationFailed
from strataocr.data.manifest import DatasetManifest, PageRecord
from strataocr.tables.learned import _CELL_RE

SQ = [(10, 10), (60, 10), (60, 30), (10, 30)]


def page_result() -> dict:
    """One page of an OCR result (pipeline schema subset) with a 1x2 table whose cells span correctly."""
    word = {"polygon": SQ, "text": "Total", "score": 0.9, "detection_score": 0.9, "script": "Latin"}
    line = {
        "id": "p0-l0",
        "polygon": SQ,
        "text": "Total",
        "words": [word],
        "reading_order": 0,
        "script": "Latin",
        "language_hints": ["en"],
        "score": 0.9,
        "low_confidence": False,
    }
    table = {
        "structure_version": "v",
        "n_rows": 2,
        "n_cols": 2,
        "ruled": True,
        "csv_valid": False,
        "warnings": [],
        "cells": [
            {
                "row": 0,
                "col": 0,
                "row_span": 1,
                "col_span": 2,
                "polygon": [(5, 40), (95, 40), (95, 60), (5, 60)],
                "text": "Head",
                "words": [],
            },
            {
                "row": 1,
                "col": 0,
                "polygon": [(5, 60), (50, 60), (50, 80), (5, 80)],
                "text": "\u0915\u0941\u0932",
                "words": [],
            },
            {"row": 1, "col": 1, "polygon": [(50, 60), (95, 60), (95, 80), (50, 80)], "text": "b", "words": []},
        ],
    }
    blocks = [
        {"id": "b0", "type": "title", "polygon": SQ, "reading_order": 0, "lines": [line]},
        {
            "id": "b1",
            "type": "table",
            "polygon": [(5, 40), (95, 40), (95, 80), (5, 80)],
            "reading_order": 1,
            "lines": [],
            "table": table,
        },
    ]
    return {"index": 0, "width": 100, "height": 100, "blocks": blocks}


def base() -> dict:
    return A.prefill_from_result(page_result()).model_dump(mode="json")


def test_prefill_maps_blocks_lines_words_and_tables():
    ann = A.prefill_from_result(page_result())
    levels = [r.level for r in ann.regions]
    assert levels.count("word") == 1 and levels.count("line") == 1 and levels.count("block") == 5
    assert ann.regions[0].category == "title" and ann.regions[0].order == 0
    (t,) = ann.tables
    assert (t.n_rows, t.n_cols, len(t.cells)) == (2, 2, 3) and t.cells[0].col_span == 2


def test_page_record_is_a_valid_dataset_record_with_table_cell_groups():
    ann = A.prefill_from_result(page_result())
    rec = A.page_record(ann, "x-00000", "images/test/00000.png", "0" * 64, {"annotation_id": "a"})
    PageRecord.model_validate(rec)
    cells = [r for r in rec["regions"] if r["category"] == "table_cell"]
    assert len(cells) == 3 and all(_CELL_RE.match(r["group"]) for r in cells)
    assert {r["group"] for r in cells} == {"t0-r0-c0-rs1-cs2", "t0-r1-c0-rs1-cs1", "t0-r1-c1-rs1-cs1"}


def test_export_manifest_is_valid_and_fails_closed():
    ann = A.prefill_from_result(page_result())  # Latin + Devanagari text, no annotated languages
    m = DatasetManifest.model_validate(
        A.export_manifest("my-corrections", "0.1.0", "desc", "test", 1, "test.jsonl", "a" * 64, [ann], "me")
    )
    assert m.license.spdx == "UNVERIFIED" and not m.license.verified
    assert m.origin.type.value == "user_provided" and m.privacy.consent_status == "unknown"
    assert m.scripts == ["Devanagari", "Latin"]
    assert {"hi", "mr", "en"} <= set(m.languages)  # candidate languages of the scripts present...
    assert any("not a language identification result" in x for x in m.known_limitations)  # ...stated as such


def test_prefilled_multiscript_export_passes_the_dataset_validator(tmp_path):
    """Regression (found by the Studio e2e): exports of prefilled pages failed with label_script_not_allowed."""
    import hashlib
    import json

    import cv2
    import numpy as np

    from strataocr.data.manifest import dump_manifest
    from strataocr.data.validate import validate_dataset

    ann = A.prefill_from_result(page_result())
    (tmp_path / "images" / "test").mkdir(parents=True)
    png = cv2.imencode(".png", np.full((100, 100), 255, np.uint8))[1].tobytes()
    (tmp_path / "images" / "test" / "00000.png").write_bytes(png)
    rec = A.page_record(ann, "r-00000", "images/test/00000.png", hashlib.sha256(png).hexdigest(), {})
    jl = (json.dumps(rec) + "\n").encode()
    (tmp_path / "test.jsonl").write_bytes(jl)
    m = DatasetManifest.model_validate(
        A.export_manifest(
            "x-export", "0.1.0", "desc", "test", 1, "test.jsonl", hashlib.sha256(jl).hexdigest(), [ann], "me"
        )
    )
    (tmp_path / "manifest.yaml").write_text(dump_manifest(m))
    rep = validate_dataset(tmp_path / "manifest.yaml", purpose="evaluation")
    assert {i.code for i in rep.errors} == {"license_rejected"}, [(i.code, i.message) for i in rep.errors]


def test_text_is_canonicalized_like_dataset_labels():
    d = base()
    d["regions"][2]["text"] = "  two\n lines\tand   gaps  "
    d["regions"][3]["text"] = "   "
    ann = A.parse_annotation(d)
    assert ann.regions[2].text == "two lines and gaps" and ann.regions[3].text is None


def test_text_is_nfc_normalized_and_diff_counts():
    d = base()
    d["regions"][2]["text"] = "Cafe\u0301"  # e + combining acute (decomposed) -> NFC composed
    ann = A.parse_annotation(d)
    assert ann.regions[2].text == "Caf\u00e9"
    stats = A.diff_stats(A.parse_annotation(base()), ann)
    assert stats == {
        "added": 0,
        "removed": 0,
        "text_changed": 1,
        "geometry_changed": 0,
        "attributes_changed": 0,
        "tables_changed": 0,
    }


def mutate(fn):
    d = base()
    fn(d)
    with pytest.raises(ValidationFailed):
        A.parse_annotation(d)


@pytest.mark.parametrize(
    "fn",
    [
        lambda d: d["regions"].append(dict(d["regions"][0])),  # duplicate id
        lambda d: d["regions"][0].__setitem__("polygon", [(0, 0), (math.nan, 1), (2, 2)]),
        lambda d: d["regions"][0].__setitem__("polygon", [(0, 0), (500, 1), (2, 2)]),  # outside the page
        lambda d: d["regions"][0].__setitem__("polygon", [(0, 0)] * 65),
        lambda d: d["regions"][0].__setitem__("text", "bad\x00text"),
        lambda d: d["regions"][0].__setitem__("text", "x" * 5000),
        lambda d: d["regions"][0].__setitem__("text", "\u041f\u0440\u0438\u0432\u0435\u0442"),  # Cyrillic: unsupported
        lambda d: d["regions"][0].__setitem__("text", "\u0301abc"),  # starts with a combining mark
        lambda d: d["regions"][0].__setitem__("text", "a\ue000b"),  # private use
        lambda d: d["regions"][2].update(text="Total", language="hi"),  # language does not match the text
        lambda d: d["regions"][0].__setitem__("polygon", [(1, 1), (2, 2), (3, 3)]),  # zero area
        lambda d: d["regions"][0].__setitem__("polygon", [(0, 0), (100.5, 0), (0, 10)]),  # just outside the page
        lambda d: d["regions"][0].__setitem__("language", "xx"),
        lambda d: d["regions"][0].__setitem__("category", "<script>"),
        lambda d: d["regions"][0].__setitem__("id", "../../etc"),
        lambda d: d["regions"][0].__setitem__("extra", 1),
        lambda d: d.__setitem__("schema_version", 2),
        lambda d: d["tables"][0]["cells"].pop(),  # grid no longer covered
        lambda d: d["tables"][0]["cells"][1].__setitem__("col", 1),  # overlaps the spanning header
        lambda d: d["tables"][0]["cells"][1].__setitem__("region_id", "w0"),  # cell region must be a block
        lambda d: d["tables"][0]["cells"][1].__setitem__("region_id", d["tables"][0]["cells"][2]["region_id"]),
        lambda d: d["tables"][0].__setitem__("id", "table-1"),
        lambda d: d["tables"][0].__setitem__("region_id", "nope"),
    ],
)
def test_rejects_malformed_or_hostile_content(fn):
    mutate(fn)


def test_prefill_clamps_model_polygons_to_the_page():
    page = page_result()
    page["blocks"][0]["lines"][0]["words"][0]["polygon"] = [(-30, -5), (60, -5), (60, 130), (-30, 130)]
    word = next(r for r in A.prefill_from_result(page).regions if r.level == "word")
    assert word.polygon == [(0.0, 0.0), (60.0, 0.0), (60.0, 100.0), (0.0, 100.0)]
