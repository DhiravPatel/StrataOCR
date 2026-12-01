"""Wikisource importer pieces that need no network (ADR-0026)."""

from __future__ import annotations

import hashlib
import io
import json

import numpy as np
import pytest
from PIL import Image

from strataocr.data.validate import validate_dataset
from strataocr.data.wikisource import ImportReport, _file_license, page_lines, parse_page_number, write_dataset

HTML = (
    '<div class="mw-content-ltr mw-parser-output" lang="hi" dir="ltr">'
    '<div class="prp-page-qualityheader quality4">यह पृष्ठ प्रमाणित है।</div>'
    '<div class="pagetext"><div class="mw-parser-output"><p>(८८)<br>सकता।&#160;जो  निंदक<sup class="reference">'
    '[1]</sup> अविचार&shy;से</p><span class="mw-editsection">[edit]</span><style>.x{color:red}</style>'
    '<p>दूसरी पंक्ति</p><div style="display: none">hidden</div></div></div></div>'
)


def test_page_lines_extracts_visible_body_text_only():
    assert page_lines(HTML) == ["(८८)", "सकता। जो निंदक अविचारसे", "दूसरी पंक्ति"]


def test_editorial_boxes_linking_to_user_or_project_pages_are_dropped():
    """Malayalam contest banners (naming the typist, with a score table) sit inside the page text: not on the scan."""
    banner = ('<table class="wikitable"><tr><td><b>ഈ താൾ <a href="/wiki/%E0%B4%B5:X" title="വിക്കിഗ്രന്ഥശാല:മത്സരം">'
              'മത്സരം</a> ഭാഗം <a href="/w/index.php?title=%E0%B4%89%E0%B4%AA%E0%B4%AF%E0%B5%8B%E0%B4%95%E0%B5%8D'
              '%E0%B4%A4%E0%B4%BE%E0%B4%B5%E0%B5%8D:Someone&amp;action=edit&amp;redlink=1">Someone</a></b></td></tr>'
              '<tr><td><table><tr><td>സ്കോർ</td></tr></table></td></tr></table>')
    body = '<div class="pagetext"><p>സീത സന്തോഷിച്ചു.</p><table><tr><td>കളം</td></tr></table>' + banner + "</div>"
    prefixes = ("User", "Project", "ഉപയോക്താവ്", "വിക്കിഗ്രന്ഥശാല")
    assert page_lines(body, prefixes) == ["സീത സന്തോഷിച്ചു.", "കളം"]  # an ordinary table stays
    assert "Someone" in " ".join(page_lines(body, ()))


def test_page_numbers_in_any_digits():
    assert parse_page_number("१२") == 12
    assert parse_page_number("১২") == 12
    assert parse_page_number("12") == 12
    assert parse_page_number("12a") is None and parse_page_number("") is None


def m(**kv):
    return {k: {"value": v} for k, v in kv.items()}


def test_scan_license_decisions_fail_closed():
    assert _file_license(m(License="pd", Copyrighted="False"))[0] == "public domain"
    assert _file_license(m(License="pd", Copyrighted="True"))[0] is None  # "PD" tag but marked copyrighted
    assert _file_license(m(License="cc-by-sa-4.0", LicenseShortName="CC BY-SA 4.0"))[0] == "CC-BY-SA-4.0"
    assert _file_license(m(LicenseShortName="EdictGov-India", Copyrighted="True"))[0] is None
    assert _file_license(m(License="cc-by-nc-4.0"))[0] is None
    assert _file_license({})[0] is None


def _record(tmp_path, lang, text, cluster, rid):
    seed = int(hashlib.sha256(rid.encode()).hexdigest()[:8], 16)  # distinct pixels per record (no cross-split leak)
    img = Image.fromarray((np.random.default_rng(seed).random((120, 200)) * 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    data = buf.getvalue()
    rel = f"images/{lang}/{rid}.png"
    (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / rel).write_bytes(data)
    return {"id": rid, "image": rel, "sha256": hashlib.sha256(data).hexdigest(), "width": 200, "height": 120,
            "language": lang, "lines": [text],
            "meta": {"cluster": cluster, "scan_license": "public domain", "history_url": "https://x"}}


def test_written_dataset_validates_for_evaluation_but_never_for_training(tmp_path):
    recs = {"validation": [_record(tmp_path, "hi", "नमस्ते दुनिया", "hi:a", "a1")],
            "test": [_record(tmp_path, "hi", "दूसरा पृष्ठ", "hi:b", "b1")]}
    manifest = write_dataset(tmp_path, recs, [ImportReport("hi")], "strata-real-test", "0.1.0")
    assert validate_dataset(manifest, purpose="evaluation").passed
    train = validate_dataset(manifest, purpose="training-commercial")
    assert not train.passed and any("model_weights_redistribution" in i.message for i in train.errors)


def test_validator_rejects_pagetext_script_mismatch(tmp_path):
    recs = {"test": [_record(tmp_path, "hi", "только кириллица", "hi:a", "c1")]}
    manifest = write_dataset(tmp_path, recs, [ImportReport("hi")], "strata-real-test", "0.1.0")
    rep = validate_dataset(manifest, purpose="evaluation")
    assert not rep.passed and any(i.code.startswith("label_") or "script" in i.code for i in rep.errors)


def test_page_language_is_judged_per_page_not_per_line(tmp_path):
    """Real Indic pages carry Latin-only lines (roman page numbers, publisher lines); the page script decides."""
    rec = _record(tmp_path, "hi", "vii", "hi:a", "e1")
    rec["lines"] = ["vii", "यह पृष्ठ हिंदी में लिखा गया है", "All Rights Reserved."]
    manifest = write_dataset(tmp_path, {"test": [rec]}, [ImportReport("hi")], "strata-real-test", "0.1.0")
    assert validate_dataset(manifest, purpose="evaluation").passed
    rec2 = _record(tmp_path / "b", "hi", "x", "hi:b", "e2")
    rec2["lines"] = ["HISTORY OF THE KINGDOM AND ITS PEOPLE", "हिंदी"]  # mostly Latin: not a Hindi page
    manifest2 = write_dataset(tmp_path / "b", {"test": [rec2]}, [ImportReport("hi")], "strata-real-test", "0.1.0")
    rep = validate_dataset(manifest2, purpose="evaluation")
    assert not rep.passed and any(i.code == "script_language_mismatch" for i in rep.errors)


def test_detection_loader_refuses_pagetext_format(tmp_path):
    from strataocr.core.errors import ValidationFailed
    from strataocr.training.detection import load_page_records

    recs = {"test": [_record(tmp_path, "hi", "नमस्ते", "hi:a", "d1")]}
    manifest = write_dataset(tmp_path, recs, [ImportReport("hi")], "strata-real-test", "0.1.0")
    with pytest.raises(ValidationFailed):
        load_page_records(manifest, "test", None)
    assert json.loads((tmp_path / "test.jsonl").read_text().splitlines()[0])["lines"] == ["नमस्ते"]


def test_review_file_loads_and_is_well_formed(tmp_path):
    from strataocr.data.wikisource import load_review

    excl, sha = load_review(__import__("pathlib").Path("configs/datasets/wikisource-review.yaml"))
    assert sha and set(excl["en"].values()) <= {"handwriting", "not_transcription"}
    bad = tmp_path / "r.yaml"
    bad.write_text("exclude: [a, b]\n")
    with pytest.raises(Exception, match="exclude"):
        load_review(bad)
    assert load_review(None) == ({}, None)
