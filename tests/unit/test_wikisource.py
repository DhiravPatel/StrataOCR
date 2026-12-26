"""Wikisource importer pieces that need no network (ADR-0026)."""

from __future__ import annotations

import hashlib
import io
import json

import cv2
import numpy as np
import pytest
from PIL import Image

from strataocr.core.errors import ValidationFailed
from strataocr.data.validate import validate_dataset
from strataocr.data.wikisource import (
    ImportReport,
    _file_license,
    blocked_books,
    book_key,
    page_lines,
    parse_page_number,
    write_dataset,
)
from strataocr.data.wikisource_training import (
    MIN_BOOKS,
    assign_splits,
    import_training_language,
    kept_splits,
    page_image_url,
    title_batches,
    wikitext_lines,
)

HTML = (
    '<div class="mw-content-ltr mw-parser-output" lang="hi" dir="ltr">'
    '<div class="prp-page-qualityheader quality4">यह पृष्ठ प्रमाणित है।</div>'
    '<div class="pagetext"><div class="mw-parser-output"><p>(८८)<br>सकता।&#160;जो  निंदक<sup class="reference">'
    '[1]</sup> अविचार&shy;से</p><span class="mw-editsection">[edit]</span><style>.x{color:red}</style>'
    '<p>दूसरी पंक्ति</p><div style="display: none">hidden</div></div></div></div>'
)


def test_page_lines_extracts_visible_body_text_only():
    assert page_lines(HTML) == ["(८८)", "सकता। जो निंदक अविचारसे", "दूसरी पंक्ति"]


def test_font_size_codes_of_a_template_are_not_text():
    assert page_lines("<p>fs125కూచిపూడి వారి</p><p>fs100 (1922)</p><p>fs150</p><p>a fs125 b</p>") == [
        "కూచిపూడి వారి", "(1922)", "a fs125 b"]


def test_printed_footnotes_stay_and_their_marks_go():
    """The list is class "references", its texts "reference-text"; "reference" alone is the mark in the running text."""
    body = ('<div class="pagetext"><p>The density of population<sup id="cite_ref-1" class="reference"><a href="#n">[1]'
            '</a></sup> varies.<span class="reference plainlinks">[2]</span></p><div class="mw-references-wrap">'
            '<ol class="references"><li id="n"><span class="mw-cite-backlink"><a href="#cite_ref-1">↑</a></span> '
            '<span class="reference-text">Gilman, <i>Socialism</i>, p. 30.</span></li></ol></div>'
            '<p class="noprint">hidden</p></div>')
    assert page_lines(body) == ["The density of population varies.", "Gilman, Socialism, p. 30."]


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


def test_training_set_is_public_domain_only_and_allowed_for_training(tmp_path):
    rec = _record(tmp_path, "hi", "यह एक पुरानी किताब है", "hi:Kitab.pdf", "a")
    rec["meta"]["scan_license"] = "public domain"
    man = write_dataset(tmp_path, {"train": [rec], "validation": []}, [], "train-set", "0.1.0", training=True)
    assert validate_dataset(man, purpose="training-commercial").passed
    assert "approved by the repository owner" in man.read_text(encoding="utf-8")
    rec["meta"]["scan_license"] = "CC-BY-4.0"
    with pytest.raises(ValidationFailed, match="public-domain scans only"):
        write_dataset(tmp_path, {"train": [rec]}, [], "train-set", "0.1.0", training=True)


def test_evaluation_books_are_blocked_by_title(tmp_path):
    assert book_key("Godan (1936), Vol. 2.pdf") == book_key("Godan Vol 3.djvu")
    assert book_key("गोदान.pdf") != book_key("गबन.pdf")
    rec = _record(tmp_path, "hi", "यह एक पुरानी किताब है", "hi:Godan 1.pdf", "a")
    rec["meta"]["scan_file"] = "Godan 1.pdf"
    man = write_dataset(tmp_path, {"validation": [rec]}, [], "eval-set", "0.1.0")
    assert blocked_books(man) == {"godan"}
    with pytest.raises(ValidationFailed, match="leave out"):
        import_training_language("hi", tmp_path, tmp_path / "c", 1, 1, set())


BOOKS = [f"Book of {a}{b}ing.pdf" for a in "bcdfghklm" for b in ("ann", "ell", "ill", "oon", "umm")]


def test_new_books_do_not_move_the_others_to_another_split():
    """The old rule was the position of a book: one book more moved every later one."""
    sides, note = assign_splits("en", BOOKS, {})
    assert note is None and 1 <= list(sides.values()).count("validation") <= 6
    for k in range(len(BOOKS)):
        fewer, _ = assign_splits("en", BOOKS[:k] + BOOKS[k + 1:], {})
        moved = {f for f in fewer if fewer[f] != sides[f]}
        assert not moved or sides[BOOKS[k]] == "validation"  # only a language left without one takes another book


def test_earlier_splits_are_carried_forward(tmp_path):
    sides, _ = assign_splits("en", BOOKS, {})
    turned = {f"en:{f}": "train" if s == "validation" else "validation" for f, s in sides.items()}
    assert assign_splits("en", BOOKS, turned)[0] == {f: turned[f"en:{f}"] for f in BOOKS}
    assert assign_splits("en", BOOKS, {k.replace("en:", "hi:"): v for k, v in turned.items()})[0] == sides

    def earlier(name, **books):
        root = tmp_path / name
        root.mkdir()
        recs = {split: [_record(root, "hi", "यह एक पुरानी किताब है", f"hi:{b}.pdf", f"{name}{b}") for b in names]
                for split, names in books.items()}
        return write_dataset(root, recs, [], "train-set", "0.1.0", training="test" not in books)

    one, two = earlier("one", train=["A"], validation=["B", "C"]), earlier("two", train=["B"], validation=["A", "D"])
    want = {"hi:A.pdf": "train", "hi:B.pdf": "train", "hi:C.pdf": "validation", "hi:D.pdf": "validation"}
    assert kept_splits([one, two]) == want == kept_splits([two, one])  # "train" wins in either order
    assert kept_splits([]) == {}
    with pytest.raises(ValidationFailed, match="test split"):
        kept_splits([earlier("evaluation", validation=["E"], test=["F"])])


def test_volumes_of_one_title_stay_together():
    volumes = [f"Session Laws, vol. {k}.pdf" for k in range(1, 5)]
    sides, _ = assign_splits("en", [*BOOKS, *volumes], {})
    assert len({sides[v] for v in volumes}) == 1
    for split in ("train", "validation"):  # a new volume goes where the known ones are
        sides, _ = assign_splits("en", [*BOOKS, *volumes], {f"en:{volumes[0]}": split})
        assert {sides[v] for v in volumes} == {split}
    known = {f"en:{volumes[0]}": "validation", f"en:{volumes[1]}": "train"}
    assert assign_splits("en", volumes, known)[0] == {volumes[0]: "validation", **dict.fromkeys(volumes[1:], "train")}
    digits = [f"33A1{k:03d}.pdf" for k in range(400)]  # the letters of a catalogue number are no title
    assert set(assign_splits("en", digits, {})[0].values()) == {"train", "validation"}


def test_a_language_with_enough_books_gets_a_validation_book():
    train = [f for f, s in assign_splits("en", BOOKS, {})[0].items() if s == "train"]
    for n in range(MIN_BOOKS, len(train)):  # the hash alone holds none of these out
        sides, note = assign_splits("en", train[:n], {})
        assert note is None and list(sides.values()).count("validation") == 1
    sides, note = assign_splits("en", train[:MIN_BOOKS - 1], {})
    assert set(sides.values()) == {"train"} and "only 10 books" in note
    sides, note = assign_splits("en", train, {f"en:{f}": "train" for f in train})
    assert set(sides.values()) == {"train"} and "already in training" in note
    laws = [f"Session Laws, vol. {k}.pdf" for k in range(30)]
    sides, _ = assign_splits("en", [*train, *laws], {})
    assert {sides[f] for f in laws} == {"train"}  # too much of the language to be held out
    sides, _ = assign_splits("en", [*train, *laws], {f"en:{laws[0]}": "validation"})  # also after one volume was
    assert sides[laws[0]] == "validation" and {sides[f] for f in laws[1:]} == {"train"}


def test_kept_splits_are_only_for_training_sets(tmp_path, capsys):
    from strataocr.cli.main import main

    assert main(["dataset", "import-wikisource", "--out", str(tmp_path / "o"), "--keep-splits-from", "m.yaml"]) != 0
    assert "--training" in capsys.readouterr().err and not (tmp_path / "o").exists()


def test_wikitext_keeps_printed_words_and_marks_doubtful_ones():
    src = ("<noinclude><pagequality level='3' user='X' />{{rh|4|Title|}}</noinclude>{{c|{{larger|'''Chapter I'''}}}}\n"
           ":It was {{SIC|teh|the}} [[w:Dog|dog]] of&nbsp;Mr. [[Smith]].<ref>A ''note''.</ref> {{gap}}So lo{{ls}}t, "
           "10<sup>th</sup><!-- x -->\n{|\n|-\n| align=left | one || two\n|}\n"
           "[[Category:Dogs]] {{float right|2em|end}}")
    assert wikitext_lines(src) == ["Chapter I", "It was * * of Mr. Smith. So * *", "one two", "* end", "A note."]


def test_title_batches_respect_both_limits():
    assert [len(b) for b in title_batches(["a"] * 120)] == [50, 50, 20]
    assert [len(b) for b in title_batches(["क" * 300] * 5)] == [2, 2, 1]


def test_page_image_address_comes_from_the_first_page():
    first = "https://upload.wikimedia.org/x/thumb/a/ab/B.pdf/page1-960px-B.pdf.jpg?utm=1"
    assert page_image_url(first, 12, 1280) == "https://upload.wikimedia.org/x/thumb/a/ab/B.pdf/page12-1280px-B.pdf.jpg"
    assert page_image_url("https://upload.wikimedia.org/x/a/ab/B.png", 1, 960) is None


def test_training_import_filters_books(tmp_path, monkeypatch):
    """Evaluation books, freely licensed scans, unknown licences and unproofread pages never reach the training set."""
    from strataocr.data import wikisource as w

    calls = []

    def api(self, **p):
        calls.append(p)
        if p.get("meta"):
            return {"query": {"proofreadnamespaces": {"page": {"id": 104}},
                              "proofreadqualitylevels": [{"id": 3, "category": "P"}, {"id": 4, "category": "V"}]}}
        if p.get("list"):
            books = (["Godan 2.pdf", "Free.pdf", "Cc.pdf"] if p["cmtitle"].endswith("V")
                     else ["Once.pdf", "Odd.pdf", "Stale.pdf"])
            return {"query": {"categorymembers": [{"title": f"पृष्ठ:{b}/७"} for b in books]}}
        titles = p["titles"].split("|")
        if p["prop"] == "revisions":
            return {"query": {"pages": [{"title": t, "revisions": [{"revid": 5, "slots": {"main": {"content":
                f'<noinclude><pagequality level="{1 if "Stale" in t else 3}" user="" /></noinclude>'
                + "यह एक पुरानी किताब है। " * 6}}}]} for t in titles]}}
        lic = {"File:Cc.pdf": ("cc-by-4.0", "True"), "File:Odd.pdf": ("", "True")}
        return {"query": {"pages": [{"title": t, "imageinfo": [{
            "width": 960, "mime": "application/pdf",
            "thumburl": "https://upload.wikimedia.org/thumb/x.pdf/page1-960px-x.pdf.jpg",
            "extmetadata": {"License": {"value": lic.get(t, ("pd", ""))[0]},
                            "Copyrighted": {"value": lic.get(t, ("", "False"))[1]}}}]} for t in titles]}}

    monkeypatch.setattr(w.WikiClient, "api", api)
    jpg = cv2.imencode(".jpg", np.full((1400, 960), 255, np.uint8))[1].tobytes()
    urls = []
    monkeypatch.setattr(w.WikiClient, "download", lambda self, url: urls.append(url) or jpg)
    splits, rep = import_training_language("hi", tmp_path, tmp_path / "c", 10, 5, {"godan"})
    assert {r["meta"]["scan_file"] for r in splits["train"]} == {"Free.pdf", "Once.pdf"}
    assert all("/page7-960px-" in u for u in urls)
    assert rep.rejected["evaluation_book"] == 1 and rep.rejected["not_public_domain"] == 2
    assert rep.rejected["not_proofread_now"] == 1
    assert rep.note and "only 2 books" in rep.to_dict()["note"]
    kept, _ = import_training_language("hi", tmp_path, tmp_path / "c", 10, 5, {"godan"},
                                       earlier={"hi:Once.pdf": "validation"})
    assert {k: {r["meta"]["scan_file"] for r in v} for k, v in kept.items()} == {
        "train": {"Free.pdf"}, "validation": {"Once.pdf"}}
    assert len(calls) == 10  # per import: one for the wiki, one per quality level, one for all scans, one for all texts
