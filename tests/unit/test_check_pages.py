"""Second evaluation set made from the held-out pages of the training imports (scripts/build_check_set.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.data.check_pages import KEPT, build_check_set, group_scores, pick, printed_lines
from strataocr.data.manifest import load_manifest
from strataocr.data.validate import validate_dataset
from strataocr.data.wikisource import ImportReport, load_review, write_dataset

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("markup, lines", [
    ('<noinclude><pagequality level="4" user="X" />{{rh|12|\'\'A TALE\'\'|}}</noinclude>He came{{gap}}home.',
     ["12 A TALE", "He came home."]),
    ("{{RunningHeader|left=|center=A TALE|right=13}}\n{{c|{{larger|PART II}}}}", ["A TALE 13", "PART II"]),
    ("{{rvh|14|A TALE}}\n{{rvh|15|A TALE}}", ["14 A TALE", "A TALE 15"]),
    ("the {{SIC|hous|house}} of [[Author:John|John]]<br/>stands", ["the hous of John", "stands"]),
    ("{|\n|-\n| style=\"x\" | one || two\n|}", ["one two"]),
    ("the stroke | is printed\n________", ["the stroke | is printed"]),
])
def test_printed_text_keeps_header_and_footer(markup, lines):
    assert printed_lines(markup) == (lines, set())


@pytest.mark.parametrize("markup, doubt", [
    ("a {{illegible}} word", "template illegible"), ("word<ref>a note</ref>", "footnote"),
    ("x<sup>2</sup>", "raised or lowered text"), ("[[File:Map.jpg|a map]]", "picture"),
    ("a {{c|word", "broken markup"), ("the end /poem>", "broken markup"), ("<blink>x</blink>", "unknown tag"),
    ("{{rh|Left|Center|Right}}", "unfilled header"),
    ("<noinclude></noinclude>\ufeff________________\ntext", "raw OCR text"),
])
def test_uncertain_print_is_a_doubt(markup, doubt):
    assert printed_lines(markup)[1] == {doubt}


BODY = {k: " ".join(f"{k}{a}{b}" for a in "abcde" for b in "fghij") for k in ("p", "q", "r", "s", "t", "u", "v")}


@pytest.fixture
def world(tmp_path):
    """One training import with its cache. Pages: (split, scan file, text, markup)."""
    pages = [
        ("train", "Known Tale, vol. 1.pdf", BODY["p"], ""),
        ("train", "Reprint.pdf", BODY["q"], ""),
        ("validation", "New Tale.pdf", BODY["r"], "{{rh|7|NEW TALE|}}\n" + BODY["r"]),
        ("validation", "Old Friend.pdf", BODY["s"], BODY["s"]),  # tuned on its other page
        ("validation", "Old Friend.pdf", BODY["t"], BODY["t"] + "<ref>note</ref>"),
        ("validation", "Known Tale, vol. 2.pdf", BODY["u"], BODY["u"]),
        ("validation", "Another Title.pdf", BODY["q"], BODY["q"]),  # the text of a training book
        ("validation", "Shifted.pdf", BODY["v"], BODY["v"]),
    ]
    root, cache = tmp_path / "source", tmp_path / "cache"
    records: dict[str, list[dict]] = {"train": [], "validation": []}
    answer = []
    for n, (split, scan, text, markup) in enumerate(pages):
        image = root / f"images/en/{n}.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (300, 400), 200 + n).save(image)
        title = f"Page:{scan}/{n}"
        records[split].append({
            "id": f"ws-en-{n}", "image": f"images/en/{n}.png", "sha256": sha256_file(image), "width": 300,
            "height": 400, "language": "en", "lines": [text],
            "meta": {"cluster": f"en:{scan}", "scan_file": scan, "page_title": title, "revision_id": n + 100,
                     "proofread_quality": 3, "scan_license": "public domain", "history_url": "h",
                     "scan_file_url": "u"}})
        answer.append({"title": title, "revisions": [
            {"revid": n + 100, "slots": {"main": {"content": markup}}}]})
    host = cache / "en.wikisource.org" / "ab"
    host.mkdir(parents=True)
    (host / "answer").write_text(json.dumps({"query": {"pages": answer}}), encoding="utf-8")
    (host / "image").write_bytes(b"\x89PNG")
    return write_dataset(root, records, [ImportReport("en")], "strata-train-x", "0.1.0", training=True), cache, tmp_path


def _pages(manifest: Path) -> dict[str, dict]:
    rows = (manifest.parent / "validation.jsonl").read_text("utf-8").splitlines()
    return {r["id"]: r for r in map(json.loads, rows)}


def _rejected(manifest: Path) -> dict[str, int]:
    return {k: v for k, v in json.loads(load_manifest(manifest).notes)["import"][0]["rejected"].items() if v}


def test_check_set_is_for_evaluation_only_and_marks_tuned_books(world):
    source, cache, tmp = world
    readings = tmp / "report.json"
    readings.write_text(json.dumps({"per_page": [{"id": "ws-en-3", "char_err": 40, "chars": 100},
                                                 {"id": "ws-en-7", "char_err": 90, "chars": 100}]}), encoding="utf-8")
    out = build_check_set([source], cache, tmp / "set", "strata-check-x", "0.1.0", tuned={"ws-en-4"},
                          readings=[readings])
    pages = _pages(out)
    assert set(pages) == {"ws-en-2", "ws-en-3", "ws-en-5"}
    assert _rejected(out) == {"doubtful: footnote": 1, "text_in_training": 1, "text_differs_from_reading:ws-en-7": 1}
    assert pages["ws-en-2"]["lines"][0] == "7 NEW TALE"
    flags = ("title_in_training", "book_tuned", "page_tuned", "page_read")
    assert [[pages[i]["meta"][f] for f in flags] for i in sorted(pages)] == [
        [False, False, False, False], [False, True, False, True], [True, False, False, False]]
    assert validate_dataset(out, purpose="evaluation").passed
    assert not validate_dataset(out, purpose="training-commercial").passed
    assert set(load_manifest(out).splits) == {"validation"}  # nothing a trainer could learn from

    report = {"per_page": [{"id": i, "language": "en", "cluster": r["meta"]["cluster"], "char_err": n, "chars": 100,
                            "graph_err": n, "graphs": 100} for n, (i, r) in enumerate(sorted(pages.items()), 1)]}
    scores = group_scores(out, report)
    assert {k: (v["pages"], round(v["cer"], 4)) for k, v in scores.items()} == {
        "all": (3, 0.02), "en": (3, 0.02), "new books": (2, 0.02), "title not in training": (2, 0.015),
        "new books, title not in training": (1, 0.01), "header in text": (3, 0.02)}
    with pytest.raises(ValidationFailed):
        group_scores(out, {"per_page": report["per_page"][:2]})


def test_review_leaves_out_books_and_keeps_right_pages_with_bad_readings(world):
    source, cache, tmp = world
    readings, review = tmp / "report.json", tmp / "review.yaml"
    readings.write_text(json.dumps({"per_page": [{"id": "ws-en-7", "char_err": 90, "chars": 100}]}), encoding="utf-8")
    review.write_text(yaml.safe_dump({"exclude": {"en": {
        "ws-en-7": "text_matches_scan", "Old Friend.pdf": "wrong_page", "New Tale.pdf": "header_missing"}}}),
        encoding="utf-8")
    out = build_check_set([source], cache, tmp / "set", "strata-check-x", "0.1.0", tuned={"ws-en-4"},
                          readings=[readings], review=review)
    pages = _pages(out)
    assert {i: r["meta"]["header_missing"] for i, r in pages.items()} == {
        "ws-en-2": True, "ws-en-5": False, "ws-en-7": False}
    assert _rejected(out) == {"excluded_by_review:wrong_page": 2, "text_in_training": 1}


def test_tuning_pages_must_be_named(world):
    source, cache, tmp = world
    with pytest.raises(ValidationFailed):
        build_check_set([source], cache, tmp / "set", "strata-check-x", "0.1.0")


def test_books_take_turns_and_namesakes_of_training_books_come_last():
    def page(i, book, known=False, tuned=False, quality=3):
        return {"id": i, "meta": {"cluster": book, "title_in_training": known, "book_tuned": tuned,
                                  "page_tuned": False, "page_read": False, "proofread_quality": quality}}

    rows = [page("a1", "a", tuned=True), page("a2", "a", tuned=True, quality=4), page("b1", "b"), page("b2", "b"),
            page("c1", "c", known=True)]
    assert [r["id"][0] for r in pick(rows, 9)] == ["b", "a", "b", "a", "c"]
    assert [r["id"] for r in pick(rows, 2)][1] == "a2"


def test_check_set_review_file_is_well_formed():
    excluded, sha = load_review(ROOT / "configs/datasets/wikisource-check-review.yaml")
    assert sha and set(excluded) <= {"bn", "en", "gu", "hi", "kn", "ml", "mr", "pa", "ta", "te"}
    assert {r for v in excluded.values() for r in v.values()} <= {
        "handwriting", "not_transcription", "wrong_page", "unproofed_text", "spaces_not_printed", "missing_text", *KEPT}
