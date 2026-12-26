"""Alignment of our reader's words with a human transcription (ADR-0042)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import ClassVar

import cv2
import numpy as np
import pytest
import yaml

from strataocr.core.errors import IntegrityError, ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.data.page_alignment import (
    align_words,
    build_crops,
    cut_pages,
    evaluation_grams,
    page_ids,
    printed_quotes,
    shares_text,
)
from strataocr.data.validate import validate_dataset
from strataocr.data.wikisource import blocked_books, write_dataset

REF = ["the", "quick", "brown", "fox", "jumps", "over", "the", "lazy", "dog", "near", "the", "river", "bank", "today"]


def test_misread_words_get_the_transcribed_word():
    hyp = [{"brown": "brovvn", "lazy": "lary"}.get(w, w) for w in REF]
    pairs = align_words(REF, hyp)
    assert pairs == [(i, i) for i in range(len(REF))]


def test_joined_split_and_unrelated_words_are_left_out():
    joined = [*REF[:3], "foxjumps", *REF[5:]]
    assert not {3, 4} & {i for i, _ in align_words(REF, joined)}
    split = [*REF[:2], "bro", "wn", *REF[3:]]
    assert 2 not in {i for i, _ in align_words(REF, split)}
    other = [*REF[:3], "1234567", *REF[4:]]
    assert 3 not in {i for i, _ in align_words(REF, other)}


def test_words_whose_edge_marks_differ_are_left_out():
    """The mark may be missing from the crop, or belong to the neighbour: the label would be wrong."""
    ref = [*REF[:3], "मिली।", "(fox)", *REF[4:]]
    assert 3 not in {i for i, _ in align_words(ref, [*REF[:3], "मिली", "(fox)", *REF[4:]])}
    assert 4 in {i for i, _ in align_words(ref, [*REF[:3], "मिली।", "(fax)", *REF[4:]])}


def test_text_outside_anchors_and_badly_read_pages_give_nothing():
    pairs = align_words(REF, ["tha", *REF[1:-1], "todoy"])  # both ends have an anchor on one side only
    assert pairs[0][0] == 1 and pairs[-1][0] == len(REF) - 2
    assert align_words(REF, ["x"] * 10 + REF[:2]) == []
    assert align_words([], ["a"]) == []


def test_curly_quotes_in_print_are_kept():
    assert printed_quotes('"Do', "“Da") == "“Do"
    assert printed_quotes("'a\"", "‘o”") == "‘a”"
    assert printed_quotes('"Do"', '"Do"') == '"Do"' and printed_quotes("don't", "don’t") == "don't"


def _pages(tmp_path, training=True, name="pages", text=None, **meta):
    root = tmp_path / name
    recs = {}
    for split, book in (("train", "A.pdf"), ("validation", "B.pdf")):
        (root / "images" / split).mkdir(parents=True)
        img = np.random.default_rng(len(book) + len(split)).integers(0, 255, (400, 900), np.uint8)
        rel = f"images/{split}/p.png"
        cv2.imwrite(str(root / rel), img)
        from strataocr.core.hashing import sha256_file
        recs[split] = [{"id": f"en-{split}", "image": rel, "sha256": sha256_file(root / rel), "language": "en",
                        "lines": [text or " ".join(REF)], "width": 900, "height": 400,
                        "meta": {"cluster": f"en:{book}", "scan_license": "public domain", "page_url": "u",
                                 "scan_file": book, **meta}}]
    return write_dataset(root, recs, [], "pages", "0.1.0", training=training)


def _heldout(tmp_path, text="an unrelated page that nobody has ever seen before now"):
    return _pages(tmp_path, training=False, name="heldout", text=text)


class FakePipe:
    recognizer = SimpleNamespace(tok=SimpleNamespace(unknown_chars=lambda t: ["z"] if "z" in t else []))
    rec_ref = det_ref = SimpleNamespace(version="x")
    partner_refs: ClassVar[dict] = {}

    def __init__(self, rotation=0):
        self.rotation = rotation

    def process_bytes(self, data):
        words = [SimpleNamespace(text="brovvn" if w == "brown" else w,
                                 polygon=[(10 + 60 * k, 50), (60 + 60 * k, 50), (60 + 60 * k, 80), (10 + 60 * k, 80)])
                 for k, w in enumerate(REF)]
        line = SimpleNamespace(words=words, rotation=0)
        block = SimpleNamespace(lines=[line])
        return SimpleNamespace(pages=[SimpleNamespace(error=None, rotation_applied=self.rotation,
                                                      blocks=[block, SimpleNamespace(lines=[])])])


def test_crops_validate_for_training_and_keep_credit(tmp_path):
    held = _heldout(tmp_path)
    man = build_crops(_pages(tmp_path), tmp_path / "crops", FakePipe(), "crops", "0.1.0", max_words=5,
                      evaluation_manifest=held)
    rep = validate_dataset(man, purpose="training-commercial")
    assert rep.passed, rep.issues
    rows = [json.loads(x) for x in (man.parent / "train.jsonl").read_text("utf-8").splitlines()]
    assert len(rows) == 5 and "brown" in {r["text"] for r in rows}  # misread words are kept first
    assert "brovvn" not in {r["text"] for r in rows}
    credit = [json.loads(x) for x in (man.parent / "attribution.jsonl").read_text("utf-8").splitlines()]
    assert {c["page"] for c in credit} == {"en-train", "en-validation"} and credit[0]["page_url"] == "u"
    again = build_crops(man.parent.parent / "pages" / "manifest.yaml", tmp_path / "again", FakePipe(), "crops", "0.1.0",
                        max_words=5, evaluation_manifest=held)
    assert (again.parent / "train.jsonl").read_bytes() == (man.parent / "train.jsonl").read_bytes()


def test_words_without_a_token_are_left_out(tmp_path):
    man = build_crops(_pages(tmp_path), tmp_path / "crops", FakePipe(), "crops", "0.1.0",
                      evaluation_manifest=_heldout(tmp_path))
    texts = {json.loads(x)["text"] for x in (man.parent / "train.jsonl").read_text("utf-8").splitlines()}
    assert "lazy" not in texts and "river" in texts


def test_deskewed_pages_are_kept(tmp_path):
    man = build_crops(_pages(tmp_path), tmp_path / "crops", FakePipe(2.5), "crops", "0.1.0",
                      evaluation_manifest=_heldout(tmp_path))
    assert (man.parent / "train.jsonl").read_text("utf-8").strip()


def test_refused_pages_and_datasets(tmp_path):
    held = _heldout(tmp_path)
    with pytest.raises(ValidationFailed, match="page_turned"):
        build_crops(_pages(tmp_path), tmp_path / "c", FakePipe(90), "crops", "0.1.0", evaluation_manifest=held)
    with pytest.raises(ValidationFailed, match="validates for training"):
        build_crops(held, tmp_path / "d", FakePipe(), "crops", "0.1.0", evaluation_manifest=held)


def test_pages_with_evaluation_text_are_refused(tmp_path):
    """The same text under another book title, with other punctuation, is still the same text."""
    held = _heldout(tmp_path, text="Chapter 1. " + ", ".join(REF) + ".")
    with pytest.raises(ValidationFailed, match="evaluation_text"):
        build_crops(_pages(tmp_path), tmp_path / "c", FakePipe(), "crops", "0.1.0", evaluation_manifest=held)


def test_shared_text_is_a_share_of_the_page():
    held_out = {tuple("abcd"), tuple("bcde")}
    assert shares_text(["a, b c", "d e"], held_out) and not shares_text(["a b c"], held_out)
    filler = " ".join(f"w{k}" for k in range(60))
    assert not shares_text([f"a b c d {filler}"], held_out)  # one common phrase is not the same text


def test_a_damaged_evaluation_set_is_refused(tmp_path):
    pages, held = _pages(tmp_path), _heldout(tmp_path)
    (held.parent / "train.jsonl").write_text("", "utf-8")
    for guard in (blocked_books, evaluation_grams, page_ids):
        with pytest.raises(IntegrityError, match="train annotations"):
            guard(held)
    with pytest.raises(IntegrityError):
        build_crops(pages, tmp_path / "c", FakePipe(), "crops", "0.1.0", evaluation_manifest=held)


@pytest.mark.parametrize("char", ["\u2028", "\u2029", "\u0085"])
def test_line_separators_inside_a_value_do_not_end_a_row(tmp_path, char):
    """JSON may hold them unescaped, and the validator accepts them in the credits of a scan."""
    author = {"scan_author": f"First{char}Second"}
    pages = _pages(tmp_path, **author)
    held = _pages(tmp_path, training=False, name="heldout", text="an unrelated page nobody has ever seen", **author)
    assert blocked_books(held) == {"a", "b"} and page_ids(held) == {"en-train", "en-validation"}
    assert ("an", "unrelated", "page", "nobody") in evaluation_grams(held)
    man = build_crops(pages, tmp_path / "crops", FakePipe(), "crops", "0.1.0", evaluation_manifest=held)
    assert cut_pages(man) == {"en-train", "en-validation"}


def test_only_pages_that_gave_crops_are_skipped_in_a_later_round(tmp_path):
    pages, held = _pages(tmp_path), _heldout(tmp_path)

    class TurnsTheFirstPage(FakePipe):
        calls = 0

        def process_bytes(self, data):
            self.calls += 1
            self.rotation = 90 if self.calls == 1 else 0
            return super().process_bytes(data)

    first = build_crops(pages, tmp_path / "a", TurnsTheFirstPage(), "crops", "0.1.0", evaluation_manifest=held)
    assert cut_pages(first) == {"en-validation"}  # the train page was rejected
    second = build_crops(pages, tmp_path / "b", FakePipe(), "crops", "0.1.0", evaluation_manifest=held,
                         skip_manifests=[first])
    assert cut_pages(second) == {"en-train"}
    with pytest.raises(ValidationFailed, match="done_earlier"):
        build_crops(pages, tmp_path / "c", FakePipe(), "crops", "0.1.0", evaluation_manifest=held,
                    skip_manifests=[first, second])
    with pytest.raises(ValidationFailed, match="not a word-crop dataset"):  # a page set says nothing about crops
        build_crops(pages, tmp_path / "d", FakePipe(), "crops", "0.1.0", evaluation_manifest=held,
                    skip_manifests=[pages])


def test_a_book_in_two_splits_is_leakage(tmp_path):
    """The book is stored as meta.cluster; the declared source_document isolation must still be checked."""
    man = build_crops(_pages(tmp_path), tmp_path / "crops", FakePipe(), "crops", "0.1.0",
                      evaluation_manifest=_heldout(tmp_path))
    assert not [i for i in validate_dataset(man).issues if "source_document" in i.code + i.message]
    doc = yaml.safe_load(man.read_text("utf-8"))
    books = {}
    for split, entry in doc["splits"].items():
        path = man.parent / entry["annotations"]
        rows = [json.loads(x) for x in path.read_text("utf-8").splitlines()]
        books[split] = {r["meta"]["cluster"] for r in rows}
        for r in rows:
            r["meta"]["cluster"] = "same-book"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
        entry["sha256"] = sha256_file(path)
    assert books["train"].isdisjoint(books["validation"])
    man.write_text(yaml.safe_dump(doc, allow_unicode=True), "utf-8")
    rep = validate_dataset(man)
    assert not rep.passed and "leakage_source_document" in {i.code for i in rep.errors}
