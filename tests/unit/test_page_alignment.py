"""Alignment of our reader's words with a human transcription (ADR-0042)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from strataocr.core.errors import ValidationFailed
from strataocr.data.page_alignment import align_words, build_crops, printed_quotes
from strataocr.data.validate import validate_dataset
from strataocr.data.wikisource import write_dataset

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


def _pages(tmp_path, training=True, name="pages", text=None):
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
                                 "scan_file": book}}]
    return write_dataset(root, recs, [], "pages", "0.1.0", training=training)


def _heldout(tmp_path, text="an unrelated page that nobody has ever seen before now"):
    return _pages(tmp_path, training=False, name="heldout", text=text)


class FakePipe:
    recognizer = SimpleNamespace(tok=SimpleNamespace(unknown_chars=lambda t: ["z"] if "z" in t else []))
    rec_ref = det_ref = SimpleNamespace(version="x")
    partner_ref = None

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
