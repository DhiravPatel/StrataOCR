"""Training strips: words of one line cut from the page as one image (data/word_strips.py, ADR-0051)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from strataocr.cli.main import build_parser
from strataocr.core.errors import IntegrityError, ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.data.manifest import DatasetManifest, dump_manifest
from strataocr.data.validate import validate_dataset
from strataocr.data.word_strips import (
    MAX_WORDS,
    build_strips,
    find_crops,
    letters,
    page_strips,
    print_between,
    split_line,
    text_places,
)
from strataocr.pipeline.ocr import crop_word
from strataocr.recognition.tokenizer import load_tokenizer
from strataocr.training.data import LineDataset, batch_width, ctc_feasible
from tests.conftest import REPO

LINES = ["the quick brown fox jumps", "over the lazy dogs near", "river banks while seven geese"]
WORDS = " ".join(LINES).split()
VOCABULARY = REPO / "configs/recognition/vocab-v1.json"


def _page(lines, seed=0):
    """A printed page and the box of each word."""
    img = np.full((400, 900), 235, np.uint8)
    img = (img + np.random.default_rng(seed).integers(0, 12, img.shape)).astype(np.uint8)
    boxes = []
    for r, line in enumerate(lines):
        x, y = 30, 80 * r + 80
        for w in line.split():
            (tw, th), base = cv2.getTextSize(w, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
            cv2.putText(img, w, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 20, 2)
            boxes.append(np.array([(x, y - th - 2), (x + tw, y - th - 2), (x + tw, y + base), (x, y + base)], float))
            x += tw + 24
    return img, boxes


def _crop(img, box):
    """As ``align-pages`` cuts it: a margin above and below only."""
    return crop_word(img, box, 0.25, 0.0, upright=True)


def _strips(keep, text=WORDS, lines=LINES, seed=1):
    img, boxes = _page(lines)
    labels = " ".join(lines).split()
    return page_strips(img, [_crop(img, boxes[k]) for k in keep], [labels[k] for k in keep], text,
                       np.random.default_rng(seed))


def test_a_crop_is_found_where_it_was_cut():
    img, boxes = _page(LINES)
    turn = np.radians(1.0)
    leaning = boxes[2].mean(0) + (boxes[2] - boxes[2].mean(0)) @ np.array([[np.cos(turn), np.sin(turn)],
                                                                          [-np.sin(turn), np.cos(turn)]])
    wanted = [boxes[1], boxes[5], leaning]
    found = find_crops(img, [_crop(img, b) for b in wanted])
    for box, place in zip(wanted, found, strict=True):
        assert np.abs(place - box).max() < 1.5  # also at the sides, where the crop has no margin


SMALL = ["the cat and a dog came home", "his old hat was red", "we saw ten men run by", "one boy had no shoes"]


def _small_page():
    """Small even print, as on some digital pages of the training set: every line stands there three times."""
    img, boxes = np.full((420, 960), 255, np.uint8), []
    for r in range(12):
        x, y = 20 + 3 * r, 30 * r + 40
        for w in SMALL[r % 4].split():
            (tw, th), base = cv2.getTextSize(w, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.putText(img, w, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 20, 1, cv2.LINE_AA)
            boxes.append(np.array([(x, y - th - 1), (x + tw, y - th - 1), (x + tw, y + base), (x, y + base)], float))
            x += tw + 9
    return img, boxes


def test_a_word_printed_twice_is_never_put_in_the_wrong_place():
    img, boxes = _small_page()
    # paper and ink differ a little from place to place
    img = np.clip(img + np.random.default_rng(3).normal(0, 20, img.shape), 0, 255).astype(np.uint8)
    found = find_crops(img, [_crop(img, b + (0.4, 0.3)) for b in boxes])
    assert all(p is None or np.abs(p - b).max() < 2.5 for p, b in zip(found, boxes, strict=True))
    assert sum(p is not None for p in found) > 0.7 * len(boxes)
    even, boxes = _small_page()  # without any difference nobody can tell the places apart
    assert find_crops(even, [_crop(even, boxes[0])]) == [None]


def test_a_crop_of_another_page_is_not_found():
    img, _ = _page(LINES)
    other, boxes = _page(["zebra completely different"], seed=5)
    assert find_crops(img, [_crop(other, boxes[1]), np.full((40, 90), 255, np.uint8),
                            np.zeros((500, 2000), np.uint8)]) == [None, None, None]


def test_the_label_is_the_text_of_the_line():
    out, _ = _strips(range(len(WORDS)))
    labels = [" ".join(p.words) for _, p in out]
    assert labels and all(any(label in line for line in LINES) for label in labels)  # never over the end of a line
    assert all(2 <= len(p.words) <= MAX_WORDS for _, p in out)
    crops = [c for _, p in out for c in p.crops]
    assert len(crops) == len(set(crops))  # no word twice


def test_words_without_a_crop_come_from_the_transcription():
    out, _ = _strips([0, 2, 4])  # the ... brown ... jumps
    assert " ".join(out[0][1].words) in LINES[0] and len(out[0][1].words) >= 3
    # the transcription has fewer words there than the page: no label is made up
    assert _strips([0, 2], text=["the", "brown"])[0] == []
    # and here more words than are printed side by side
    assert _strips([0, 1], text=["the", "very", "quick"])[0] == []


def test_doubtful_words_end_a_strip():
    text = ["the", "qu*ck", *WORDS[2:]]
    assert _strips([0, 2], text=text)[0] == []


def test_labels_of_another_text_give_nothing():
    out, stats = _strips([0, 1, 2], text=["something", "else"])
    assert out == [] and stats["crops_of_other_text"] == 3


def test_places_of_a_repeated_word():
    assert text_places(["a", "c"], ["a", "b", "a", "c"]) == [[0, 2], [3]]
    assert text_places(["“a”"], ['"a"']) == [[0]]  # the label has the printed quotation marks
    assert text_places(["c", "a"], ["a", "c"]) is None


def test_width_of_vowel_signs():
    assert letters("काम") == 3 and letters("कुल") == 2 and letters("word") == 4


def test_words_of_two_columns_or_lines_are_no_neighbours():
    img, boxes = _page(LINES)
    assert print_between(img, boxes[0], boxes[1])[1] is False
    assert print_between(img, boxes[0], boxes[2])[1] is True  # a word is printed between them
    assert print_between(img, boxes[0], boxes[6]) is None and print_between(img, boxes[1], boxes[0]) is None
    assert _strips([0, 1], text=["left", "right"], lines=["left", "right"])[0] == []
    wide = [boxes[0], boxes[0] + (600, 0)]
    blank = np.full_like(img, 235)
    gap, inked, white = print_between(blank, *wide)
    assert gap > 2 and not inked and white


def test_strips_have_up_to_six_words_and_share_none():
    boxes = [np.array([[x, 0], [x + 8, 0], [x + 8, 10], [x, 10]], float) for x in range(0, 200, 10)]
    names, sizes = [f"w{k}" for k in range(20)], set()
    for seed in range(20):
        pieces = split_line(range(20), names, boxes, [[]] * 19, np.random.default_rng(seed))
        sizes |= {len(p.words) for p in pieces}
        assert [w for p in pieces for w in p.words] == names[:sum(len(p.words) for p in pieces)]
    assert sizes <= set(range(2, MAX_WORDS + 1)) and {2, MAX_WORDS} <= sizes


# ------------------------------------------------------------------------------------------------- whole datasets
def _write(root, rows_by_split, fmt, purpose=None):
    splits = {}
    for split, rows in rows_by_split.items():
        ann = root / f"{split}.jsonl"
        ann.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
        splits[split] = {"annotations": ann.name, "sha256": sha256_file(ann), "count": len(rows)}
    ok = "allowed"
    m = {"dataset": {"id": root.name, "name": "n", "version": "0.1.0", "description": "d", "maintainer": "m"},
         "origin": {"type": "public", "source_description": "test pages"},
         "license": {"spdx": "CC-BY-SA-4.0", "verified": True, "verified_by": "t", "evidence": "test",
                     "verified_on": "2026-12-25", "commercial_use": ok, "redistribution": ok, "derivatives": ok,
                     "model_weights_redistribution": purpose or ok, "attribution_required": True,
                     "attribution_text": "a", "license_url": "https://creativecommons.org/licenses/by-sa/4.0/"},
         "privacy": {"contains_personal_data": False, "consent_status": "not_applicable"},
         "tasks": ["recognition"], "languages": ["en"], "scripts": ["Latin"], "annotation": {"format": fmt},
         "split_policy": {"description": "d", "isolate_by": ["source_document"]}, "splits": splits}
    path = root / "manifest.yaml"
    path.write_text(dump_manifest(DatasetManifest.model_validate(m)), "utf-8")
    return path


def _dataset(root, pages):
    """A page-text set and the word crops of it. ``pages``: (id, split, book, lines)."""
    page_rows, word_rows, credits = {}, {}, []
    src, words = root / "pages", root / "words"
    (src / "images").mkdir(parents=True)
    (words / "images").mkdir(parents=True)
    for n, (pid, split, book, lines) in enumerate(pages):
        img, boxes = _page(lines, seed=n)
        rel = f"images/{pid}.png"
        assert cv2.imwrite(str(src / rel), img)
        meta = {"cluster": f"en:{book}", "scan_file": book, "scan_license": "public domain",
                "page_url": f"https://example.org/{pid}", "revision_id": n}
        page_rows.setdefault(split, []).append(
            {"id": pid, "image": rel, "sha256": sha256_file(src / rel), "width": 900, "height": 400, "language": "en",
             "lines": lines, "meta": meta})
        credits.append({"page": pid, **meta})
        for k, (word, box) in enumerate(zip(" ".join(lines).split(), boxes, strict=True)):
            crop, rel = _crop(img, box), f"images/{pid}-{k:03d}.png"
            assert cv2.imwrite(str(words / rel), crop)
            word_rows.setdefault(split, []).append(
                {"id": f"{split}-{pid}-{k:03d}", "image": rel, "sha256": sha256_file(words / rel), "text": word,
                 "language": "en", "width": crop.shape[1], "height": crop.shape[0],
                 "meta": {"page": pid, "cluster": f"en:{book}"}})
    (words / "attribution.jsonl").write_text("".join(json.dumps(c) + "\n" for c in credits), "utf-8")
    return SimpleNamespace(root=root, pages=_write(src, page_rows, "strata-pagetext-jsonl"),
                           words=_write(words, word_rows, "strata-lines-jsonl"))


OTHER = [["seven wild horses", "crossed that wide plain", "before anybody woke"],
         ["cold winter mornings", "bring silent white frost", "upon every window"]]


def _evaluation(root, lines, book="Delta.pdf"):
    return _dataset(root, [("e1", "test", book, lines)]).pages


@pytest.fixture
def source(tmp_path):
    data = _dataset(tmp_path / "src", [("a1", "train", "Alpha.pdf", LINES), ("b1", "train", "Beta.pdf", OTHER[0]),
                                       ("c1", "validation", "Gamma.pdf", OTHER[1])])
    data.evaluation = _evaluation(tmp_path / "eval", ["completely unknown sentences", "stand here quite alone"])
    return data


def _build(data, out="out", evaluation=None, **kw):
    return build_strips(data.pages, [data.words], data.root / out, "strips-test", "0.1.0",
                        evaluation_manifests=evaluation or [data.evaluation], vocabulary=VOCABULARY, **kw)


def _rows(manifest, split):
    path = manifest.parent / f"{split}.jsonl"
    return [json.loads(x) for x in path.read_text("utf-8").splitlines()] if path.exists() else []


def test_the_set_validates_keeps_books_apart_and_loads(source):
    manifest = _build(source)
    report = validate_dataset(manifest, purpose="training-commercial")
    assert report.passed, report.errors
    train, held = _rows(manifest, "train"), _rows(manifest, "validation")
    assert {r["meta"]["cluster"] for r in train} == {"en:Alpha.pdf", "en:Beta.pdf"}
    assert {r["meta"]["cluster"] for r in held} == {"en:Gamma.pdf"}
    credits = (manifest.parent / "attribution.jsonl").read_text("utf-8").splitlines()
    assert {json.loads(x)["page"] for x in credits} == {"a1", "b1", "c1"}
    data = LineDataset(manifest, "train", load_tokenizer(VOCABULARY), 48, 1024)
    assert len(data) == len(train)
    for i, row in enumerate(train):
        sample = data[i]
        assert sample.text == row["text"] and " " in sample.text and sample.image.shape[0] == 48
        assert ctc_feasible(sample.target, sample.image.shape[1] // 4) and batch_width(sample.image.shape[1]) <= 1024


def test_books_of_an_evaluation_set_are_left_out(source, tmp_path):
    held = [source.evaluation, _evaluation(tmp_path / "e2", ["nothing like the rest", "of these pages"], "Alpha.pdf"),
            _evaluation(tmp_path / "e3", ["another unrelated short text", "for this check"], "Gamma.pdf")]
    manifest = _build(source, evaluation=held)
    assert {r["meta"]["cluster"] for r in _rows(manifest, "train")} == {"en:Beta.pdf"}
    assert not _rows(manifest, "validation")
    assert json.loads(yaml.safe_load(manifest.read_text("utf-8"))["notes"])["pages_skipped"] == {"evaluation_book": 2}


def test_pages_with_the_text_of_an_evaluation_page_are_left_out(source, tmp_path):
    manifest = _build(source, evaluation=[_evaluation(tmp_path / "e2", LINES)])
    assert {r["meta"]["cluster"] for r in _rows(manifest, "train")} == {"en:Beta.pdf"}


def test_a_book_that_another_set_holds_out_gives_nothing(source, tmp_path):
    """Two rounds of an import can put a book on different sides (``Trainer`` leaves it out of validation too)."""
    later = _dataset(tmp_path / "later", [("z1", "validation", "Alpha.pdf", OTHER[1])])
    manifest = build_strips(source.pages, [source.words, later.words], tmp_path / "o", "strips-test", "0.1.0",
                            evaluation_manifests=[source.evaluation], vocabulary=VOCABULARY)
    assert {r["meta"]["cluster"] for r in _rows(manifest, "train")} == {"en:Beta.pdf"}


def test_refused_input(source, tmp_path):
    with pytest.raises(ValidationFailed, match="need the evaluation sets"):
        build_strips(source.pages, [source.words], tmp_path / "o", "strips-test", "0.1.0", evaluation_manifests=[],
                     vocabulary=VOCABULARY)
    with pytest.raises(ValidationFailed, match="not a word-crop dataset"):
        build_strips(source.pages, [source.pages], tmp_path / "o", "strips-test", "0.1.0",
                     evaluation_manifests=[source.evaluation], vocabulary=VOCABULARY)
    with pytest.raises(ValidationFailed, match="validate for training"):  # evaluation data as the source
        build_strips(source.evaluation, [source.words], tmp_path / "o", "strips-test", "0.1.0",
                     evaluation_manifests=[source.evaluation], vocabulary=VOCABULARY)
    unclear = _write(source.pages.parent, {s: _rows(source.pages, s) for s in ("train", "validation")},
                     "strata-pagetext-jsonl", purpose="unknown")
    with pytest.raises(ValidationFailed, match="validate for training"):
        build_strips(unclear, [source.words], tmp_path / "o", "strips-test", "0.1.0",
                     evaluation_manifests=[source.evaluation], vocabulary=VOCABULARY)
    assert not (tmp_path / "o").exists()


def test_a_wrong_id_or_missing_credits_fail_before_any_page_is_cut(source, tmp_path):
    credits = source.words.parent / "attribution.jsonl"
    credits.write_text(credits.read_text("utf-8").split("\n", 1)[1], "utf-8")
    with pytest.raises(ValidationFailed, match="1 pages have no credits"):
        build_strips(source.pages, [source.words], tmp_path / "o", "strips-test", "0.1.0",
                     evaluation_manifests=[source.evaluation], vocabulary=VOCABULARY)
    with pytest.raises(ValueError, match="dataset.id"):
        build_strips(source.pages, [source.words], tmp_path / "o", "x", "0.1.0",
                     evaluation_manifests=[source.evaluation], vocabulary=VOCABULARY)
    assert not (tmp_path / "o").exists() and not (tmp_path / ".o.partial").exists()


def test_a_changed_page_image_is_refused(source):
    cv2.imwrite(str(source.pages.parent / "images/a1.png"), np.full((400, 900), 255, np.uint8))
    with pytest.raises(IntegrityError, match="does not match its record"):
        _build(source)


def _bytes(manifest):
    return {str(p.relative_to(manifest.parent)): p.read_bytes() for p in sorted(manifest.parent.rglob("*"))
            if p.is_file()}


def test_shards_hold_the_same_strips(source):
    manifest = _build(source)
    whole = {json.dumps(r) for s in ("train", "validation") for r in _rows(manifest, s)}
    parts = []
    for k in range(2):
        manifest = _build(source, f"part{k}", shard=(k, 2))
        parts += [json.dumps(r) for s in ("train", "validation") for r in _rows(manifest, s)]
    assert len(parts) == len(whole) and set(parts) == whole


SCRIPT = textwrap.dedent("""
    import sys
    from pathlib import Path
    from strataocr.data.word_strips import build_strips
    if __name__ == "__main__":
        pages, words, held, vocabulary, out, workers = sys.argv[1:]
        build_strips(Path(pages), [Path(words)], Path(out), "strips-test", "0.1.0", evaluation_manifests=[Path(held)],
                     vocabulary=Path(vocabulary), workers=int(workers))
""")


def test_the_same_bytes_in_every_process(source, tmp_path):
    script, made = tmp_path / "build.py", []
    script.write_text(SCRIPT, "utf-8")
    for hash_seed, workers in (("0", "0"), ("3", "2")):
        out = tmp_path / f"out{hash_seed}"
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(REPO)}
        subprocess.run([sys.executable, str(script), str(source.pages), str(source.words), str(source.evaluation),
                        str(VOCABULARY), str(out), workers], cwd=REPO, env=env, check=True, capture_output=True)
        made.append(_bytes(out / "manifest.yaml"))
    assert made[0] == made[1] and len(made[0]) > 5


def test_command_line():
    args = build_parser().parse_args(["dataset", "cut-strips", "--manifest", "p", "--words", "a", "--words", "b",
                                      "--out", "o", "--id", "i", "--evaluation-manifest", "e"])
    assert args.words == ["a", "b"] and args.evaluation_manifest == ["e"] and args.seed == 42 and args.workers == 0
