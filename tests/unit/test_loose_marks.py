"""Punctuation printed beside a word but outside every word box (ADR-0045)."""

from __future__ import annotations

import threading
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from strataocr.pipeline.calibration import config_fingerprint, settings_in_use
from strataocr.pipeline.danda_strokes import ink_mask
from strataocr.pipeline.loose_marks import (
    added_marks,
    find_loose_marks,
    free_parts,
    ink_parts,
    only_once,
    repeats_quote,
    with_mark,
)
from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig, _check_config, pipeline_config_with
from strataocr.pipeline.profiles import PROFILES
from strataocr.pipeline.reading_order import Box
from strataocr.recognition.inference import RecognitionOutput
from strataocr.recognition.tokenizer import load_tokenizer

TOK = load_tokenizer(Path(__file__).resolve().parents[2] / "configs/recognition/vocab-v1.json")
H = 40  # median word height


def _page() -> np.ndarray:
    return np.full((400, 900), 230, np.uint8)


def _word(img: np.ndarray, x0: int, x1: int, y0: int = 100) -> Box:
    for x in range(x0 + 2, x1 - 6, 18):
        img[y0 + 6 : y0 + 34, x : x + 5] = 20
    return Box(x0, y0, x1, y0 + H)


def _dot(img: np.ndarray, x: int, y: int, w: int = 6, h: int = 6) -> None:
    img[y : y + h, x : x + w] = 20


def _find(img: np.ndarray, line: list[Box], others: tuple[Box, ...] = ()) -> list[tuple[int, bool, tuple[int, ...]]]:
    parts = free_parts(ink_parts(ink_mask(img, H)), [*line, *others], H)
    return [(m.word, m.right, tuple(round(v) for v in (m.box.x0, m.box.y0, m.box.x1, m.box.y1)))
            for m in find_loose_marks(parts, line, H)]


def test_a_mark_goes_to_the_nearer_word():
    img = _page()
    line = [_word(img, 100, 200), _word(img, 260, 360)]
    _dot(img, 206, 128)
    _dot(img, 250, 104)
    found = _find(img, line)
    assert [(n, right) for n, right, _ in found] == [(0, True), (1, False)]
    assert found[0][2] == pytest.approx((206, 128, 212, 134), abs=2)


def test_the_pieces_of_a_mark_are_one_and_far_ink_is_none():
    img = _page()
    word = _word(img, 100, 200)
    _dot(img, 210, 106)
    _dot(img, 220, 106)
    _dot(img, 245, 128)
    _dot(img, 330, 128)  # out of reach
    [(n, right, box)] = _find(img, [word])
    assert (n, right) == (0, True) and box == pytest.approx((210, 106, 251, 134), abs=2)


def test_ink_in_a_box_of_another_line_too_large_or_a_speck_is_no_mark():
    img = _page()
    word = _word(img, 100, 200)
    _dot(img, 210, 110, 6, 6)  # in the box of another word
    _dot(img, 215, 60, 5, 120)  # a rule beside the line
    _dot(img, 225, 150, 6, 6)  # the line below
    _dot(img, 235, 120, 1, 1)
    assert _find(img, [word], (Box(205, 100, 212, 118),)) == []


def test_a_mark_that_the_box_cuts_counts_when_enough_of_it_is_outside():
    img = _page()
    word = _word(img, 100, 200)
    _dot(img, 195, 122, 12, 12)
    assert len(_find(img, [word])) == 1
    assert _find(img, [Box(100, 100, 206, 140)]) == []


def test_the_box_grows_along_its_slope():
    box = np.array([[100, 100], [200, 100], [200, 140], [100, 140]], float)
    assert Box.of(with_mark(box, Box(210, 130, 216, 146))) == Box(100, 100, 216, 146)
    turn = cv2.getRotationMatrix2D((150, 120), 4, 1.0)
    tilted = cv2.transform(box[None], turn)[0]
    grown = with_mark(tilted, Box(212, 125, 214, 127))
    top = grown[1] - grown[0]
    assert np.degrees(np.arctan2(top[1], top[0])) == pytest.approx(-4, abs=0.2)
    assert np.linalg.norm(top) > 105


def _rows(steps: list[str], sure: float = 0.9) -> torch.Tensor:
    """Log-probabilities that say ``steps`` ("" = blank), one character per time step."""
    out = torch.full((len(steps), len(TOK.tokens)), 1e-6)
    for t, c in enumerate(steps):
        out[t, TOK.blank_index] = 1 - sure
        out[t, TOK.tokens.index(c) if c else TOK.blank_index] = sure
    return out.log()


def test_marks_are_added_as_the_recognizers_see_them():
    seen = _rows(["थ", "", "ी", "", ".", "", "”", ""])
    assert added_marks([seen], "थी", True, TOK, 1.0) == ".”"
    assert added_marks([seen], "थी", False, TOK, 1.0) == ""
    assert added_marks([_rows(["“", "", "a", "", "b", ""])], "ab", False, TOK, 1.0) == "“"
    assert added_marks([_rows(["(", "", "“", "", "a", ""])], "a", False, TOK, 1.0) == "(“"
    assert added_marks([_rows(["a", "", "b", ""])], "ab", True, TOK, 1.0) == ""  # dirt: nothing is read there


def test_the_recognizers_decide_together():
    mark, none = _rows(["a", "", ",", ""]), _rows(["a", "", "", ""])
    assert added_marks([mark, mark, none], "a", True, TOK, 1.0) == ""
    unsure = _rows(["a", "", ",", ""], 0.6)
    assert added_marks([mark, mark, unsure], "a", True, TOK, 1.0) == ","
    assert added_marks([mark, mark, unsure], "a", True, TOK, 20.0) == ""


def test_a_reading_that_does_not_fit_gets_no_marks():
    assert added_marks([_rows(["a"])], "abc", True, TOK, 1.0) == ""  # fewer time steps than letters
    assert added_marks([_rows(["a", ","])], "\U0001f600", True, TOK, 1.0) == ""  # not in the vocabulary


def test_a_quote_printed_again_before_every_line_is_told_from_a_new_one():
    assert repeats_quote("“ghar gaya aur", "“")
    assert repeats_quote("“ ghar gaya,", "‘")
    assert not repeats_quote("“ghar gaya.”", "“")  # closed: somebody else speaks
    assert not repeats_quote("“ghar” gaya aur", "“")
    assert not repeats_quote("ghar gaya", "“")
    assert not repeats_quote("“ghar gaya", "—") and not repeats_quote("", "“")


def test_the_setting_is_off_by_default_checked_and_in_the_fingerprint():
    assert PipelineConfig().loose_marks is None and all("loose_marks" not in p.options for p in PROFILES.values())
    assert "loose_marks" not in settings_in_use(asdict(PipelineConfig()))
    on = pipeline_config_with({"loose_marks": 2})
    _check_config(on)
    assert config_fingerprint(on) != config_fingerprint(PipelineConfig())
    for wrong in (0.0, -1.0, 21.0):
        with pytest.raises(ValueError, match="loose_marks"):
            _check_config(PipelineConfig(loose_marks=wrong))


def _run(img: np.ndarray, words: list[Box], layout=None, **cfg):
    """The page read by a recognizer that says "ab" for every word, a full stop where a crop is dark at the end, and a
    quote where it is dark at the start."""
    asked = []

    def log_probs(readers, crops, batch_size, cancel):
        asked.extend(crops)
        for i, c in enumerate(crops):
            stop, quote = c[:, -4:].min() < 100, c[:, :2].min() < 100
            said = ["“" if quote else "", "", "a", "", "b", "", "." if stop else "", ""]
            yield [i], torch.stack([_rows(said)[:, None]] * len(readers)), torch.tensor([len(said)])

    pipe = object.__new__(OCRPipeline)
    pipe.cfg = PipelineConfig(page_script_prior=False, word_counts="", detect_orientation=False,
                              skip_outside_page=False, **cfg)
    pipe._lock, pipe._partner, pipe.table_model, pipe.layout = threading.Lock(), None, None, layout
    boxes = [SimpleNamespace(polygon=np.array([[b.x0, b.y0], [b.x1, b.y0], [b.x1, b.y1], [b.x0, b.y1]]), score=0.9)
             for b in words]
    pipe.detector = SimpleNamespace(detect=lambda gray, **_: boxes)
    pipe.recognizer = SimpleNamespace(tok=TOK, log_probs=log_probs, recognize=lambda crops, **_: [
        RecognitionOutput("ab", 0.95, 0.9, [0.9, 1.0]) for _ in crops])
    pipe.calibration = lambda: None
    return pipe._process_page(img, 0, None), asked


def test_the_pipeline_adds_the_mark_to_its_word():
    img = _page()
    words = [_word(img, x, x + 92, y) for y in (100, 200, 300) for x in (100, 230)]
    _dot(img, 330, 228)
    before, asked = _run(img, words)
    assert before.text.split() == ["ab"] * 6 and not asked
    page, asked = _run(img, words, loose_marks=2.0)
    assert page.text.split() == ["ab", "ab", "ab", "ab.", "ab", "ab"] and len(asked) == 1
    word = page.blocks[0].lines[1].words[1]
    assert max(x for x, _ in word.polygon) == pytest.approx(336, abs=2)
    assert (word.score, page.blocks[0].lines[1].text) == (0.95, "ab ab.")
    assert {w.code for w in page.warnings} - {w.code for w in before.warnings} == {"loose_marks_added"}


def test_a_quote_repeated_before_every_line_is_added_once():
    img = _page()
    words = [_word(img, x, x + 92, y) for y in (100, 150, 200, 250) for x in (100, 230)]
    for y in (108, 158, 258):  # not found before the third line
        _dot(img, 86, y)
    page, asked = _run(img, words, loose_marks=2.0)
    assert page.text.split() == ["“ab", *["ab"] * 7] and len(asked) == 3


def test_a_mark_goes_to_the_word_its_word_became_a_part_of():
    """Words are joined and cut first, as without the setting: a mark must not change what is one word."""
    img = _page()
    words = [_word(img, x, x + 92, y) for y in (100, 200, 300) for x in (100, 230)]
    _dot(img, 330, 228)
    lm = SimpleNamespace(join_gain=lambda a, b: 9.0, counts=None)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(OCRPipeline, "_lm", lambda self: lm)
        patch.setattr("strataocr.pipeline.ocr.cut_words", lambda texts, *_: list(range(1, len(texts))))
        page, _ = _run(img, words, loose_marks=2.0)
    assert page.text.split() == ["abab", "abab.", "abab"]


def test_a_mark_that_touches_the_next_word_stays_with_its_own():
    img = _page()
    words = [Box(100, y, 192, y + H) for y in (100, 200, 300)] + [Box(197, y, 290, y + H) for y in (100, 200, 300)]
    _dot(img, 188, 222, 12, 12)  # a little nearer to the first word, and over the edge of the second
    page, _ = _run(img, words, loose_marks=2.0)
    assert page.text.split() == ["ab", "ab", "ab.", "ab", "ab", "ab"]


def test_the_word_of_a_mark_is_found_again_after_joins_and_cuts():
    beside = OCRPipeline._part_beside
    assert [beside([3, 4, 5], [3, 4, 5], n, right) for n in (0, 2) for right in (True, False)] == [3, 3, 5, 5]
    assert beside([3, 4, 5], [3, 5], 1, True) == 3  # went into the word before
    assert beside([3, 4, 5], [3], 2, False) == 3
    cut = [3, 8, 9, 4, 5]
    assert (beside([3, 4, 5], cut, 0, True), beside([3, 4, 5], cut, 0, False)) == (9, 3)
    assert (beside([3, 4, 5], cut, 1, True), beside([3, 4, 5], cut, 1, False)) == (4, 4)


def test_ink_between_two_lines_is_read_once_and_goes_to_the_nearer_word():
    ink, above, below = Box(200, 142, 206, 150), Box(100, 100, 192, 140), Box(210, 156, 300, 196)
    assert only_once({0: (ink, below), 1: (ink, above)}) == [0]
    assert only_once({0: (ink, above), 1: (Box(400, 142, 406, 150), below)}) == [0, 1]
    img = _page()
    words = [_word(img, 100, 192, 100), _word(img, 100, 192, 154), _word(img, 100, 192, 300)]
    _dot(img, 196, 143, 7, 7)  # low beside the first line, high beside the second
    page, asked = _run(img, words, loose_marks=2.0)
    assert len(asked) == 2 and page.text.split() == ["ab.", "ab", "ab"]


def test_tables_are_left_alone():
    img = _page()
    words = [_word(img, x, x + 92, y) for y in (100, 200, 300) for x in (100, 430)]
    _dot(img, 530, 228)
    table = SimpleNamespace(predict=lambda image, **_: [SimpleNamespace(category="table", score=0.9,
                                                                        box=(90, 90, 600, 350))])
    page, asked = _run(img, words, table, loose_marks=2.0)
    assert "." not in page.text and not asked
