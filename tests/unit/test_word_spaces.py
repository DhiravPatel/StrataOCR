"""Spaces the detector missed or invented are put right when ink and word counts agree (ADR-0045, rule 14)."""

from __future__ import annotations

import threading
from dataclasses import asdict, make_dataclass
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from strataocr.core.hashing import sha256_file
from strataocr.core.io import atomic_write_json
from strataocr.pipeline.calibration import config_fingerprint
from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig
from strataocr.pipeline.reading_order import Box
from strataocr.pipeline.word_spaces import false_spaces, missed_spaces
from strataocr.recognition.word_counts import FORMAT, counts_dir

H = 20


def _ink(*strokes: tuple[int, int]) -> np.ndarray:
    ink = np.zeros((60, 400), np.uint8)
    for a, b in strokes:
        ink[20:40, a:b] = 255
    return ink


def _box(a: float, b: float) -> Box:
    return Box(a, 20, b, 40)


def _gain(value: float, *known: tuple[str, str]):
    """``value`` for the pairs ``known``, and one word for every other one."""
    return lambda a, b: value if (a, b) in known else 30.0


OFTHE = _ink((10, 38), (44, 90))  # white of 0.3 word heights


def _missed(ink, text, gain, script="Latin", box=None, min_gain=5.0):
    return missed_spaces(ink, [box or _box(8, 92)], [text], script, gain, min_gain)


def test_a_word_is_cut_where_white_and_letters_agree():
    assert _missed(OFTHE, "ofthe", _gain(-3.0, ("of", "the"))) == {0: [(2, 38.0, 44.0)]}
    assert _missed(OFTHE, "ofthe", _gain(2.0, ("of", "the"))) == {}  # 2 - 20 x 0.3 = -4: not enough
    assert _missed(OFTHE, "ofthe", _gain(-3.0, ("o", "fthe"))) != {}  # the place may be a letter off
    assert _missed(OFTHE, "ofthe", _gain(-30.0, ("oft", "he"))) != {}
    assert _missed(OFTHE, "ofthe", _gain(-30.0, ("ofth", "e"))) == {}  # far from the white


def test_white_alone_or_letters_alone_do_not_cut():
    assert _missed(OFTHE, "ofthe", _gain(0.0)) == {}
    assert _missed(_ink((10, 90)), "ofthe", _gain(-30.0, ("of", "the"))) == {}
    assert _missed(_ink((10, 38), (40, 90)), "ofthe", _gain(-30.0, ("of", "the"))) == {}  # white of 0.1
    assert _missed(OFTHE, "ofthe", lambda a, b: None) == {}  # digits, marks
    assert missed_spaces(OFTHE, [], [], None, _gain(0.0), 5.0) == {}


def test_lines_of_scripts_with_wide_letter_gaps_are_not_cut():
    assert _missed(OFTHE, "ஒருநாள்", lambda a, b: -30.0, "Tamil") == {}


def test_a_word_of_three_is_cut_twice():
    ink = _ink((10, 30), (36, 56), (62, 82))
    gain = _gain(-9.0, ("ab", "cdef"), ("abcd", "ef"))
    assert missed_spaces(ink, [_box(10, 82)], ["abcdef"], "Latin", gain, 5.0) == {0: [(2, 30.0, 36.0), (4, 56.0, 62.0)]}


def test_a_cut_never_parts_a_letter_from_its_signs():
    def gain(a: str, b: str) -> float:
        assert b[0] not in "ािी्" and a[-1] != "्"
        return -30.0

    assert _missed(OFTHE, "क्यािकीत", gain, "Devanagari")


def test_pieces_join_when_there_is_no_white_between_them():
    texts, boxes = ["கா", "லம்", "ஒரு"], [_box(8, 50), _box(50, 90), _box(100, 140)]
    ink = _ink((10, 50), (51, 88), (102, 138))

    def joins(gain, script="Tamil", picture=ink):
        return false_spaces(picture, boxes, texts, script, lambda a, b: gain)

    assert joins(3.0) == [1] and joins(1.5) == [] and joins(30.0) == [1, 2]
    assert joins(3.0, picture=_ink((10, 46), (54, 88), (102, 138))) == []  # white of 0.4
    assert joins(30.0, "Latin") == [] and joins(30.0, None) == []
    assert false_spaces(ink, boxes, texts, "Tamil", lambda a, b: None) == []
    assert false_spaces(ink, [], [], "Tamil", lambda a, b: 9.0) == []


def test_two_halves_of_one_vowel_sign_stay_apart():
    """Joined they are another text in NFC, with fewer letters than there are scores."""
    assert false_spaces(_ink((10, 88)), [_box(8, 50), _box(50, 90)], ["அவ\u0bc6", "\u0bbeரு"], "Tamil",
                        lambda a, b: 30.0) == []


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("artifacts")
    out = counts_dir(root, "old-v1")
    out.mkdir(parents=True)
    (out / "en.tsv").write_text("the\t500\nof\t300\nsat\t20\n", encoding="utf-8")
    (out / "te.tsv").write_text("మరియు\t500\nఆ\t300\nగ్రంథాలయోద్యమము\t9\n", encoding="utf-8")
    atomic_write_json(out / "counts.json", {"format": FORMAT, "files": {
        lang: {"sha256": sha256_file(out / f"{lang}.tsv")} for lang in ("en", "te")}})
    return root


def _read(artifacts, words, region: str | None = None, **cfg):
    """``OCRPipeline._process_page`` on words (text, box, strokes) that are 20 high."""
    page = np.full((200, 400), 245, np.uint8)
    for *_, strokes in words:
        for a, b in strokes:
            cv2.rectangle(page, (a, 42), (b - 1, 58), 20, -1)
    found = [SimpleNamespace(polygon=np.array([[a, 40], [b, 40], [b, 60], [a, 60]], float), score=0.9)
             for _, (a, b), _ in words]
    read = [SimpleNamespace(text=t, score=0.9, char_scores=[0.95] * (len(t) - 1) + [0.8]) for t, *_ in words]
    pipe = object.__new__(OCRPipeline)
    pipe.cfg = PipelineConfig(**{"detect_orientation": False, "page_script_prior": False, "noise_script_score": None,
                                 "skip_outside_page": False, "word_counts": "old-v1", "word_spaces": 5.0, **cfg})
    pipe._artifacts, pipe._count_lms = artifacts, {}
    pipe._lock, pipe._partner, pipe.table_model = threading.Lock(), None, None
    pipe.detector = SimpleNamespace(detect=lambda gray, **k: found)
    pipe.recognizer = SimpleNamespace(recognize=lambda crops, **k: read)
    whole = SimpleNamespace(category=region, score=0.9, box=(0, 0, 400, 200))
    pipe.layout = SimpleNamespace(predict=lambda *a, **k: [whole]) if region else None
    pipe.calibration = lambda: (lambda s: s / 2)
    return pipe._process_page(page, 0, None)


ENGLISH = [("sat", (10, 50), [(12, 48)]), ("ofthe", (60, 144), [(62, 90), (97, 142)]),
           ("sat", (155, 195), [(157, 193)])]


def test_the_page_gets_two_words_with_their_own_boxes_and_scores(artifacts):
    line = _read(artifacts, ENGLISH).blocks[0].lines[0]
    assert line.text == "sat of the sat" and [w.text for w in line.words] == ["sat", "of", "the", "sat"]
    _, of, the, _ = line.words
    (a, b), (c, d) = ((np.asarray(w.polygon)[:, 0].min(), np.asarray(w.polygon)[:, 0].max()) for w in (of, the))
    assert a == 60 and d == 144 and 89 <= b <= 92 and 95 <= c <= 98
    assert (of.score, of.min_char_score, of.calibrated_confidence) == (0.95, 0.95, 0.475)
    assert (the.score, the.min_char_score) == (0.9, 0.8) and the.script == "Latin" and the.detection_score == 0.9
    assert line.min_token_score == 0.8


def test_the_page_joins_a_word_cut_in_two(artifacts):
    words = [("మరియు", (10, 50), [(12, 48)]), ("గ్రంథాలయో", (58, 120), [(60, 120)]), ("ద్యమము", (120, 180), [(121, 178)])]
    assert _read(artifacts, words, join_cut_words=None).text == "మరియు గ్రంథాలయోద్యమము"
    assert _read(artifacts, words, join_cut_words=None, word_spaces=None).text == "మరియు గ్రంథాలయో ద్యమము"


@pytest.mark.parametrize("options", [
    {"word_counts": ""}, {"region": "table"}, {"word_spaces": None}, {"word_spaces": 1e3},
])
def test_words_stay_as_found_without_counts_in_tables_and_when_switched_off(artifacts, options):
    assert _read(artifacts, ENGLISH, **options).text.split() == ["sat", "ofthe", "sat"]


def test_the_setting_counts_for_a_calibration_only_when_it_is_on():
    plain = PipelineConfig()
    without = {k: v for k, v in asdict(plain).items() if k != "word_spaces"}
    before = make_dataclass("Before", list(without))(**without)  # the settings a stored calibration was fitted with
    assert plain.word_spaces is None and config_fingerprint(before) == config_fingerprint(plain)
    assert config_fingerprint(plain) != config_fingerprint(PipelineConfig(word_spaces=5.0))
