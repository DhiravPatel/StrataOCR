"""Vertical text (T-097, ADR-0035): synthetic sideways words, turned crops and the direction choice."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from strataocr.pipeline import calibration
from strataocr.pipeline.calibration import config_fingerprint
from strataocr.pipeline.ocr import crop_turned, pipeline_config_with
from strataocr.pipeline.reading_order import Box
from strataocr.pipeline.vertical import find_vertical
from strataocr.synthetic.pages import PagesConfig, config_dict, render_page
from strataocr.training.detection import DetectionTrainer, load_detection_config, turn_crop


def _cfg(**kw) -> dict:
    return config_dict(PagesConfig(
        dataset={"id": "t", "name": "t", "description": "t"}, output_dir="x", languages={"en": 1.0, "hi": 1.0},
        splits={"test": 4}, layouts={"paragraphs": 1.0}, degradation_probability=0.0, geometric_probability=0.0, **kw))


def test_vertical_words_are_added_without_changing_the_page():
    assert "vertical_text" not in _cfg()
    total = 0
    for i in range(4):
        base_img, base, _ = render_page(_cfg(), 0, i)
        img, regions, meta = render_page(_cfg(vertical_text=1.0), 0, i)
        extra = regions[len(base):]
        assert regions[:len(base)] == base and len(extra) >= meta.get("vertical_text", 0)
        outside = np.ones_like(img, bool)
        for r in extra:
            assert r["category"] in ("vertical_up", "vertical_down")
            (x0, y0), _, (x1, y1), _ = [(int(x), int(y)) for x, y in r["polygon"]]
            assert (base_img[y0:y1, x0:x1] == base_img.max()).all()  # free space only
            assert (img[y0:y1, x0:x1] < base_img.max()).any()
            outside[y0:y1, x0:x1] = False
        np.testing.assert_array_equal(img[outside], base_img[outside])
        total += len(extra)
    assert total > 0


@pytest.mark.parametrize(("turn", "rot"), [(90, cv2.ROTATE_90_COUNTERCLOCKWISE), (270, cv2.ROTATE_90_CLOCKWISE)])
def test_crop_turned_restores_the_horizontal_word(turn, rot):
    word = np.random.default_rng(1).integers(0, 255, (20, 90), dtype=np.uint8)
    page = np.full((200, 200), 255, np.uint8)
    page[50:140, 60:80] = cv2.rotate(word, rot)
    poly = np.array([[60, 50], [80, 50], [80, 140], [60, 140]], float)
    np.testing.assert_array_equal(crop_turned(page, poly, 0.0, 0.0, turn), word)
    assert crop_turned(page, poly, 0.15, 0.0, turn).shape == (26, 90)  # padded by the text height, not the length


def _run(boxes, upright, turned):
    def rec(t):
        return SimpleNamespace(text=t[0], score=t[1])

    return find_vertical([Box(*b) for b in boxes], [rec(u) for u in upright], 2.0,
                         lambda keys: [(None, rec(turned.get(k, ("", 0.0)))) for k in keys])


def test_phrase_shares_one_direction_and_takes_in_short_words():
    boxes = [(0, 0, 20, 100), (0, 110, 20, 135), (0, 145, 20, 265), (100, 0, 160, 20)]
    got = _run(boxes, [("ll", 0.4), ("o", 0.5), ("ii", 0.4), ("word", 0.9)],
               {(0, 90): ("Seven", 0.8), (0, 270): ("uaaS", 0.85), (1, 90): ("of", 0.9), (2, 90): ("Chapter", 0.95),
                (2, 270): ("Jaldeq", 0.5)})
    assert [(v.indices, v.turn) for v in got.lines] == [([2, 1, 0], 90)]  # up: bottom to top, one direction
    assert got.readings[0][1].text == "Seven"


def test_running_down_reads_top_to_bottom():
    got = _run([(0, 0, 20, 100), (0, 110, 20, 210)], [("", 1.0), ("l", 0.2)],
               {(0, 270): ("Upper", 0.9), (1, 270): ("lower", 0.9)})
    assert [(v.indices, v.turn) for v in got.lines] == [([0, 1], 270)]


def test_thin_glyphs_stay_upright():
    boxes = [(0, 0, 5, 30), (50, 0, 55, 30), (100, 0, 110, 30)]
    got = _run(boxes, [("I", 0.5), ("।", 0.5), ("All", 0.95)],
               {(0, 90): ("-", 0.99), (1, 270): ("ab", 0.99), (2, 90): ("abc", 0.9)})
    assert not got.lines and not got.readings


def test_off_keeps_the_stored_calibration_and_on_does_not(monkeypatch):
    off, on = (pipeline_config_with({"vertical_min_aspect": v}) for v in (None, 2.0))
    fingerprint = config_fingerprint(off)
    assert fingerprint != config_fingerprint(on)
    # While off, the fingerprint is the one computed before the setting existed.
    monkeypatch.setattr(calibration, "_FINGERPRINT_IGNORE", (*calibration._FINGERPRINT_IGNORE, "vertical_min_aspect"))
    assert config_fingerprint(off) == fingerprint


@pytest.mark.parametrize("up", [True, False])
def test_turn_crop_moves_words_with_the_image(up):
    crop = np.full((64, 64), 255, np.uint8)
    crop[10:20, 5:45] = 0
    img, (poly,) = turn_crop(crop, [np.array([[5, 10], [45, 10], [45, 20], [5, 20]], float)], up=up)
    (x0, y0), (x1, y1) = poly.min(axis=0).astype(int), poly.max(axis=0).astype(int)
    assert (x1 - x0, y1 - y0) == (10, 40)
    assert not img[y0:y1, x0:x1].any() and (img == 0).sum() == 400
    start = poly[0]  # the text's top-left corner: at the bottom left when running up, at the top right when down
    np.testing.assert_array_equal(start, [x0, y1] if up else [x1, y0])


def test_rotate90_off_keeps_the_recorded_config():
    for name, recorded in (("v4-book", False), ("v5b-vertical", True)):
        cfg = load_detection_config(f"configs/detection/{name}.yaml")
        assert ("rotate90_probability" in DetectionTrainer(cfg).config_dict["data"]) is recorded
