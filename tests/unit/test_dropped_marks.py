"""Marks the pipeline leaves out are reported, whichever way the page was scanned (ADR-0045)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from strataocr.detection.geometry import order_clockwise
from strataocr.pipeline.calibration import config_fingerprint
from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig, _check_config, rotate_page
from strataocr.pipeline.reading_order import Box, drawn_rules
from strataocr.recognition.inference import RecognitionOutput

H, W, PAPER = 1400, 1000, 230
ROWS = range(150, 1300, 40)


def _scan(degrees: float = 0.0, lower: int = 12) -> tuple[np.ndarray, int]:
    """A page with the cut-off lines of a facing page at its left side, ``lower`` pixels below the page's own lines, and
    how many words the page itself has. Words are bars with a dark upper and a lighter lower half."""
    pad, words = 200, 0
    wide = np.full((H + 2 * pad, W + 2 * pad), PAPER, np.uint8)

    def word(x0: int, y: int, x1: int) -> None:
        wide[pad + y : pad + y + 11, pad + x0 : pad + x1] = 80
        wide[pad + y + 11 : pad + y + 22, pad + x0 : pad + x1] = 150

    for i, y in enumerate(ROWS):
        word(-100, y + lower, 45 + i % 3 * 15)
        for x in range(190, 900, 105):
            word(x, y, x + 90)
            words += 1
    m = cv2.getRotationMatrix2D((wide.shape[1] / 2, wide.shape[0] / 2), degrees, 1.0)
    wide = cv2.warpAffine(wide, m, (wide.shape[1], wide.shape[0]), borderValue=PAPER)
    return wide[pad:-pad, pad:-pad].copy(), words


def _detect(gray: np.ndarray, **_) -> list:
    """Every bar in the image."""
    contours, _h = cv2.findContours((gray < 200).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [SimpleNamespace(polygon=order_clockwise(cv2.boxPoints(cv2.minAreaRect(c))), score=0.9)
            for c in contours if cv2.contourArea(c) > 100]


def _read(crops: list[np.ndarray], **_) -> list:
    """A bar reads well when its dark half is on top."""
    out = []
    for c in crops:
        dark = float(c[len(c) // 2 :].mean()) - float(c[: len(c) // 2].mean())
        out.append(RecognitionOutput("word", 0.95 if dark > 20 else 0.3, 0.9, [0.9] * 4))
    return out


def _run(gray: np.ndarray, detect=_detect, read=_read, layout=None, **cfg):
    pipe = object.__new__(OCRPipeline)
    pipe.cfg = PipelineConfig(page_script_prior=False, word_counts="", **cfg)
    pipe._lock, pipe._partner, pipe.table_model, pipe.layout = threading.Lock(), None, None, layout
    pipe.detector, pipe.recognizer = SimpleNamespace(detect=detect), SimpleNamespace(recognize=read)
    pipe.calibration = lambda: None
    page = pipe._process_page(gray, 0, None)
    return page, {w.code: w.message for w in page.warnings}, sum(len(ln.words) for b in page.blocks for ln in b.lines)


@pytest.mark.parametrize("turn", [0, 90, 180, 270])
def test_a_facing_page_strip_is_reported_on_turned_pages(turn):
    scan, words = _scan()
    page, warnings, read = _run(rotate_page(scan, turn))
    assert page.rotation_applied == (360 - turn) % 360 and ("page_rotated" in warnings) == bool(turn)
    assert read == words and warnings["outside_page_ignored"].startswith(f"{len(ROWS)} mark(s)")


@pytest.mark.parametrize("turn", [0, 90])
@pytest.mark.parametrize("degrees", [1.5, -1.5, 3.0, -3.0])
def test_a_facing_page_strip_stays_out_of_deskewed_pages(degrees, turn):
    """Deskewing adds paper-coloured corners: on the deskewed image the strip no longer touches the side."""
    scan, words = _scan(degrees)
    page, warnings, read = _run(rotate_page(scan, turn))
    assert abs(page.quality.skew_degrees) > 1
    assert read == words and warnings["outside_page_ignored"].startswith(f"{len(ROWS)} mark(s)")
    kept = _run(rotate_page(scan, turn), skip_outside_page=False)
    assert kept[2] == words + len(ROWS) and "outside_page_ignored" not in kept[1]


@pytest.mark.parametrize("degrees", [0.0, 3.0, -3.0])
def test_a_cut_off_table_column_stays_on_skewed_pages(degrees):
    """Its words are level with the rows beside them, which only shows on the straightened page."""
    scan, words = _scan(degrees, lower=0)
    _page, warnings, read = _run(scan)
    assert read == words + len(ROWS) and "outside_page_ignored" not in warnings


def _marks(texts: list[str]):
    return lambda crops, **_: [RecognitionOutput(t, 0.95 if t.isalpha() else 0.65, 0.0, [])
                               for t in (texts * len(crops))[: len(crops)]]


def test_dropped_edge_marks_are_reported():
    boxes = [SimpleNamespace(polygon=np.array([[x, y], [x + 80, y], [x + 80, y + 20], [x, y + 20]], float), score=0.9)
             for y in range(100, 500, 40) for x in (100, 200, 300)]
    gray = np.full((600, 500), PAPER, np.uint8)
    settings = {"detect_orientation": False, "skip_outside_page": False}
    page, warnings, read = _run(gray, lambda g, **_: boxes, _marks(["one", "two", "-"]), **settings)
    assert read == 20 and warnings["edge_marks_dropped"].startswith("10 mark(s)")
    assert "no_text_detected" not in warnings
    # nothing but such marks: the page comes back empty and says so
    page, warnings, read = _run(gray, lambda g, **_: boxes, _marks(["-"]), **settings)
    assert (page.text, read) == ("", 0) and {"edge_marks_dropped", "no_text_detected"} <= set(warnings)
    page, warnings, read = _run(gray, lambda g, **_: boxes, _marks(["-"]), edge_mark_score=None, **settings)
    assert read == 30 and not {"edge_marks_dropped", "no_text_detected"} & set(warnings)


def test_a_rule_read_as_a_sure_dash_is_dropped_and_reported():
    gray, words = np.full((H, W), PAPER, np.uint8), 0
    for y in ROWS:
        for x in range(190, 800, 105):
            gray[y : y + 11, x : x + 90], gray[y + 11 : y + 22, x : x + 90] = 80, 150
            words += 1
    gray[60:68, 400:480] = 80  # a piece of a rule above the text

    def read(crops, **_):
        return [RecognitionOutput("—", 0.99, 0.9, [0.9]) if c.shape[1] > 6 * c.shape[0] else r
                for c, r in zip(crops, _read(crops), strict=True)]

    kept, dropped = (_run(gray, read=read, detect_orientation=False, **cfg)
                     for cfg in ({}, {"stray_mark_score": 0.7}))
    assert kept[2] == words + 1 and "—" in kept[0].text and "stray_marks_dropped" not in kept[1]
    assert dropped[2] == words and "—" not in dropped[0].text
    assert dropped[1]["stray_marks_dropped"].startswith("1 mark(s)")


def test_dashes_in_a_table_stay_and_a_page_of_strokes_comes_back_empty():
    boxes = [SimpleNamespace(polygon=np.array([[x, y], [x + 80, y], [x + 80, y + 20], [x, y + 20]], float), score=0.9)
             for y in range(100, 500, 40) for x in (100, 400, 700)]
    gray = np.full((600, 900), PAPER, np.uint8)
    settings = {"detect_orientation": False, "skip_outside_page": False, "stray_mark_score": 0.7}

    def dashes(crops, **_):
        return [RecognitionOutput("—", 0.99, 0.9, [0.9]) for _ in crops]

    table = SimpleNamespace(predict=lambda image, **_: [SimpleNamespace(category="table", score=0.9,
                                                                        box=(90, 90, 800, 500))])
    _page, warnings, read = _run(gray, lambda g, **_: boxes, dashes, layout=table, **settings)
    assert read == 30 and "stray_marks_dropped" not in warnings
    page, warnings, read = _run(gray, lambda g, **_: boxes, dashes, **settings)
    assert (page.text, read) == ("", 0) and {"stray_marks_dropped", "no_text_detected"} <= set(warnings)


def _box(x0: float, y0: float, x1: float, y1: float) -> SimpleNamespace:
    return SimpleNamespace(polygon=np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float), score=0.9)


def test_a_page_frame_read_as_dandas_does_not_disturb_the_reading_order():
    rows = [_box(x, y, x + 80, y + 20) for y in range(100, 500, 40) for x in (100, 200, 300)]
    frame = [_box(60, 90, 70, 300), _box(60, 305, 70, 480)]
    texts = [f"w{n}" for n in range(len(rows))] + ["।", "—"]
    gray = np.full((600, 500), PAPER, np.uint8)

    def read(crops, **_):
        return [RecognitionOutput(t, 0.99, 0.0, []) for t in texts[: len(crops)]]

    settings = {"detect_orientation": False, "skip_outside_page": False}
    page, warnings, count = _run(gray, lambda g, **_: rows + frame, read, drawn_rule_height=2.0, **settings)
    assert page.text.split() == texts[:-2] and count == len(rows)
    assert warnings["drawn_rules_dropped"].startswith("2 tall mark(s)")
    page, warnings, count = _run(gray, lambda g, **_: rows + frame, read, **settings)
    assert count == len(rows) + 2 and "drawn_rules_dropped" not in warnings
    assert page.text.split() != texts[:-2]


def test_drawn_rules_are_told_from_text():
    rows = [Box(100, y, 300, y + 20) for y in range(100, 500, 40)]
    words = ["word"] * len(rows)

    def rules(box: Box, text: str, *more: tuple[Box, str]) -> bool:
        others = [b for b, _ in more]
        return len(rows) in drawn_rules([*rows, box, *others], [*words, text, *(t for _, t in more)], 2.0)

    bar = Box(80, 100, 90, 200)
    assert rules(bar, "।") and rules(bar, "—")
    assert rules(bar, "।", (Box(85, 100, 95, 200), "|"))  # a double frame
    assert not rules(bar, "I") and not rules(bar, "१")  # a drop cap, a large number
    assert not rules(bar, "{")  # it belongs to the rows beside it
    assert not rules(Box(80, 100, 90, 130), "।")  # hardly taller than the text
    assert not rules(Box(80, 100, 180, 200), "—")  # as wide as tall
    assert not rules(Box(420, 20, 430, 90), "।", (Box(200, 20, 410, 90), "शीर्षक"))  # after a large heading
    assert drawn_rules([], [], 2.0) == set()
    assert drawn_rules([bar], ["।"], 2.0) == set()  # nothing to compare with


def test_many_pieces_of_a_frame_beside_little_text_are_all_dropped():
    text = [Box(100, 100, 180, 120), Box(100, 140, 180, 160)]
    pieces = [Box(x, y, x + 10, y + 90) for x in (20, 400) for y in (100, 200, 300)]
    assert drawn_rules([*text, *pieces], ["a", "b", *["।"] * 6], 2.0) == set(range(2, 8))


def test_the_drawn_rule_setting_counts_for_the_calibration_only_when_it_is_on():
    assert config_fingerprint(PipelineConfig(drawn_rule_height=2.0)) != config_fingerprint(PipelineConfig())
    with pytest.raises(ValueError, match="drawn_rule_height"):
        _check_config(PipelineConfig(drawn_rule_height=1.0))
