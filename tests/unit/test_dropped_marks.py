"""Marks the pipeline leaves out are reported, whichever way the page was scanned (ADR-0045)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from strataocr.detection.geometry import order_clockwise
from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig, rotate_page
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


def _run(gray: np.ndarray, detect=_detect, read=_read, **cfg):
    pipe = object.__new__(OCRPipeline)
    pipe.cfg = PipelineConfig(page_script_prior=False, word_counts="", **cfg)
    pipe._lock, pipe._partner, pipe.table_model, pipe.layout = threading.Lock(), None, None, None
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
