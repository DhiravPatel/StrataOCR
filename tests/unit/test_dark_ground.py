"""Light text on a dark ground is found and inverted before the page is read (ADR-0050)."""

from __future__ import annotations

import threading
from dataclasses import asdict, replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from strataocr.detection.geometry import order_clockwise
from strataocr.pipeline.calibration import config_fingerprint, settings_in_use
from strataocr.pipeline.dark_ground import area_of, light_text_as_dark, side_columns
from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig, _check_config, pipeline_config_with, rotate_page
from strataocr.pipeline.reading_order import Box, LineGroup, assemble_blocks, with_columns
from strataocr.recognition.inference import RecognitionOutput

H, W, AREA = 1754, 1240, 0.001


def _write(page: np.ndarray, text: str, x: int, y: int, level: int, size: float = 1.0, bold: int = 2) -> None:
    cv2.putText(page, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, level, bold, cv2.LINE_AA)


def _paper(level: int = 245, ink: int = 30) -> np.ndarray:
    """A page of dark print."""
    page = np.full((H, W), level, np.uint8)
    for y in range(500, 1500, 45):
        _write(page, "every line of this page is dark print on paper", 330, y, ink)
    return page


def _box(b: Box) -> tuple[float, float, float, float]:
    return b.x0, b.y0, b.x1, b.y1


BANDS = {
    "header": ((0, 0, W, 110), 35, "Northwind Traders", (70, 70)),
    "table head": ((330, 300, 1170, 340), 60, "Product     Price     Total", (350, 330)),
    "button": ((330, 1600, 560, 1660), 105, "Download", (365, 1642)),
    "sidebar": ((0, 0, 300, H), 40, "Settings", (40, 300)),
}


@pytest.mark.parametrize("name", BANDS)
def test_dark_areas_with_light_text_are_inverted(name):
    (x0, y0, x1, y1), ground, text, at = BANDS[name]
    page = _paper()
    before = page.copy()
    page[y0:y1, x0:x1] = ground
    _write(page, text, *at, 250)
    out, areas = light_text_as_dark(page, AREA)
    assert len(areas) == 1 and np.abs(np.subtract(_box(areas[0]), (x0, y0, x1, y1))).max() <= 8
    inner = np.s_[y0 + 6 : y1 - 6, x0 + 6 : x1 - 6]
    assert (out[inner] == 255 - page[inner]).all()
    around = np.ones((H, W), bool)
    around[max(0, y0 - 6) : y1 + 6, max(0, x0 - 6) : x1 + 6] = False
    assert (out[around] == before[around]).all()
    assert out[y0:y1, x0:x1][:, -4:].min() > 140  # no dark line is left along the edge


def test_text_of_middle_gray_and_thick_letters_are_inverted_whole():
    page = np.full((H, W), 235, np.uint8)
    page[200:900, 100:1140] = 130
    _write(page, "MAKE HASTE", 180, 600, 245, size=4, bold=12)
    out, areas = light_text_as_dark(page, AREA)
    letters = page[230:870, 130:1110] == 245
    assert len(areas) == 1 and letters.any() and (out[230:870, 130:1110][letters] == 10).all()


def test_a_poster_with_panels_of_different_darkness_is_one_area():
    page = np.full((H, W), 25, np.uint8)
    page[:, 700:] = 95
    for y in range(200, 1600, 140):
        _write(page, "Exhibition", 80, y, 160, size=2, bold=6)
        _write(page, "Exhibition", 760, y, 210, size=2, bold=6)
    out, areas = light_text_as_dark(page, AREA)
    assert len(areas) == 1 and (out == 255 - page).all()


@pytest.mark.parametrize("height", [40, 60, 120])
def test_a_light_field_on_a_dark_area_stays_as_printed(height):
    page = _paper()
    page[:, :300] = 40
    for y in (100, 160, 220):
        _write(page, "Settings", 40, y, 250)
    page[700 : 700 + height, 30:270] = 250
    _write(page, "Search", 60, 710 + height // 2, 40)
    out, _ = light_text_as_dark(page, AREA)
    field = np.s_[704 : 696 + height, 34:266]
    assert (out[field] == page[field]).all()
    assert out[600, 150] == 255 - 40


def _scanner_bed() -> np.ndarray:
    page = np.full((H, W), 15, np.uint8)
    page[60:1700, 50:1190] = _paper()[60:1700, 50:1190]
    rng = np.random.default_rng(3)
    for x, y in rng.integers(0, [W, H], (400, 2)):
        if page[y, x] == 15:
            page[y : y + 2, x : x + 2] = 200
    return page


def _noisy_bed() -> np.ndarray:
    page = np.full((H, W), 245, np.uint8)
    page[:, :450] = 10
    for x, y in np.random.default_rng(7).integers(0, [445, H], (3000, 2)):
        page[y : y + 3, x : x + 3] = 235
    _write(page, "ll il li ll il", 90, 1500, 235)  # scratches
    for y in range(200, 1600, 45):
        _write(page, "print beside a black scanner bed", 520, y, 30)
    return page


def _scan_frame() -> np.ndarray:
    page = np.full((H, W), 5, np.uint8)
    page[40:-40, 30:-30] = _paper()[40:-40, 30:-30]
    _write(page, "Digitized by a public library", 380, H - 14, 250, size=0.8)
    return page


def _photograph() -> np.ndarray:
    page = _paper()
    noise = np.random.default_rng(5).normal(90, 45, (30, 60)).clip(0, 255).astype(np.uint8)
    page[100:460, 330:1050] = cv2.resize(noise, (720, 360), interpolation=cv2.INTER_CUBIC)
    return page


def _band(ground: int, text: int | None) -> np.ndarray:
    page = _paper()
    page[300:380, 330:1170] = ground
    if text is not None:
        _write(page, "Product     Price     Total", 350, 352, text)
    return page


def _headline() -> np.ndarray:
    page = _paper()
    _write(page, "10000", 300, 330, 20, size=8, bold=45)  # the light inside of a dark 0 is no letter
    return page


def _gray_cover() -> np.ndarray:
    page = np.full((H, W), 105, np.uint8)
    for y in range(150, 1200, 80):
        _write(page, "bold dark print on a gray cover", 60, y, 25, size=2, bold=9)
    _write(page, "Publisher", 60, 1650, 190, size=2, bold=5)
    return page


def _gray_scan() -> np.ndarray:
    page = np.full((H, W), 255, np.uint8)  # a scan of gray paper on the white page of a PDF
    page[60:1690, 50:1190] = 146
    for y in range(140, 1650, 38):
        _write(page, "close lines of bold dark print, an old book", 90, y, 30, size=1.4, bold=5)
    return page


@pytest.mark.parametrize("page", [_paper(), _paper(150, 60), _paper(100, 20), _scanner_bed(), _photograph(),
                                  _band(140, 20), _band(30, None), _headline(), _gray_cover(), _gray_scan(),
                                  _noisy_bed(), _scan_frame(),
                                  np.zeros((40, 30), np.uint8)],
                         ids=["paper", "brown paper", "dark paper", "scanner bed", "photograph", "dark text on gray",
                              "black bar", "headline", "gray cover",
                              "gray scan", "noisy bed", "scan frame", "tiny"])
def test_pages_of_dark_text_come_back_untouched(page):
    out, areas = light_text_as_dark(page, AREA)
    assert out is page and areas == []


def test_side_columns_are_upright_and_narrow_the_way_the_page_is_read():
    side, header, poster = Box(0, 0, 300, H), Box(0, 0, W, 110), Box(100, 0, 900, H)
    assert side_columns([side, header, poster], W, H, 0) == [side]
    assert side_columns([side, header, poster], W, H, 90) == [header]
    assert area_of([(10, 10), (50, 10), (50, 30), (10, 30)], [header, side]) == 0
    assert area_of([(400, 300), (500, 300), (500, 330), (400, 330)], [header, side]) is None


def test_a_side_column_is_never_joined_with_a_table_beside_it():
    menu = [Box(40, y, 200, y + 30) for y in range(200, 700, 100)]
    prices = [Box(380, y, 480, y + 30) for y in range(200, 700, 100)]
    groups = [LineGroup([k], b) for k, b in enumerate(menu + prices)]
    regions = [("table", 0.9, Box(370, 190, 490, 640))]
    units = assemble_blocks(menu + prices, 30.0, with_columns(regions, groups, [0] * 5 + [None] * 5),
                            row_merge_width=12.0)
    assert [u.lines for u in units] == [list(range(5)), list(range(5, 10))]
    assert with_columns(regions, groups, [None] * 10) is regions


# ---------------------------------------------------------------------- in the pipeline, with stand-ins for the models
def _detect(gray: np.ndarray, **_) -> list:
    """Every dark word on light ground, like a detector that knows only dark print."""
    contours, _h = cv2.findContours((gray < 110).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [SimpleNamespace(polygon=order_clockwise(cv2.boxPoints(cv2.minAreaRect(c))), score=0.9) for c in contours
            if cv2.contourArea(c) > 100 and min(cv2.minAreaRect(c)[1]) < 40]


def _read(crops: list[np.ndarray], **_) -> list:
    """A word's letters say how long it is; it reads well when its headline is on top."""
    out = []
    for c in crops:
        dark = float(c[len(c) // 2 :].mean()) - float(c[: len(c) // 2].mean())
        text = "abcdefghijklmnopqrstuvwxyz"[min(25, c.shape[1] // 10)] * 4
        out.append(RecognitionOutput(text, 0.95 if dark > 20 else 0.3, 0.9, [0.9] * 4))
    return out


def _run(gray: np.ndarray, **cfg):
    pipe = object.__new__(OCRPipeline)
    pipe.cfg = PipelineConfig(page_script_prior=False, word_counts="", **cfg)
    pipe._lock, pipe._partner, pipe.table_model, pipe.layout = threading.Lock(), None, None, None
    pipe.detector, pipe.recognizer = SimpleNamespace(detect=_detect), SimpleNamespace(recognize=_read)
    pipe.calibration = lambda: None
    return pipe._process_page(gray, 0, None)


def _word(page: np.ndarray, x: int, y: int, length: int, ink: int) -> None:
    """A word 22 pixels high: strokes that hang from a headline, so that its upper half holds more ink."""
    page[y : y + 7, x : x + length] = ink
    for k in range(x, x + length - 4, 12):
        page[y : y + 22, k : k + 5] = ink


def _sidebar_page(degrees: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    page = np.full((H, W), 245, np.uint8)
    page[:, :300] = 30
    for i in range(12):
        _word(page, 40, 200 + 90 * i, 125, 250)
    for i in range(24):
        for x in (380, 620, 860):
            _word(page, x, 190 + 50 * i, 209, 30)
    m = cv2.getRotationMatrix2D((W / 2, H / 2), degrees, 1.0)
    return cv2.warpAffine(page, m, (W, H), borderMode=cv2.BORDER_REPLICATE), m


def _texts(page) -> list[str]:
    return [w.text for b in page.blocks for ln in b.lines for w in ln.words]


@pytest.mark.parametrize("turn", [0, 90, 180, 270])
@pytest.mark.parametrize("degrees", [0.0, 2.0])
def test_a_dark_sidebar_is_read_as_one_block_in_page_pixels(degrees, turn):
    scan, m = _sidebar_page(degrees)
    scan = rotate_page(scan, turn)
    light, dark = "mmmm", "uuuu"
    off, on = _run(scan), _run(scan, dark_ground_area=AREA)
    assert _texts(off) == [dark] * 72 and "dark_areas_inverted" not in {w.code for w in off.warnings}
    assert _texts(on) == [light] * 12 + [dark] * 72  # and not a menu item between the lines beside it
    assert {b.type for b in on.blocks} == {"text"}
    warning = {w.code: w.message for w in on.warnings}
    assert warning["dark_areas_inverted"].startswith("1 dark area(s)") and "outside_page_ignored" not in warning
    for i, word in enumerate(w for b in on.blocks for ln in b.lines for w in ln.words if w.text == light):
        x, y = m @ (100, 211 + 90 * i, 1)
        for _ in range(turn // 90):
            x, y, tall = (H - y, x, W) if _ % 2 == 0 else (W - y, x, H)
        assert np.abs(np.mean(word.polygon, axis=0) - (x, y)).max() < 5


def test_a_page_without_dark_areas_gives_the_same_result():
    scan, _ = _sidebar_page()
    scan[:, :300] = 245
    fixed = {"timings_ms": {}}
    off, on = (_run(scan, dark_ground_area=a).model_copy(update=fixed) for a in (None, AREA))
    assert off == on


def test_the_setting_is_off_and_only_counts_when_it_is_on():
    base = PipelineConfig()
    on = pipeline_config_with({"dark_ground_area": AREA})
    assert base.dark_ground_area is None and "dark_ground_area" not in settings_in_use(asdict(base))
    assert config_fingerprint(on) != config_fingerprint(base) != config_fingerprint(replace(on, dark_ground_area=0.01))
    assert config_fingerprint(replace(on, dark_ground_area=None)) == config_fingerprint(base)
    for bad in (0.0, -0.1, 1.0):
        with pytest.raises(ValueError, match="dark_ground_area"):
            _check_config(replace(base, dark_ground_area=bad))
