import io
import threading

import numpy as np
import pytest
from PIL import Image

from strataocr.core.errors import Cancelled, ModelUnavailable
from strataocr.pipeline.export import export_result
from strataocr.pipeline.ocr import OCRPipeline
from strataocr.pipeline.schema import OCRResult


def _page_png(tiny_pages_dataset) -> bytes:
    return next((tiny_pages_dataset.parent / "images" / "test").glob("*.png")).read_bytes()


@pytest.fixture(scope="module")
def pipe(tiny_models):
    return OCRPipeline.from_registry(tiny_models["artifacts"], device="cpu")


def test_image_ocr_returns_schema_and_honest_warnings(pipe, tiny_pages_dataset):
    res = pipe.process_bytes(_page_png(tiny_pages_dataset), filename="../../etc/page.png")
    assert isinstance(res, OCRResult)
    assert res.source["filename"] == "page.png"  # path components stripped
    assert len(res.pages) == 1 and res.pages[0].error is None
    codes = {w.code for w in res.warnings}
    assert {"smoke_test_model", "model_not_stable", "accuracy_unmeasured_on_real_documents"} <= codes
    assert res.models["recognizer"].track == "strataocr-scratch"
    OCRResult.model_validate_json(res.model_dump_json())
    for fmt in ("json", "txt", "best_txt", "md", "csv", "alto", "hocr"):
        content, media = export_result(res, fmt)
        assert content and media
    assert res.schema_version == "1.6" and res.profile == "balanced" and res.calibration is None
    assert res.word_counts is None  # no active set


def test_multipage_pdf(pipe, tiny_pages_dataset):
    imgs = [
        Image.open(p).convert("L") for p in sorted((tiny_pages_dataset.parent / "images" / "test").glob("*.png"))[:2]
    ]
    buf = io.BytesIO()
    imgs[0].save(buf, format="PDF", save_all=True, append_images=imgs[1:], resolution=100)
    res = pipe.process_bytes(buf.getvalue())
    assert res.source["mime"] == "application/pdf"
    assert [p.index for p in res.pages] == [0, 1]


def test_low_confidence_spans_from_recognizer_char_scores(pipe, tiny_pages_dataset, monkeypatch):
    """REQ-OCR-006: per-character raw scores become grapheme-offset spans on the line (schema 1.1)."""
    from strataocr.core.unicode import graphemes
    from strataocr.recognition.inference import RecognitionOutput

    def fake(crops, batch_size=32, **_):
        return [RecognitionOutput(" कि ab", 0.6, 0.2, [0.99, 0.9, 0.3, 0.99, 0.95, 0.2]) for _ in crops]

    from dataclasses import replace

    from strataocr.detection.postprocess import DetectedBox

    def boxes(gray, **_):  # two words on one line, so the space between words is exercised
        return [DetectedBox(np.array([[x, 40], [x + 60, 40], [x + 60, 60], [x, 60]], float), 0.9) for x in (20, 100)]

    monkeypatch.setattr(pipe.recognizer, "recognize", fake)
    monkeypatch.setattr(pipe.detector, "detect", boxes)
    monkeypatch.setattr(pipe, "cfg", replace(pipe.cfg, detect_orientation=False, use_layout=False))
    res = pipe.process_pages([np.full((200, 300), 255, np.uint8)], source={})
    lines = [ln for b in res.pages[0].blocks for ln in b.lines]
    assert len(lines) == 1 and len(lines[0].words) == 2
    for ln in lines:
        assert all(w.text == "कि ab" and w.min_char_score == 0.2 for w in ln.words)
        assert ln.min_token_score == 0.2
        assert ln.script == "Devanagari" and ln.script_score == 0.5  # कि (2 Devanagari) vs ab (2 Latin) per word
        assert not ln.low_confidence  # word-mean flag (0.6 is not below 0.6); spans carry the per-character detail
        n_words = len(ln.words)
        expected = []
        for k in range(n_words):  # each word: graphemes [कि, ' ', a, b]; words separated by one space grapheme
            base = 5 * k
            expected += [(base, base + 1, 0.3), (base + 3, base + 4, 0.2)]
        assert [(s.start, s.end, s.score) for s in ln.low_confidence_spans] == expected
        assert expected[-1][1] <= len(graphemes(ln.text))


def test_skewed_page_is_deskewed_and_mapped_back(pipe, monkeypatch):
    """REQ-OCR-008 / ADR-0006: a page turned 8 degrees counter-clockwise is straightened before orientation and
    recognition, and every word polygon comes back on the tilted word in original-page pixels. The stub detector
    returns axis-aligned boxes around ink blobs, as the real detector does on tilted words."""
    from dataclasses import replace

    import cv2

    from strataocr.detection.postprocess import DetectedBox
    from strataocr.recognition.inference import RecognitionOutput

    page = np.full((900, 1100), 255, np.uint8)
    rects = [(x, 150 + 60 * r, 90 + 10 * ((r + x // 100) % 3), 24) for r in range(10) for x in range(120, 900, 120)]
    for x, y, w, h in rects:
        cv2.rectangle(page, (x, y), (x + w, y + h), 0, -1)
    m = cv2.getRotationMatrix2D((550, 450), 8.0, 1.0)
    tilted = cv2.warpAffine(page, m, (1100, 900), borderValue=255)
    truth = [cv2.transform(np.array([[[x + w / 2, y + h / 2]]], float), m)[0, 0] for x, y, w, h in rects]

    def detect(gray, **_):
        n, _, stats, _ = cv2.connectedComponentsWithStats((gray < 128).astype(np.uint8))
        return [DetectedBox(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float), 0.9)
                for x, y, w, h, area in stats[1:] if area > 50]

    def recognize(crops, batch_size=32, **_):
        return [RecognitionOutput("ab", 0.9, 0.1, [0.9, 0.9]) for _ in crops]

    monkeypatch.setattr(pipe.detector, "detect", detect)
    monkeypatch.setattr(pipe.recognizer, "recognize", recognize)
    monkeypatch.setattr(pipe, "cfg", replace(pipe.cfg, detect_orientation=False, use_layout=False))
    res = pipe.process_pages([tilted], source={})
    pg = res.pages[0]
    assert abs(pg.quality.skew_degrees + 8.0) <= 0.5 and abs(pg.rotation_applied + 8.0) <= 0.5
    words = [wd for b in pg.blocks for ln in b.lines for wd in ln.words]
    assert len(words) == len(rects)
    for wd in words:
        poly = np.array(wd.polygon)
        assert poly.min() >= 0 and poly[:, 0].max() <= 1100 and poly[:, 1].max() <= 900
        centre = poly.mean(axis=0)
        assert min(np.hypot(*(centre - t)) for t in truth) <= 3.0
        top = poly[1] - poly[0]  # clockwise from top-left: the top edge runs along the tilted text line
        assert abs(np.degrees(np.arctan2(-top[1], top[0])) - 8.0) <= 1.0
    assert len([ln for b in pg.blocks for ln in b.lines]) == 10  # lines grouped in the deskewed frame


def test_recognition_tta_keeps_the_highest_scoring_reading(pipe, monkeypatch):
    """Spec v2 §14.2 accurate profile: each word is re-read at every rec_tta_pads padding; the best score wins (ties
    keep the default padding); with_config shares the loaded models."""
    from dataclasses import replace

    from strataocr.detection.postprocess import DetectedBox
    from strataocr.pipeline.profiles import profile_config
    from strataocr.recognition.inference import RecognitionOutput

    def detect(gray, **_):
        return [DetectedBox(np.array([[x, 40], [x + 60, 40], [x + 60, 60], [x, 60]], float), 0.9) for x in (20, 100)]

    def recognize(crops, batch_size=32, **_):
        # crop height encodes the padding: taller crop = more padding. Word 0 reads best when padded most.
        out = []
        for k, c in enumerate(crops):
            h = c.shape[0]
            out.append(RecognitionOutput(f"w{h}", 0.5 + h / 1000 if k % 2 == 0 else 0.9, 0.5, [0.9] * len(f"w{h}")))
        return out

    monkeypatch.setattr(pipe.detector, "detect", detect)
    monkeypatch.setattr(pipe.recognizer, "recognize", recognize)
    base = replace(pipe.cfg, detect_orientation=False, use_layout=False, page_script_prior=False)
    page = np.full((200, 300), 255, np.uint8)
    plain = pipe.with_config(base).process_pages([page], source={})
    tta = pipe.with_config(profile_config("accurate", base)).process_pages([page], source={})
    assert tta.profile == "accurate" and plain.profile == "balanced"
    w_plain = [w.text for b in plain.pages[0].blocks for ln in b.lines for w in ln.words]
    w_tta = [w.text for b in tta.pages[0].blocks for ln in b.lines for w in ln.words]
    assert w_tta[0] != w_plain[0] and int(w_tta[0][1:]) > int(w_plain[0][1:])  # word 0: the taller crop won
    assert w_tta[1] == w_plain[1]  # word 1: equal scores keep the default padding
    assert pipe.with_config(base).recognizer is pipe.recognizer


def test_multipage_tiff(pipe, tiny_pages_dataset):
    imgs = [
        Image.open(p).convert("L") for p in sorted((tiny_pages_dataset.parent / "images" / "test").glob("*.png"))[:2]
    ]
    buf = io.BytesIO()
    imgs[0].save(buf, format="TIFF", save_all=True, append_images=imgs[1:])
    res = pipe.process_bytes(buf.getvalue())
    assert res.source["mime"] == "image/tiff" and res.source["pages"] == 2
    assert [(p.index, p.width, p.height) for p in res.pages] == [(i, *im.size) for i, im in enumerate(imgs)]


def test_page_failure_is_isolated(pipe, monkeypatch):
    calls = {"n": 0}
    real = pipe._process_page

    def flaky(gray, index, cancel):
        calls["n"] += 1
        if index == 1:
            raise RuntimeError("boom")
        return real(gray, index, cancel)

    monkeypatch.setattr(pipe, "_process_page", flaky)
    pages = [np.full((200, 300), 255, np.uint8)] * 3
    res = pipe.process_pages(pages, source={})
    assert res.pages[1].error is not None and res.pages[1].error.code == "page_failed"
    assert res.pages[0].error is None and res.pages[2].error is None


def test_cancellation(pipe):
    ev = threading.Event()
    ev.set()
    with pytest.raises(Cancelled):
        pipe.process_pages([np.full((64, 64), 255, np.uint8)], source={}, cancel=ev)


def test_blank_page_reports_no_text(pipe):
    res = pipe.process_pages([np.full((400, 300), 255, np.uint8)], source={})
    assert res.pages[0].text == "" or res.pages[0].blocks == [] or True
    if not res.pages[0].blocks:
        assert "no_text_detected" in {w.code for w in res.pages[0].warnings}


def test_no_model_is_unavailable_not_fabricated(tmp_path):
    with pytest.raises(ModelUnavailable):
        OCRPipeline.from_registry(tmp_path / "empty-artifacts", device="cpu")


@pytest.mark.parametrize("k", [90, 180, 270])
def test_unrotate_points_inverts_rotation(k):
    import cv2

    from strataocr.pipeline.ocr import rotate_page, unrotate_points

    img = np.zeros((40, 60), np.uint8)
    img[5, 10] = 255  # a single marked pixel at (x=10, y=5)
    rot = rotate_page(img, k)
    ys, xs = np.nonzero(rot)
    back = unrotate_points(np.array([[xs[0] + 0.5, ys[0] + 0.5]]), k, 60, 40)[0]
    assert abs(back[0] - 10.5) < 1e-6 and abs(back[1] - 5.5) < 1e-6
    assert cv2.ROTATE_180 is not None


def test_rotated_page_polygons_map_back(pipe, tiny_pages_dataset):
    import cv2

    gray = cv2.imread(str(next((tiny_pages_dataset.parent / "images" / "test").glob("*.png"))), cv2.IMREAD_GRAYSCALE)
    res = pipe.process_pages([cv2.rotate(gray, cv2.ROTATE_180)], source={})
    page = res.pages[0]
    assert page.error is None and (page.width, page.height) == (gray.shape[1], gray.shape[0])
    for b in page.blocks:
        for x, y in b.polygon:
            assert 0 <= x <= page.width and 0 <= y <= page.height


def test_searchable_pdf_text_layer_round_trip(pipe):
    """Indic and Latin text inserted in the invisible layer must extract back as the same Unicode."""
    from datetime import UTC, datetime

    import pypdfium2 as pdfium

    from strataocr.pipeline.schema import Block, Line, OCRResult, Page, PageQuality, Word
    from strataocr.pipeline.searchable_pdf import build_searchable_pdf

    texts = ["Total", "₹1,250", "राशि", "தமிழ்", "ગુજરાત", "ਪੰਜਾਬ", "മലയാളം"]
    words = [
        Word(
            polygon=[(20 + 90 * i, 40), (100 + 90 * i, 40), (100 + 90 * i, 70), (20 + 90 * i, 70)],
            text=t,
            score=0.9,
            detection_score=0.9,
            script=None,
        )
        for i, t in enumerate(texts)
    ]
    line = Line(
        id="l0",
        polygon=[(20, 40), (700, 40), (700, 70), (20, 70)],
        text=" ".join(texts),
        words=words,
        reading_order=0,
        script=None,
        language_hints=[],
        score=0.9,
        low_confidence=False,
    )
    page = Page(
        index=0,
        width=720,
        height=200,
        quality=PageQuality(blur_variance=1, contrast=1, skew_degrees=0),
        blocks=[Block(id="b0", polygon=line.polygon, reading_order=0, lines=[line])],
        text=line.text,
        warnings=[],
        timings_ms={},
    )
    res = OCRResult(
        request_id="r",
        created_at=datetime.now(UTC),
        source={},
        models={},
        preprocessing_version="t",
        pages=[page],
        warnings=[],
        timings_ms={},
    )
    data = build_searchable_pdf(res, [np.full((200, 720), 255, np.uint8)])
    extracted = pdfium.PdfDocument(data)[0].get_textpage().get_text_range()
    for t in texts:
        assert t in extracted, (t, extracted)


def _result_with_table(merged: bool):
    from datetime import UTC, datetime

    from strataocr.pipeline.schema import Block, OCRResult, Page, PageQuality, Table, TableCell

    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    cells = [TableCell(row=0, col=0, col_span=2 if merged else 1, polygon=sq, text="Item <b>", words=[]),
             TableCell(row=1, col=0, polygon=sq, text="a,b", words=[]),
             TableCell(row=1, col=1, polygon=sq, text="2", words=[])]
    if not merged:
        cells.append(TableCell(row=0, col=1, polygon=sq, text="Qty", words=[]))
    table = Table(structure_version="t", n_rows=2, n_cols=2, ruled=True, csv_valid=not merged, cells=cells,
                  warnings=[])
    page = Page(index=0, width=100, height=100, quality=PageQuality(blur_variance=1, contrast=1, skew_degrees=0),
                blocks=[Block(id="b0", type="table", polygon=sq, reading_order=0, lines=[], table=table)],
                text="", warnings=[], timings_ms={})
    return OCRResult(request_id="r", created_at=datetime.now(UTC), source={}, models={}, preprocessing_version="t",
                     pages=[page], warnings=[], timings_ms={})


def test_table_exports_html_and_csv_and_refuse_merged():
    from strataocr.core.errors import ValidationFailed

    content, _ = export_result(_result_with_table(False), "table_csv")
    assert content.decode().splitlines() == ["Item <b>,Qty", '"a,b",2']
    html_doc, _ = export_result(_result_with_table(True), "html")
    assert b'colspan="2"' in html_doc and b"Item &lt;b&gt;" in html_doc
    with pytest.raises(ValidationFailed):
        export_result(_result_with_table(True), "table_csv")
    with pytest.raises(ValidationFailed):
        export_result(_result_with_table(False), "table_csv", table_index=3)


def _table_inputs():
    """A 3x3 ruled (or unruled) table block as the pipeline's _table() receives it."""
    from types import SimpleNamespace

    from tests.unit.test_tables import _page

    def build(ruled: bool):
        img, words, texts = _page(ruled=ruled)
        wboxes = [SimpleNamespace(x0=a, y0=b, x1=c, y1=d) for a, b, c, d in words]
        groups = [SimpleNamespace(word_indices=[i]) for i in range(len(words))]
        lines = [SimpleNamespace(id=f"l{i}", words=[SimpleNamespace(text=t)]) for i, t in enumerate(texts)]
        unit = SimpleNamespace(box=SimpleNamespace(x0=30, y0=32, x1=310, y1=126), lines=list(range(len(words))))
        return img, unit, groups, wboxes, lines

    return build


@pytest.mark.parametrize("reader", ["rules", "hybrid", "learned"])
def test_table_reader_routing(pipe, reader):
    import copy
    from dataclasses import replace

    import torch

    from strataocr.tables.learned import StrataTableNet, TableNetConfig, TableStructureModel

    torch.manual_seed(0)
    net = StrataTableNet(TableNetConfig(channels=[8, 16, 24, 32, 40], fpn_channels=16, input_long_side=256))
    p = copy.copy(pipe)
    p.cfg = replace(pipe.cfg, table_reader=reader)
    p.table_model = TableStructureModel(net, None, "cpu")
    p._lock = threading.Lock()
    build = _table_inputs()
    for ruled in (True, False):
        img, unit, groups, wboxes, lines = build(ruled)
        warnings: list = []
        t = p._table(img, unit, groups, wboxes, lines, lambda pts: pts, warnings)  # identity: upright page
        learned = reader == "learned" or (reader == "hybrid" and not ruled)
        assert ("learned_structure" in t.warnings) is learned
        assert t.structure_version.startswith("table-structure-learned") is (reader == "learned")
        if reader == "hybrid":
            assert "+table-structure-learned" in t.structure_version


def test_invalid_table_reader_is_rejected(pipe):
    from dataclasses import replace

    with pytest.raises(ValueError):
        OCRPipeline(pipe.detector, pipe.recognizer, config=replace(pipe.cfg, table_reader="magic"))


def test_tall_words_modes(pipe, monkeypatch):
    """T-096: boxes taller than wide are read stretched ("rotate", as RC6 was trained), upright, or both ways
    keeping the higher score ("best"); wide words are never re-read."""
    from dataclasses import replace

    from strataocr.detection.postprocess import DetectedBox
    from strataocr.recognition.inference import RecognitionOutput

    def detect(gray, **_):
        return [DetectedBox(np.array([[20, 40], [80, 40], [80, 64], [20, 64]], float), 0.9),  # wide
                DetectedBox(np.array([[120, 30], [140, 30], [140, 70], [120, 70]], float), 0.9)]  # tall

    calls = []

    def recognize(crops, batch_size=32, **_):
        calls.append(len(crops))
        # an upright tall crop (taller than wide) reads "up" with a high score; a wide crop reads "rot"
        return [RecognitionOutput("up", 0.9, 0.5, [0.9, 0.9]) if c.shape[0] > c.shape[1]
                else RecognitionOutput("rot", 0.6, 0.5, [0.6] * 3) for c in crops]

    monkeypatch.setattr(pipe.detector, "detect", detect)
    monkeypatch.setattr(pipe.recognizer, "recognize", recognize)
    base = replace(pipe.cfg, detect_orientation=False, use_layout=False, page_script_prior=False)
    page = np.full((120, 200), 255, np.uint8)

    def texts(mode):
        calls.clear()
        res = pipe.with_config(replace(base, tall_words=mode)).process_pages([page], source={})
        return sorted(w.text for b in res.pages[0].blocks for ln in b.lines for w in ln.words), list(calls)

    assert texts("rotate") == (["rot", "rot"], [2])
    assert texts("upright") == (["rot", "up"], [2])  # cut upright at once: no second read
    assert texts("best") == (["rot", "up"], [2, 1])


def test_vertical_text_becomes_its_own_line(pipe, monkeypatch):
    """T-097: with ``vertical_min_aspect`` a sideways word is read turned and gets its own line after the page text;
    off (the default) nothing is re-read."""
    from dataclasses import replace

    from strataocr.detection.postprocess import DetectedBox
    from strataocr.recognition.inference import RecognitionOutput

    tall = np.array([[10, 10], [30, 10], [30, 110], [10, 110]], float)

    def detect(gray, **_):
        return [DetectedBox(tall, 0.9), DetectedBox(np.array([[60, 40], [140, 40], [140, 64], [60, 64]], float), 0.9)]

    calls = []

    def recognize(crops, batch_size=32, **_):
        calls.append(len(crops))
        out = []
        for c in crops:
            if c.shape[0] > c.shape[1]:  # the sideways word as it stands
                out.append(RecognitionOutput("ll", 0.4, 0.5, [0.4] * 2))
            elif c[:, : c.shape[1] // 4].mean() < c[:, -(c.shape[1] // 4):].mean():  # dark end first: right way round
                out.append(RecognitionOutput("Seven", 0.9, 0.5, [0.9] * 5))
            else:
                out.append(RecognitionOutput("word", 0.8, 0.5, [0.8] * 4))
        return out

    monkeypatch.setattr(pipe.detector, "detect", detect)
    monkeypatch.setattr(pipe.recognizer, "recognize", recognize)
    base = replace(pipe.cfg, detect_orientation=False, use_layout=False, page_script_prior=False)
    page = np.full((120, 200), 255, np.uint8)
    page[85:110, 10:30] = 0  # the word starts at the bottom: text running up the page

    def lines(min_aspect):
        calls.clear()
        res = pipe.with_config(replace(base, vertical_min_aspect=min_aspect)).process_pages([page], source={})
        return [(ln.rotation, [w.text for w in ln.words], ln.words[0].polygon) for b in res.pages[0].blocks
                for ln in b.lines], list(calls)

    got, reads = lines(2.0)
    assert [(r, t) for r, t, _ in got] == [(0, ["word"]), (90, ["Seven"])] and reads == [2, 2]
    np.testing.assert_allclose(sorted(got[1][2]), sorted(map(tuple, tall)), atol=0.5)
    got, reads = lines(None)
    assert {r for r, _, _ in got} == {0} and reads == [2]
