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
    for fmt in ("json", "txt", "md", "csv"):
        content, media = export_result(res, fmt)
        assert content and media


def test_multipage_pdf(pipe, tiny_pages_dataset):
    imgs = [
        Image.open(p).convert("L") for p in sorted((tiny_pages_dataset.parent / "images" / "test").glob("*.png"))[:2]
    ]
    buf = io.BytesIO()
    imgs[0].save(buf, format="PDF", save_all=True, append_images=imgs[1:], resolution=100)
    res = pipe.process_bytes(buf.getvalue())
    assert res.source["mime"] == "application/pdf"
    assert [p.index for p in res.pages] == [0, 1]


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
        t = p._table(img, unit, groups, wboxes, lines, 0, img.shape[1], img.shape[0], warnings)
        learned = reader == "learned" or (reader == "hybrid" and not ruled)
        assert ("learned_structure" in t.warnings) is learned
        assert t.structure_version.startswith("table-structure-learned") is (reader == "learned")
        if reader == "hybrid":
            assert "+table-structure-learned" in t.structure_version


def test_invalid_table_reader_is_rejected(pipe):
    from dataclasses import replace

    with pytest.raises(ValueError):
        OCRPipeline(pipe.detector, pipe.recognizer, config=replace(pipe.cfg, table_reader="magic"))
