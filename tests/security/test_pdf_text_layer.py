"""Reading a PDF's own text must never cost, change or delay the OCR result without bound (ADR-0036)."""

from __future__ import annotations

import io
import os
import time
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from strataocr.core.errors import StrataError
from strataocr.pipeline.ocr import OCRPipeline
from strataocr.preprocessing import pdf as pdf_mod
from strataocr.preprocessing.input import InputLimits
from strataocr.preprocessing.pdf import rasterize_pdf, read_pdf
from tests.pdf_builder import make_pdf, text
from tests.unit.test_pdf_text import span

PDF = make_pdf([text("First page"), text("Second page")])
LIMITS = InputLimits(pdf_timeout_s=60, pdf_text_timeout_s=3)


# Stand-ins for the text step in the child process (module level, so the spawned worker can import them).
def _worker_crash(data, limits, out, with_text=False):
    pdf_mod._send_text = lambda *a: (out.close(), out.join_thread(), os._exit(11))
    pdf_mod._render_worker_real(data, limits, out, with_text)


def _worker_hang(data, limits, out, with_text=False):
    pdf_mod._send_text = lambda *a: time.sleep(600)
    pdf_mod._render_worker_real(data, limits, out, with_text)


pdf_mod._render_worker_real = getattr(pdf_mod, "_render_worker_real", pdf_mod._render_worker)  # type: ignore[attr-defined]


@pytest.mark.parametrize("worker", [_worker_crash, _worker_hang])
def test_crash_or_hang_while_reading_text_keeps_the_pages(monkeypatch, worker):
    monkeypatch.setattr(pdf_mod, "_render_worker", worker)
    t0 = time.monotonic()
    pages, layers = read_pdf(PDF, LIMITS, with_text=True)
    assert len(pages) == 2 and layers == [None, None]
    assert time.monotonic() - t0 < 40


def test_text_is_read_per_page_and_can_be_switched_off():
    _, layers = read_pdf(PDF, LIMITS, with_text=True)
    assert [[ln.text for ln in layer.lines] for layer in layers if layer] == [["First page"], ["Second page"]]
    pages, layers = read_pdf(PDF, replace(LIMITS, pdf_text_timeout_s=0), with_text=True)
    assert len(pages) == 2 and layers == [None, None]


def test_damaged_pdfs_fail_cleanly_or_still_give_pages():
    """Byte damage inside content streams, spans and the object table."""
    seed = make_pdf([span("कि", "ab", 40) + text("Some words")], form=text("Form"))
    rng = np.random.default_rng(3)
    for _ in range(12):
        data = bytearray(seed)
        for pos in rng.integers(9, len(data), 12):
            data[pos] = int(rng.integers(0, 256))
        try:
            pages, layers = read_pdf(bytes(data), LIMITS, with_text=True)
        except StrataError:
            continue
        assert len(pages) == len(layers)


@pytest.fixture(scope="module")
def pipe(tiny_models):
    return OCRPipeline.from_registry(tiny_models["artifacts"], device="cpu")


def test_stored_text_never_changes_the_ocr_output(pipe):
    res = pipe.process_bytes(PDF)
    plain = pipe.process_pages(rasterize_pdf(PDF), source={})
    assert [p.pdf_text_layer.text for p in res.pages] == ["First page", "Second page"]
    assert all(p.pdf_text_layer is None for p in plain.pages)
    drop = {"timings_ms", "pdf_text_layer"}
    assert [p.model_dump(exclude=drop) for p in res.pages] == [p.model_dump(exclude=drop) for p in plain.pages]


def test_a_failing_check_costs_only_the_text_layer(pipe, monkeypatch):
    def boom(*_):
        raise RuntimeError("x")

    monkeypatch.setattr("strataocr.pipeline.ocr.check_text_layer", boom)
    page = pipe.process_bytes(PDF).pages[0]
    assert page.error is None and page.pdf_text_layer is None
    assert "pdf_text_layer_failed" in {w.code for w in page.warnings}


def test_our_own_searchable_pdf_is_not_trusted_as_digital_text(pipe, tiny_pages_dataset):
    """Its text is our OCR behind a scan. Trusting it would launder OCR errors into 'the PDF's own text'."""
    from strataocr.pipeline.searchable_pdf import build_searchable_pdf

    png = next((tiny_pages_dataset.parent / "images" / "test").glob("*.png"))
    gray = np.asarray(Image.open(io.BytesIO(png.read_bytes())).convert("L"))
    first = pipe.process_pages([gray], source={})
    layer = pipe.process_bytes(build_searchable_pdf(first, [gray])).pages[0].pdf_text_layer
    if layer is not None:  # None: the tiny test model read nothing
        assert not layer.reliable and "page_is_an_image" in layer.issues and "invisible_text" in layer.issues
