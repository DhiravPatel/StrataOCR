"""PDF rasterization and text-layer reading in an isolated worker process with page, pixel and time limits.

PDFium (via pypdfium2, Apache-2.0/BSD) renders pages and reads their stored text only; no JavaScript, forms actions or
embedded files are executed. Parsing happens in a separate process so a crash or hang in the parser cannot take down the
API process; the parent enforces a wall-clock timeout and kills the worker on expiry.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import time
from typing import Any

import numpy as np

from strataocr.core.errors import InputRejected, LimitExceeded, TimeoutExceeded
from strataocr.preprocessing.input import InputLimits, check_size, sniff_mime
from strataocr.preprocessing.pdf_text import PageText


def _render_worker(data: bytes, limits: InputLimits, out: Any, with_text: bool = False) -> None:
    try:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(data)
        n = len(pdf)
        if n == 0:
            out.put(("error", "input_rejected", "PDF has no pages"))
            return
        if n > limits.max_pdf_pages:
            out.put(("error", "limit_exceeded", f"PDF has {n} pages; limit is {limits.max_pdf_pages}"))
            return
        pages = []
        for i in range(n):
            page = pdf[i]
            w_pt, h_pt = page.get_size()
            scale = limits.pdf_dpi / 72.0
            w, h = w_pt * scale, h_pt * scale
            if w * h > limits.max_pixels or max(w, h) > limits.max_side:
                scale = min(scale, (limits.max_pixels / max(w_pt * h_pt, 1)) ** 0.5, limits.max_side / max(w_pt, h_pt))
            bitmap = page.render(scale=scale, grayscale=True)
            arr = bitmap.to_numpy()
            if arr.ndim == 3:
                arr = arr[..., 0]
            pages.append(np.ascontiguousarray(arr, dtype=np.uint8))
        out.put(("ok", pages))
    except Exception as exc:  # noqa: BLE001 - report any parser failure as malformed input
        out.put(("error", "input_rejected", f"malformed PDF: {type(exc).__name__}"))
        return
    if with_text:  # only after the pages are safely out: a failure here costs the text layer, not the document
        _send_text(pdf, [p.shape for p in pages], out)


def _send_text(pdf: Any, shapes: list[tuple[int, ...]], out: Any) -> None:
    from strataocr.preprocessing.pdf_text import extract_page_text

    for i, (h, w) in enumerate(shapes):
        try:
            layer = extract_page_text(pdf[i], w, h)
        except Exception:  # noqa: BLE001 - untrusted file: this page simply has no usable text layer
            layer = None
        out.put(("text", i, layer))


def _collect_text(q: Any, proc: Any, pages: int, timeout_s: float) -> list[PageText | None]:
    layers: list[PageText | None] = [None] * pages
    deadline = time.monotonic() + timeout_s
    for _ in range(pages):
        while True:
            alive = proc.is_alive()  # read before the queue: a worker that has exited has already flushed it
            try:
                _, i, layers_i = q.get(timeout=min(0.5, max(0.01, deadline - time.monotonic())))
                layers[i] = layers_i
                break
            except queue.Empty:
                if not alive or time.monotonic() >= deadline:
                    return layers
    return layers


def rasterize_pdf(data: bytes, limits: InputLimits | None = None) -> list[np.ndarray]:
    return read_pdf(data, limits)[0]


def read_pdf(data: bytes, limits: InputLimits | None = None, *,
             with_text: bool = False) -> tuple[list[np.ndarray], list[PageText | None]]:
    """Rendered pages and, with ``with_text``, each page's stored text (None where it could not be read)."""
    limits = limits or InputLimits()
    with_text = with_text and limits.pdf_text_timeout_s > 0
    check_size(data, limits)
    if sniff_mime(data) != "application/pdf":
        raise InputRejected("not a PDF (detected by content)")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_render_worker, args=(data, limits, q, with_text), daemon=True)
    proc.start()
    try:
        result = q.get(timeout=limits.pdf_timeout_s)
        layers: list[PageText | None] = []
        if result[0] == "ok":
            layers = [None] * len(result[1])
            if with_text:
                layers = _collect_text(q, proc, len(layers), limits.pdf_text_timeout_s)
                if proc.is_alive():
                    proc.join(1)
                    proc.kill()  # nothing more is needed from it
    except queue.Empty:
        proc.kill()
        proc.join(5)
        raise TimeoutExceeded("PDF rasterization timed out") from None
    finally:
        proc.join(10)
        if proc.is_alive():
            proc.kill()
    if result[0] == "ok":
        return result[1], layers
    _, code, msg = result
    if code == "limit_exceeded":
        raise LimitExceeded(msg)
    raise InputRejected(msg)
