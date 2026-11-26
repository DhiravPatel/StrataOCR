"""PDF rasterization in an isolated worker process with page, pixel and time limits.

PDFium (via pypdfium2, Apache-2.0/BSD) renders pages only; no JavaScript, forms actions or embedded
files are executed. Parsing happens in a separate process so a crash or hang in the parser cannot take
down the API process; the parent enforces a wall-clock timeout and kills the worker on expiry.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
from typing import Any

import numpy as np

from strataocr.core.errors import InputRejected, LimitExceeded, TimeoutExceeded
from strataocr.preprocessing.input import InputLimits, check_size, sniff_mime


def _render_worker(data: bytes, limits: InputLimits, out: Any) -> None:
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


def rasterize_pdf(data: bytes, limits: InputLimits | None = None) -> list[np.ndarray]:
    limits = limits or InputLimits()
    check_size(data, limits)
    if sniff_mime(data) != "application/pdf":
        raise InputRejected("not a PDF (detected by content)")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_render_worker, args=(data, limits, q), daemon=True)
    proc.start()
    try:
        result = q.get(timeout=limits.pdf_timeout_s)
    except queue.Empty:
        proc.kill()
        proc.join(5)
        raise TimeoutExceeded("PDF rasterization timed out") from None
    finally:
        proc.join(10)
        if proc.is_alive():
            proc.kill()
    if result[0] == "ok":
        return result[1]
    _, code, msg = result
    if code == "limit_exceeded":
        raise LimitExceeded(msg)
    raise InputRejected(msg)
