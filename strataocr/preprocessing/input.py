"""Untrusted input handling: content sniffing, size/pixel/page limits, safe decoding (ADR-0011)."""

from __future__ import annotations

import errno
import io
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageOps

from strataocr.core.errors import InputRejected, LimitExceeded

if TYPE_CHECKING:
    from strataocr.preprocessing.pdf_text import PageText


@dataclass(frozen=True)
class InputLimits:
    max_bytes: int = 50 * 1024 * 1024
    max_pixels: int = 40_000_000
    max_side: int = 12_000
    min_side: int = 8
    max_pdf_pages: int = 50  # pages per document: PDF pages and multi-page TIFF frames
    max_total_pixels: int = 200_000_000  # decoded pixels per multi-page image (all frames), bounds worker memory
    pdf_dpi: int = 200
    pdf_timeout_s: float = 120.0
    # Extra time to read the PDF's own text after all pages are rendered (ADR-0036); 0 = off. Running out of time or
    # a crash there only drops the text layer, never the document.
    pdf_text_timeout_s: float = 20.0


SIGNATURES = {
    b"\x89PNG\r\n\x1a\n": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
    b"II*\x00": "image/tiff",
    b"MM\x00*": "image/tiff",
    b"%PDF-": "application/pdf",
    b"BM": "image/bmp",
}


def sniff_mime(data: bytes) -> str:
    """Identify the type from content, never from the file extension."""
    for sig, mime in SIGNATURES.items():
        if data.startswith(sig):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise InputRejected("unsupported or unrecognized file type (detected by content)")


def check_size(data: bytes, limits: InputLimits) -> None:
    if len(data) == 0:
        raise InputRejected("empty file")
    if len(data) > limits.max_bytes:
        raise LimitExceeded(f"file exceeds {limits.max_bytes} bytes")


def _check_dims(w: int, h: int, limits: InputLimits) -> None:
    if w * h > limits.max_pixels or max(w, h) > limits.max_side:
        raise LimitExceeded(f"image dimensions {w}x{h} exceed limits")
    if min(w, h) < limits.min_side:
        raise InputRejected(f"image too small ({w}x{h})")


def _gray(im: Image.Image) -> np.ndarray:
    upright = ImageOps.exif_transpose(im)
    gray = upright.convert("L")
    gray.load()
    return np.asarray(gray, dtype=np.uint8).copy()


def decode_image(data: bytes, limits: InputLimits) -> np.ndarray:
    """Decode an image's first page to grayscale uint8, enforcing pixel limits *before* full decompression."""
    return decode_image_pages(data, limits, all_pages=False)[0]


def decode_image_pages(data: bytes, limits: InputLimits, *, all_pages: bool = True) -> list[np.ndarray]:
    """Decode an image to grayscale uint8 pages: every frame of a multi-page TIFF (REQ-OCR-001), one page otherwise
    (an animated WebP is not a document: first frame).

    Every frame's dimensions are checked before it is decompressed; a multi-page TIFF may have at most
    ``limits.max_pdf_pages`` pages and ``limits.max_total_pixels`` pixels in all, both checked from the frame headers
    before any frame is decoded."""
    check_size(data, limits)
    mime = sniff_mime(data)
    if mime == "application/pdf":
        raise InputRejected("PDF given where an image was expected")
    try:
        with Image.open(io.BytesIO(data)) as im:
            n = getattr(im, "n_frames", 1) if all_pages and mime == "image/tiff" else 1
            if n > limits.max_pdf_pages:
                raise LimitExceeded(f"TIFF has {n} pages; limit is {limits.max_pdf_pages}")
            sizes = []
            for i in range(n):
                if n > 1:
                    im.seek(i)
                _check_dims(*im.size, limits)
                sizes.append(im.size[0] * im.size[1])
            if sum(sizes) > limits.max_total_pixels:
                raise LimitExceeded(f"TIFF pages have {sum(sizes)} pixels in all; limit is {limits.max_total_pixels}")
            pages = []
            for i in range(n):
                im.seek(i)  # also for single-frame images: decode the first frame
                pages.append(_gray(im))
            return pages
    except (LimitExceeded, InputRejected):
        raise
    except Image.DecompressionBombError:
        raise LimitExceeded("image exceeds decompression limits") from None
    except MemoryError:
        raise LimitExceeded("image needs more memory than allowed to decode") from None
    except Exception as exc:  # noqa: BLE001 - untrusted bytes: ANY parser failure is malformed input, never a 500
        # Pillow raises many types on corrupt files (UnidentifiedImageError, OSError, SyntaxError, ValueError, and
        # also TypeError/KeyError/IndexError/struct.error/EOFError from plugin internals; fuzzing found TypeError
        # "Missing dimensions" from a corrupt multi-frame TIFF).
        raise InputRejected(f"malformed image: {type(exc).__name__}") from None


def decode_document(data: bytes, limits: InputLimits) -> list[np.ndarray]:
    """Grayscale pages of an untrusted upload: a PDF is rasterized in its sandboxed child, an image decoded here.
    The single entry point for the pipeline, the CLI and the render worker, so page geometry always agrees."""
    if sniff_mime(data) == "application/pdf":
        from strataocr.preprocessing.pdf import rasterize_pdf

        return rasterize_pdf(data, limits)
    return decode_image_pages(data, limits)


def decode_document_with_text(data: bytes, limits: InputLimits) -> tuple[list[np.ndarray], list[PageText | None]]:
    """``decode_document`` plus each PDF page's own text (None for images and for pages that could not be read)."""
    if sniff_mime(data) == "application/pdf":
        from strataocr.preprocessing.pdf import read_pdf

        return read_pdf(data, limits, with_text=True)
    pages = decode_image_pages(data, limits)
    return pages, [None] * len(pages)


# The computer has too many files open: true for a moment, and no fault of the file. It once ended a training of days.
_BUSY = frozenset({errno.EMFILE, errno.ENFILE})
_BUSY_WAITS_S = (0.5, 1, 2, 5, 10, 20, 30, 60)


def _read_when_free(path) -> bytes:
    for wait in _BUSY_WAITS_S:
        try:
            with open(path, "rb") as fh:
                return fh.read()
        except OSError as exc:
            if exc.errno not in _BUSY:
                raise
        time.sleep(wait)
    with open(path, "rb") as fh:
        return fh.read()


def read_gray(path) -> np.ndarray:
    """Read a trusted local dataset image as grayscale uint8; raise instead of returning None. While the computer has
    no open files left it waits, at most about two minutes; a missing or damaged image fails at once."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:  # OpenCV does not say why
        name = getattr(path, "name", path)
        try:
            data = _read_when_free(path)
        except OSError as exc:
            raise InputRejected(f"cannot read image {name}: {exc.strerror}") from exc
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) if data else None
        if img is None:
            raise InputRejected(f"cannot decode image {name}")
    return img
