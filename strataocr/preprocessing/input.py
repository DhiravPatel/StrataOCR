"""Untrusted input handling: content sniffing, size/pixel/page limits, safe decoding (ADR-0011)."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

from strataocr.core.errors import InputRejected, LimitExceeded


@dataclass(frozen=True)
class InputLimits:
    max_bytes: int = 50 * 1024 * 1024
    max_pixels: int = 40_000_000
    max_side: int = 12_000
    min_side: int = 8
    max_pdf_pages: int = 50
    pdf_dpi: int = 200
    pdf_timeout_s: float = 120.0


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


def decode_image(data: bytes, limits: InputLimits) -> np.ndarray:
    """Decode an image to grayscale uint8, enforcing pixel limits *before* full decompression."""
    check_size(data, limits)
    mime = sniff_mime(data)
    if mime == "application/pdf":
        raise InputRejected("PDF given where an image was expected")
    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            if w * h > limits.max_pixels or max(w, h) > limits.max_side:
                raise LimitExceeded(f"image dimensions {w}x{h} exceed limits")
            if min(w, h) < limits.min_side:
                raise InputRejected(f"image too small ({w}x{h})")
            if getattr(im, "n_frames", 1) > 1:
                im.seek(0)  # multi-frame TIFF/WebP: first frame only (documented limitation)
            upright = ImageOps.exif_transpose(im)
            gray = upright.convert("L")
            gray.load()
            return np.asarray(gray, dtype=np.uint8).copy()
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


def read_gray(path) -> np.ndarray:
    """Read a trusted local dataset image as grayscale uint8; raise instead of returning None."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise InputRejected(f"cannot decode image {getattr(path, 'name', path)}")
    return img
