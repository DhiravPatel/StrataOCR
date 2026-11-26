import io
import struct
import zlib

import numpy as np
import pytest
import torch
from PIL import Image

from strataocr.core.errors import InputRejected, LimitExceeded
from strataocr.preprocessing.input import InputLimits, decode_image, sniff_mime
from strataocr.preprocessing.pdf import rasterize_pdf
from strataocr.registry.checkpoint import load_training_state


def _png_header_only(w: int, h: int) -> bytes:
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"\x00" * 10)) + chunk(b"IEND", b"")
    )


def _png(w=64, h=32) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((h, w), 200, np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def test_decompression_bomb_rejected_before_decode():
    with pytest.raises(LimitExceeded):
        decode_image(_png_header_only(100_000, 100_000), InputLimits())


def test_oversized_bytes_rejected():
    with pytest.raises(LimitExceeded):
        decode_image(_png(), InputLimits(max_bytes=10))


@pytest.mark.parametrize("data", [b"", b"MZ\x90\x00 executable", b"<html><script>", b"\x89PNG\r\n\x1a\ntruncated"])
def test_malformed_or_unknown_rejected(data):
    with pytest.raises((InputRejected, LimitExceeded)):
        decode_image(data, InputLimits())


def test_extension_is_irrelevant_content_sniffed():
    assert sniff_mime(_png()) == "image/png"
    with pytest.raises(InputRejected):
        sniff_mime(b"GIF89a....")  # unsupported type


def test_tiny_image_rejected():
    with pytest.raises(InputRejected):
        decode_image(_png(4, 4), InputLimits())


def test_malformed_pdf_rejected():
    with pytest.raises(InputRejected):
        rasterize_pdf(b"%PDF-1.4\n garbage that is not a pdf", InputLimits(pdf_timeout_s=60))


def test_pdf_page_limit():
    imgs = [Image.fromarray(np.full((100, 80), 255, np.uint8))] * 3
    buf = io.BytesIO()
    imgs[0].save(buf, format="PDF", save_all=True, append_images=imgs[1:])
    with pytest.raises(LimitExceeded):
        rasterize_pdf(buf.getvalue(), InputLimits(max_pdf_pages=2, pdf_timeout_s=60))
    pages = rasterize_pdf(buf.getvalue(), InputLimits(max_pdf_pages=3, pdf_timeout_s=60))
    assert len(pages) == 3 and pages[0].dtype == np.uint8


class _Evil:
    def __reduce__(self):
        import os

        return (os.system, ("echo pwned > /tmp/strataocr_pwned",))


def test_training_state_loader_refuses_pickled_code(tmp_path):
    path = tmp_path / "evil.pt"
    torch.save({"model": _Evil()}, path)
    with pytest.raises(Exception):  # noqa: B017 - torch raises UnpicklingError for disallowed globals
        load_training_state(path)
    import os

    assert not os.path.exists("/tmp/strataocr_pwned")
