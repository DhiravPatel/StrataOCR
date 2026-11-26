"""Searchable PDF export: the original page image plus an invisible OCR text layer (spec §7).

- Each page is drawn as an image; each recognized word is added as invisible text (render mode 3)
  positioned and horizontally scaled to the word's bounding box (page pixels -> PDF points at ``dpi``).
- Fonts: approved OFL Noto fonts (SHA-verified via FontRegistry), embedded once per document per font;
  each word is split into script runs so every code point uses a font that covers it.
- Text is inserted as Unicode code points without shaping. Copy/paste and search return the recognized
  Unicode (verified by extraction in tests, including Indic scripts). Selection highlight geometry is
  approximate inside a word. PDFium exposes no metadata setter, so the OCR-derived nature is stated by the
  CLI/API and docs rather than inside the file.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as raw
from PIL import Image

from strataocr.core.errors import ValidationFailed
from strataocr.pipeline.schema import OCRResult
from strataocr.synthetic.fonts import FontRegistry, FontSpec
from strataocr.synthetic.render import segment_runs

_REGISTRY: FontRegistry | None = None


def _fonts() -> FontRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = FontRegistry.load()
    return _REGISTRY


class _Writer:
    def __init__(self, doc: pdfium.PdfDocument):
        self.doc = doc
        self.handles: dict[str, object] = {}
        self.keepalive: list[object] = []  # font bytes must outlive the document

    def font(self, spec: FontSpec):
        if spec.id not in self.handles:
            data = spec.path.read_bytes()
            buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
            handle = raw.FPDFText_LoadFont(self.doc.raw, buf, len(data), raw.FPDF_FONT_TRUETYPE, 1)
            if not handle:
                raise ValidationFailed(f"PDFium could not load font {spec.id}")
            self.keepalive.append(buf)
            self.handles[spec.id] = handle
        return self.handles[spec.id]

    def text_obj(self, spec: FontSpec, text: str, size: float):
        obj = raw.FPDFPageObj_CreateTextObj(self.doc.raw, self.font(spec), ctypes.c_float(size))
        enc = (text + "\x00").encode("utf-16-le")
        arr = (ctypes.c_ushort * (len(enc) // 2)).from_buffer_copy(enc)
        raw.FPDFText_SetText(obj, arr)
        raw.FPDFTextObj_SetTextRenderMode(obj, raw.FPDF_TEXTRENDERMODE_INVISIBLE)
        return obj


def _width(obj) -> float:
    left, bottom, right, top = (ctypes.c_float() for _ in range(4))
    raw.FPDFPageObj_GetBounds(obj, *(ctypes.byref(v) for v in (left, bottom, right, top)))
    return max(1e-3, right.value - left.value)


def _word_runs(text: str, reg: FontRegistry):
    from strataocr.core.unicode import scripts_in

    primary = {}
    for script in scripts_in(text):
        opts = reg.for_script(script, "regular")
        if not opts:
            return None
        primary[script] = opts[0]
    fallback = reg.by_id.get("notosans-regular") or reg.for_script("Latin", "regular")[0]
    try:
        return segment_runs(text, primary, fallback)
    except ValidationFailed:
        return None


def build_searchable_pdf(result: OCRResult, page_images: list[np.ndarray], dpi: float = 150.0) -> bytes:
    if len(page_images) != len(result.pages):
        raise ValidationFailed("page image count does not match the OCR result")
    reg = _fonts()
    doc = pdfium.PdfDocument.new()
    writer = _Writer(doc)
    scale = 72.0 / dpi
    skipped = 0
    for img, page in zip(page_images, result.pages, strict=True):
        h, w = img.shape[:2]
        if (w, h) != (page.width, page.height):
            raise ValidationFailed(f"page {page.index}: image size does not match result")
        pw, ph = w * scale, h * scale
        pdf_page = doc.new_page(pw, ph)
        image = pdfium.PdfImage.new(doc)
        image.set_bitmap(pdfium.PdfBitmap.from_pil(Image.fromarray(img).convert("RGB")))
        image.set_matrix(pdfium.PdfMatrix().scale(pw, ph))
        pdf_page.insert_obj(image)
        for block in page.blocks:
            for line in block.lines:  # one text line per OCR line; PDFium inserts line breaks
                for wi, word in enumerate(line.words):
                    # A trailing space keeps words separated in copy/paste (PDFium does not infer it here).
                    text = word.text + (" " if wi < len(line.words) - 1 else "")
                    runs = _word_runs(text, reg)
                    if not runs:
                        skipped += 1
                        continue
                    xs = [p[0] for p in word.polygon]
                    ys = [p[1] for p in word.polygon]
                    x0, x1, y1 = min(xs) * scale, max(xs) * scale, max(ys) * scale
                    size = max(1.0, (max(ys) - min(ys)) * scale * 0.8)
                    objs = [writer.text_obj(r.font, r.text, size) for r in runs]
                    natural = sum(_width(o) for o in objs)
                    sx = (x1 - x0) / natural if natural > 0 else 1.0
                    x = x0
                    baseline = ph - y1 + 0.2 * size  # pdf y axis points up
                    for o in objs:
                        ow = _width(o)
                        raw.FPDFPageObj_Transform(o, sx, 0, 0, 1, x, baseline)
                        raw.FPDFPage_InsertObject(pdf_page.raw, o)
                        x += ow * sx
        pdf_page.gen_content()
    import io

    buf = io.BytesIO()
    doc.save(buf)
    data = buf.getvalue()
    del writer
    return data
