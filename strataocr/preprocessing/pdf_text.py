"""Text stored inside a PDF (its text layer), read with PDFium (ADR-0036). Runs only in the sandboxed PDF child.

PDFium's own plain-text extraction is not usable for Indic text. It orders glyphs by position, so a reordered vowel
sign or a stacked consonant can land in the wrong place, and it inserts spaces from the first glyph's width only. Many
producers (Chromium, Skia) store the exact text of every multi-glyph syllable as ``/ActualText``. This module therefore
walks the text objects in stored order, uses ``/ActualText`` once per syllable, and decides spaces from stored space
glyphs or from the real gap between syllables. PDFium still supplies plain characters and line breaks.
"""

from __future__ import annotations

import ctypes
import math
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

MAX_PAGE_CHARS = 50_000  # a dense newspaper page has about 20,000
SPACE_EM = 0.12  # a gap wider than this share of the font size separates words (a normal space is 0.2-0.3)
WIDE_EM = 0.5  # always a separation, also on pages that store their spaces as glyphs (table cells, tabs)
STORED_SPACES = 0.03  # share of ink-less text objects from which a page is taken to store its spaces
MAX_OBJECTS = 100_000
MAX_FORM_DEPTH = 5
_HYPHEN = "\x02"  # PDFium's marker for a hyphen at the end of a line; no line break character follows it


@dataclass
class TextLine:
    text: str
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in rendered-page pixels, top-left origin


@dataclass
class PageText:
    """Raw facts about one page's text layer; ``pipeline.pdf_text_check`` decides whether it can be trusted."""

    lines: list[TextLine] = field(default_factory=list)
    chars: int = 0  # characters other than white space
    unmapped: int = 0  # characters without a usable Unicode value
    invisible: int = 0  # characters drawn in an invisible render mode
    image_share: float = 0.0  # share of the page covered by the largest image
    fonts: list[str] = field(default_factory=list)
    truncated: bool = False


def _unusable(ch: str) -> bool:
    return ch == "�" or unicodedata.category(ch) in ("Co", "Cn", "Cs", "Cc")


def _pdf_string(data: bytes) -> str:
    """A PDF text string: UTF-16 or UTF-8 with a byte-order mark, otherwise (nearly) Latin-1."""
    for bom, codec in ((b"\xfe\xff", "utf-16-be"), (b"\xff\xfe", "utf-16-le"), (b"\xef\xbb\xbf", "utf-8")):
        if data.startswith(bom):
            return data[len(bom):].decode(codec, "replace")
    return data.decode("latin-1")


def _actual_text(raw: Any, obj: Any) -> tuple[int, str] | None:
    """(identity, text) of the innermost ``/ActualText`` span around a text object. All glyphs of a span share it."""
    for i in reversed(range(raw.FPDFPageObj_CountMarks(obj))):
        mark = raw.FPDFPageObj_GetMark(obj, i)
        if not mark or raw.FPDFPageObjMark_GetParamValueType(mark, b"ActualText") != raw.FPDF_OBJECT_STRING:
            continue
        size = ctypes.c_ulong()
        raw.FPDFPageObjMark_GetParamBlobValue(mark, b"ActualText", None, 0, size)
        if not 0 < size.value <= 4 * MAX_PAGE_CHARS:
            return None
        data = (ctypes.c_ubyte * size.value)()
        raw.FPDFPageObjMark_GetParamBlobValue(mark, b"ActualText", data, size.value, size)
        text = _pdf_string(bytes(data))
        return ctypes.cast(mark, ctypes.c_void_p).value or 0, text
    return None


@dataclass
class _Char:
    text: str
    line: int
    left: float
    right: float
    bottom: float
    top: float
    em: float
    space_before: bool  # PDFium saw a word gap here
    turn: int  # quarter turns counter-clockwise of the writing direction, in page space


@dataclass
class _Piece:
    """One text object, or all objects of one ``/ActualText`` span."""

    chars: list[_Char]
    bounds: list[float] | None  # left, bottom, right, top of the ink; None for a stored space
    span: str | None = None
    invisible: bool = False


def _turned(b: list[float], turn: int) -> list[float]:
    """The box after rotating the page ``turn`` quarter turns clockwise: text written that way then runs rightwards."""
    for _ in range(turn % 4):
        b = [b[1], -b[2], b[3], -b[0]]
    return b


def _key(handle: Any) -> int:
    return ctypes.cast(handle, ctypes.c_void_p).value or 0


def _page_chars(raw: Any, tp: Any, count: int, out: PageText) -> dict[int, list[_Char]]:
    """PDFium's characters grouped by text object, with the line each one is on."""
    by_object: dict[int, list[_Char]] = {}
    line, space = 0, False
    fonts: set[str] = set()
    name, flags = ctypes.create_string_buffer(256), ctypes.c_int()
    for k in range(count):
        ch = chr(raw.FPDFText_GetUnicode(tp, k))
        if raw.FPDFText_IsGenerated(tp, k) == 1:
            line += ch == "\n"
            space = True
            continue
        obj = raw.FPDFText_GetTextObject(tp, k)
        if not obj:
            continue
        hyphen = ch == _HYPHEN
        if hyphen:
            ch = "-"
        elif not ch.isspace() and (raw.FPDFText_HasUnicodeMapError(tp, k) == 1 or _unusable(ch)):
            ch = "\ufffd"
        if raw.FPDFText_GetFontInfo(tp, k, name, len(name), flags):
            fonts.add(name.value.decode("utf-8", "replace"))
        rect, m = raw.FS_RECTF(), raw.FS_MATRIX()
        raw.FPDFText_GetLooseCharBox(tp, k, rect)
        raw.FPDFText_GetMatrix(tp, k, m)
        em = raw.FPDFText_GetFontSize(tp, k) * (math.hypot(m.a, m.b) or 1.0)
        by_object.setdefault(_key(obj), []).append(
            _Char(ch, line, rect.left, rect.right, rect.bottom, rect.top, em, space,
                  round(math.degrees(math.atan2(m.b, m.a)) / 90) % 4))
        space = False
        line += hyphen
    out.fonts = sorted({re.sub(r"^[A-Z]{6}\+", "", f) for f in fonts if f})[:50]
    return by_object


_Matrix = tuple[float, float, float, float, float, float]


def _objects(raw: Any, page: Any) -> Iterator[tuple[Any, int, list[float]]]:
    """(handle, type, bounds on the page) of every text and image object in stored order, also inside forms. PDFium
    gives the bounds of an object inside a form in the form's own coordinates. Yields type -1 for other objects, so
    the caller can count everything."""

    def walk(count: int, get: Any, parent: Any, to_page: _Matrix, depth: int) -> Iterator[tuple[Any, int, list[float]]]:
        a, b, c, d, e, f = to_page
        for i in range(count):
            obj = get(parent, i)
            if not obj:
                continue
            kind = raw.FPDFPageObj_GetType(obj)
            if kind == raw.FPDF_PAGEOBJ_FORM and depth < MAX_FORM_DEPTH:
                m = raw.FS_MATRIX()
                raw.FPDFPageObj_GetMatrix(obj, m)
                inner = (m.a * a + m.b * c, m.a * b + m.b * d, m.c * a + m.d * c, m.c * b + m.d * d,
                         m.e * a + m.f * c + e, m.e * b + m.f * d + f)
                yield obj, -1, []
                yield from walk(raw.FPDFFormObj_CountObjects(obj), raw.FPDFFormObj_GetObject, obj, inner, depth + 1)
                continue
            box = [ctypes.c_float() for _ in range(4)]
            if kind not in (raw.FPDF_PAGEOBJ_TEXT, raw.FPDF_PAGEOBJ_IMAGE) or not raw.FPDFPageObj_GetBounds(obj, *box):
                yield obj, -1, []
                continue
            left, bottom, right, top = (v.value for v in box)
            corners = [(a * x + c * y + e, b * x + d * y + f) for x in (left, right) for y in (bottom, top)]
            xs, ys = zip(*corners, strict=True)
            yield obj, kind, [min(xs), min(ys), max(xs), max(ys)]

    yield from walk(raw.FPDFPage_CountObjects(page), raw.FPDFPage_GetObject, page, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0), 1)


def _pieces(raw: Any, page: Any, chars: dict[int, list[_Char]], out: PageText) -> list[_Piece]:
    """Text objects in stored order; also records the largest image's share of the page."""
    x0, y0, x1, y1 = page.get_bbox()
    area = max(1e-6, (x1 - x0) * (y1 - y0))
    pieces: list[_Piece] = []
    spans: dict[int, _Piece] = {}
    hidden = (raw.FPDF_TEXTRENDERMODE_INVISIBLE, raw.FPDF_TEXTRENDERMODE_CLIP)
    for n, (obj, kind, bounds) in enumerate(_objects(raw, page)):
        if n >= MAX_OBJECTS:
            out.truncated = True
            break
        if not bounds:
            continue
        left, bottom, right, top = bounds
        if kind == raw.FPDF_PAGEOBJ_IMAGE:
            w, h = min(right, x1) - max(left, x0), min(top, y1) - max(bottom, y0)
            out.image_share = round(max(out.image_share, max(0.0, w) * max(0.0, h) / area), 4)
            continue
        own = chars.get(_key(obj), [])
        ink = [left, bottom, right, top] if right > left and top > bottom else None
        actual = _actual_text(raw, obj)
        if actual is not None and actual[0] in spans:
            piece = spans[actual[0]]
            piece.chars += own
            if ink is not None:
                b = piece.bounds
                piece.bounds = ink if b is None else [min(b[0], left), min(b[1], bottom), max(b[2], right),
                                                      max(b[3], top)]
            continue
        piece = _Piece(list(own), ink, actual[1] if actual else None,
                       raw.FPDFTextObj_GetTextRenderMode(obj) in hidden)
        if actual is not None:
            spans[actual[0]] = piece
        pieces.append(piece)
    return pieces


def extract_page_text(page: Any, width: int, height: int) -> PageText:
    """``page``: a pypdfium2 page; ``width``/``height``: size of its rendered image."""
    import pypdfium2.raw as raw

    out = PageText()
    tp = page.get_textpage()
    count = raw.FPDFText_CountChars(tp)
    out.truncated = count > MAX_PAGE_CHARS
    pieces = _pieces(raw, page, _page_chars(raw, tp, min(count, MAX_PAGE_CHARS), out), out)
    blank = sum(p.bounds is None for p in pieces)
    stored_spaces = blank >= max(2, STORED_SPACES * len(pieces))
    buf: list[str] = []
    box: list[float] | None = None
    line: tuple[int, int] | None = None  # PDFium line number, writing direction
    space = False
    after_span = False

    def to_pixels(b: list[float]) -> tuple[float, float, float, float]:
        pts = []
        for x, y in ((b[0], b[1]), (b[2], b[3])):
            dx, dy = ctypes.c_int(), ctypes.c_int()
            raw.FPDF_PageToDevice(page, 0, 0, width, height, 0, x, y, dx, dy)
            pts.append((float(dx.value), float(dy.value)))
        (ax, ay), (bx, by) = pts
        return min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)

    def flush() -> None:
        nonlocal buf, box, space
        text = " ".join(unicodedata.normalize("NFC", "".join(buf)).split())
        if text and box is not None and line is not None:
            out.lines.append(TextLine(text, to_pixels(_turned(box, -line[1]))))
        buf, box, space = [], None, False

    def add(text: str, b: list[float], em: float, at: tuple[int, int], pdfium_gap: bool, span: bool) -> None:
        nonlocal box, line, space, after_span
        if line is not None and at != line:
            flush()
        line, b = at, _turned(b, at[1])
        if box is not None:
            gap = b[0] - box[2]
            # Next to a span PDFium's own word gaps are unreliable; between plain characters both must agree.
            near = gap > SPACE_EM * em and not stored_spaces if span or after_span else (
                pdfium_gap and gap > SPACE_EM * em)
            if space or near or gap > WIDE_EM * em or b[2] < box[0]:
                buf.append(" ")
        space, after_span = False, span
        box = list(b) if box is None else [min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3])]
        buf.append(text)

    for p in pieces:
        if p.span is not None:
            text = "".join("\ufffd" if _unusable(c) and not c.isspace() else c for c in p.span)
            if p.bounds is None or not text.strip():
                space = space or p.bounds is None or text.isspace()
                continue
            first = p.chars[0] if p.chars else None
            size = first.em if first else p.bounds[3] - p.bounds[1]
            add(text, p.bounds, size, (first.line, first.turn) if first else (line or (0, 0)), False, True)
            solid = [c for c in text if not c.isspace()]
        else:
            solid = []
            if p.bounds is None and not any(c.text.strip() for c in p.chars):
                space = True
                continue
            for c in p.chars:
                if c.text.isspace():
                    space = True
                    continue
                add(c.text, [c.left, c.bottom, c.right, c.top], c.em, (c.line, c.turn), c.space_before, False)
                solid.append(c.text)
        out.chars += len(solid)
        out.unmapped += solid.count("\ufffd")
        out.invisible += len(solid) if p.invisible else 0
        if out.chars > MAX_PAGE_CHARS:
            out.truncated = True
            break
    flush()
    return out
