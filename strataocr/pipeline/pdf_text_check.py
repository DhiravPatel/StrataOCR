"""Can a PDF page's own text be trusted? (ADR-0036, spec v2 §5.1)

The text layer of a PDF is data from an unknown program. It may be exact, or garbled (legacy Indic fonts, vowel signs
in visual order), invisible (another program's OCR of a scan), hidden, or cover only part of the page. Every check here
can only lower trust. The layer is reported next to the OCR result and never changes it.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from strataocr.core.aksara import DEPENDENTS, category
from strataocr.core.unicode import script_histogram
from strataocr.pipeline.schema import Page, PdfTextLayer
from strataocr.preprocessing.pdf_text import PageText

MAX_UNMAPPED = 0.005
MAX_INVISIBLE = 0.01
MAX_IMAGE_SHARE = 0.5
MIN_INK_RANGE = 24  # grey levels between the darkest and the lightest pixel of a visible line
MAX_BROKEN = 0.005  # share of words with an impossible vowel sign
MIN_SCRIPT_OVERLAP = 0.6
MIN_COVERAGE = 0.85  # share of OCR words that lie on a line of the text layer
MIN_AGREEMENT = 0.4  # with the OCR text at the same place; ADR-0036 has the measured separation

# Fonts that draw Indic letters on Latin codes (pre-Unicode typesetting). Their stored text is Latin gibberish.
LEGACY_FONTS = re.compile(
    r"kruti ?dev|devlys|chanakya|shree-?(dev|guj|ban|tam|tel|kan|mal|pun)?-?\d{3}|shivaji\d|dvb?w?-?tt|ml-?tt|bamini|"
    r"sutonnymj|lmg-?arun|gopika|terafont|anmollipi|asees|satluj", re.IGNORECASE)


def _broken(word: str) -> bool:
    """A vowel sign with no consonant to carry it: at the start of a word, or right after another vowel sign."""
    cats = [category(c) for c in word]
    start = next((i for i, c in enumerate(word) if c.isalnum() or cats[i] is not None), 0)
    if cats and cats[start] in DEPENDENTS and cats[start] not in ("Joiner", "Non_Joiner"):
        return True
    return any(a == b == "Vowel_Dependent" for a, b in zip(cats, cats[1:], strict=False))


def _pairs(text: str) -> Counter:
    s = "".join(c for c in text.casefold() if c.isalnum() or category(c) in DEPENDENTS)
    return Counter(zip(s, s[1:], strict=False)) if len(s) > 1 else Counter(s)


def _overlap(a: str, b: str) -> tuple[int, int]:
    pa, pb = _pairs(a), _pairs(b)
    return 2 * sum((pa & pb).values()), sum(pa.values()) + sum(pb.values())


def _script_overlap(a: str, b: str) -> float:
    ha, hb = script_histogram(a), script_histogram(b)
    na, nb = sum(ha.values()), sum(hb.values())
    if not na or not nb:
        return 1.0 if na == nb else 0.0
    return sum(min(ha.get(s, 0) / na, hb.get(s, 0) / nb) for s in ha)


def compare_with_ocr(layer: PageText, page: Page) -> tuple[float, float]:
    """(agreement, coverage). Agreement: Dice overlap of letter pairs between each line of the layer and the OCR words
    at the same place, pooled over the page. Comparing place by place matters: two different pages in one language
    share most of their letter pairs. Coverage: share of the OCR words that lie on a line of the layer."""
    words = [w for b in page.blocks for ln in b.lines for w in ln.words if any(c.isalnum() for c in w.text)]
    if not words:
        return 0.0, 1.0
    centres = np.array([np.mean(w.polygon, axis=0) for w in words])
    boxes = np.array([ln.box for ln in layer.lines])
    height = np.maximum(4.0, boxes[:, 3] - boxes[:, 1])
    pad = 0.25 * height[:, None]
    x, y = centres[None, :, 0], centres[None, :, 1]
    inside = ((x >= boxes[:, :1] - pad) & (x <= boxes[:, 2:3] + pad)
              & (y >= boxes[:, 1:2] - pad) & (y <= boxes[:, 3:4] + pad))
    off = np.where(inside, np.abs(y - (boxes[:, 1:2] + boxes[:, 3:4]) / 2), np.inf)
    nearest = off.argmin(axis=0)
    on_line: dict[int, list[int]] = {}
    for k in np.flatnonzero(inside.any(axis=0)):
        on_line.setdefault(int(nearest[k]), []).append(int(k))
    same = total = 0
    for i, ln in enumerate(layer.lines):
        ocr = "".join(words[k].text for k in sorted(on_line.get(i, []), key=lambda k: centres[k, 0]))
        s, t = _overlap(ln.text, ocr)
        same, total = same + s, total + t
    return same / total if total else 0.0, float(inside.any(axis=0).mean())


def _hidden(gray: np.ndarray, layer: PageText) -> bool:
    """A line of text with nothing visible where it should be: white text, covered text, or text off the page."""
    h, w = gray.shape[:2]
    for ln in layer.lines:
        x0, y0 = max(0, int(ln.box[0])), max(0, int(ln.box[1]))
        x1, y1 = min(w, int(np.ceil(ln.box[2])) + 1), min(h, int(np.ceil(ln.box[3])) + 1)
        if sum(c.isalnum() for c in ln.text) < 3:
            continue
        part = gray[y0:y1, x0:x1]
        if not part.size or int(part.max()) - int(part.min()) < MIN_INK_RANGE:
            return True
    return False


def check_text_layer(layer: PageText | None, gray: np.ndarray, page: Page) -> PdfTextLayer | None:
    """``page`` is the OCR result of the same page. None when the page has no text of its own."""
    if layer is None or not layer.lines or not layer.chars:
        return None
    text = "\n".join(ln.text for ln in layer.lines)
    words = text.split()
    issues = []
    if layer.truncated:
        issues.append("truncated")
    if layer.unmapped > MAX_UNMAPPED * layer.chars:
        issues.append("unmapped_characters")
    if layer.invisible > MAX_INVISIBLE * layer.chars:
        issues.append("invisible_text")
    if layer.image_share > MAX_IMAGE_SHARE:
        issues.append("page_is_an_image")
    if _hidden(gray, layer):
        issues.append("hidden_text")
    if sum(map(_broken, words)) > MAX_BROKEN * len(words):
        issues.append("broken_syllables")
    if any(LEGACY_FONTS.search(f) for f in layer.fonts):
        issues.append("legacy_font")
    share = None
    if page.error is not None or not page.text.strip():
        issues.append("not_verified")
    else:
        share, coverage = compare_with_ocr(layer, page)
        share = round(share, 4)
        if _script_overlap(page.text, text) < MIN_SCRIPT_OVERLAP:
            issues.append("script_mismatch")
        if coverage < MIN_COVERAGE:
            issues.append("partial_text")
        if share < MIN_AGREEMENT:
            issues.append("disagrees_with_ocr")
    return PdfTextLayer(text=text, reliable=not issues, issues=issues, ocr_agreement=share)
