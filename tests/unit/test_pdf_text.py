"""PDF text layer (ADR-0036): extraction, reliability checks and the labelled best_txt export."""

from __future__ import annotations

import numpy as np
import pytest

from strataocr.pipeline.export import export_result
from strataocr.pipeline.pdf_text_check import check_text_layer
from strataocr.pipeline.schema import Block, Line, OCRResult, Page, PageQuality, PdfTextLayer, Word
from strataocr.preprocessing.pdf_text import MAX_PAGE_CHARS, PageText, TextLine, extract_page_text
from tests.pdf_builder import make_pdf, text

KERNED = "[(Plain)-280(words)-280(only)] TJ"  # no space characters, as TeX writes them


def span(actual: str, glyphs: str, x: float) -> bytes:
    """Glyphs with their exact text attached, as Chromium stores each Indic syllable."""
    tag = b"/Span << /ActualText <FEFF" + actual.encode("utf-16-be").hex().encode() + b"> >> BDC\n"
    return tag + text(glyphs, x=x) + b"EMC\n"


def read(pdf: bytes) -> tuple[PageText, np.ndarray]:
    import pypdfium2 as pdfium

    page = pdfium.PdfDocument(pdf)[0]
    gray = page.render(scale=2, grayscale=True).to_numpy()
    gray = gray[..., 0] if gray.ndim == 3 else gray
    return extract_page_text(page, gray.shape[1], gray.shape[0]), gray


def lines(pdf: bytes) -> list[str]:
    return [ln.text for ln in read(pdf)[0].lines]


def test_lines_words_and_fonts():
    layer, _ = read(make_pdf([text("First line") + text("Second one", y=80)]))
    assert [ln.text for ln in layer.lines] == ["First line", "Second one"]
    assert layer.fonts == ["Helvetica"] and layer.unmapped == layer.invisible == 0 and layer.chars == 18


def test_pair_kerning_is_not_a_space_but_a_word_gap_is():
    assert lines(make_pdf([text("[(A)70(V)80(AT)20(AR)-280(T)90(o)-10(k)-10(yo)] TJ")])) == ["AVATAR Tokyo"]


@pytest.mark.parametrize("rotate,matrix", [(0, None), (90, "0 1 -1 0 200 10"), (180, "-1 0 0 -1 300 100"),
                                           (270, "0 -1 1 0 200 190"), (90, None), (0, "0 1 -1 0 200 10")])
def test_word_gaps_and_boxes_in_every_direction(rotate, matrix):
    layer, gray = read(make_pdf([text(KERNED, matrix=matrix)], rotate=rotate))
    assert [ln.text for ln in layer.lines] == ["Plain words only"]
    ys, xs = np.where(gray < 128)
    x0, y0, x1, y1 = layer.lines[0].box
    assert x0 - 1 <= xs.min() and y0 - 1 <= ys.min() and xs.max() <= x1 + 1 and ys.max() <= y1 + 1


def test_hyphen_at_a_line_end_keeps_the_lines_apart():
    assert lines(make_pdf([text("a hyphen-") + text("ated word", y=100)])) == ["a hyphen-", "ated word"]


def test_actual_text_replaces_glyphs_once_per_span():
    assert lines(make_pdf([span("कि", "ab", 40) + span("ताब", "cd", 60) + span("है", "ef", 100)])) == ["किताब है"]


def test_text_inside_a_moved_and_scaled_form_has_page_coordinates():
    form = span("कि", "ab", 40) + span("ताब", "cd", 60) + span("है", "ef", 100)
    layer, gray = read(make_pdf([b"q .5 0 0 .5 100 50 cm /X1 Do Q"], form=form, form_matrix="1 0 0 1 20 10"))
    assert [ln.text for ln in layer.lines] == ["किताब है"]
    ys, xs = np.where(gray < 128)
    assert np.allclose(layer.lines[0].box, (xs.min(), ys.min(), xs.max(), ys.max()), atol=2)


def test_character_limit_marks_the_page_truncated():
    part = "x" * 15_000  # PDFium cuts a single string at 32 KB
    layer, _ = read(make_pdf([b"".join(span(part, "ab", 40) for _ in range(MAX_PAGE_CHARS // len(part) + 5))]))
    assert layer.truncated
    assert layer.chars <= MAX_PAGE_CHARS + len(part)


def ocr_page(words: list[tuple[str, tuple[float, float, float, float]]]) -> Page:
    """An OCR page with the given (text, box) words, one line each."""
    out = []
    for i, (t, (x0, y0, x1, y1)) in enumerate(words):
        poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        out.append(Line(id=f"l{i}", polygon=poly, text=t, words=[Word(polygon=poly, text=t, score=0.9,
                        detection_score=0.9, script=None)], reading_order=i, script=None, language_hints=[],
                        direction="ltr", score=0.9, low_confidence=False))
    blocks = [Block(id="b", type="text", polygon=out[0].polygon, reading_order=0, lines=out)] if out else []
    return Page(index=0, width=800, height=400, rotation_applied=0, text="\n".join(t for t, _ in words), blocks=blocks,
                quality=PageQuality(blur_variance=1, contrast=1, skew_degrees=0), warnings=[], timings_ms={})


def verdict(layer: PageText, gray: np.ndarray, ocr: list[str] | None = None) -> PdfTextLayer:
    boxes = [ln.box for ln in layer.lines]
    page = ocr_page(list(zip(ocr or [ln.text for ln in layer.lines], boxes, strict=True)))
    got = check_text_layer(layer, gray, page)
    assert got is not None and got.reliable == (not got.issues)
    return got


def typed(s: str = "Plain words only", **facts) -> tuple[PageText, np.ndarray]:
    gray = np.full((400, 800), 255, np.uint8)
    gray[110:120, 60:300] = 0
    return PageText([TextLine(s, (50, 100, 310, 130))], chars=len(s), **facts), gray


def test_matching_text_is_reliable():
    layer, gray = read(make_pdf([text(KERNED) + text("Second line", y=80)]))
    got = verdict(layer, gray)
    assert got.reliable and got.ocr_agreement == 1.0 and got.text == "Plain words only\nSecond line"


def test_ocr_errors_do_not_reject_correct_text():
    assert verdict(*typed(), ocr=["Plaim words onIy"]).reliable


@pytest.mark.parametrize("facts,issue", [({"truncated": True}, "truncated"), ({"unmapped": 2}, "unmapped_characters"),
                                         ({"invisible": 5}, "invisible_text"),
                                         ({"image_share": 0.9}, "page_is_an_image"),
                                         ({"fonts": ["KrutiDev010"]}, "legacy_font")])
def test_each_page_fact_blocks_trust(facts, issue):
    assert verdict(*typed(**facts)).issues == [issue]


@pytest.mark.parametrize("bad,good", [("िकताब पढ़ो", "किताब पढ़ो"), ("ெதரியவில்ைல", "தெரியவில்லை"), ("রজনীেত", "রজনীতে")])
def test_visual_order_vowel_signs_are_broken_syllables(bad, good):
    assert "broken_syllables" in verdict(*typed(bad), ocr=[good]).issues
    assert verdict(*typed(good)).reliable


def test_different_words_at_the_same_place_disagree():
    assert verdict(*typed("Nothing here matches"), ocr=["Plain words only"]).issues == ["disagrees_with_ocr"]


def test_latin_codes_for_a_visible_indic_page_are_a_script_mismatch():
    assert "script_mismatch" in verdict(*typed("fdrkc i<+ks"), ocr=["किताब पढ़ो"]).issues


def test_text_covering_only_part_of_the_page():
    layer, gray = typed()
    page = ocr_page([("Plain words only", (50, 100, 310, 130)), ("Scanned", (50, 300, 200, 330))])
    got = check_text_layer(layer, gray, page)
    assert got is not None and got.issues == ["partial_text"]


def test_no_ocr_text_means_not_verified_and_no_stored_text_means_no_layer():
    layer, gray = typed()
    got = check_text_layer(layer, gray, ocr_page([]))
    assert got is not None and got.issues == ["not_verified"] and got.ocr_agreement is None
    assert check_text_layer(PageText(), gray, ocr_page([])) is None
    assert check_text_layer(None, gray, ocr_page([])) is None


@pytest.mark.parametrize("extra,issue", [(text("Secret words", y=60, pre="1 g"), "hidden_text"),
                                         (text("Secret words", y=60, pre="3 Tr"), "invisible_text"),
                                         (text("Secret words", x=40, y=-60), "hidden_text")])
def test_white_invisible_and_off_page_text_is_never_trusted(extra, issue):
    layer, gray = read(make_pdf([text("Visible words") + extra]))
    if len(layer.lines) == 1:  # the reader may drop text outside the page altogether
        assert layer.lines[0].text == "Visible words"
        return
    assert issue in verdict(layer, gray).issues


def test_best_txt_labels_each_page_and_txt_is_unchanged():
    pages = [ocr_page([("ocr text", (50, 100, 310, 130))]).model_copy(update={"index": i}) for i in range(3)]
    pages[0].pdf_text_layer = PdfTextLayer(text="stored text", reliable=True, issues=[], ocr_agreement=0.9)
    pages[1].pdf_text_layer = PdfTextLayer(text="garbled", reliable=False, issues=["legacy_font"], ocr_agreement=0.1)
    res = OCRResult(request_id="r", created_at="2026-12-08T00:00:00Z", source={}, models={}, preprocessing_version="p",
                    pages=pages, warnings=[], timings_ms={})
    best = export_result(res, "best_txt")[0].decode()
    assert best == "[page 1: PDF text layer]\nstored text\f[page 2: OCR]\nocr text\f[page 3: OCR]\nocr text\n"
    assert export_result(res, "txt")[0].decode() == "ocr text\focr text\focr text\n"
