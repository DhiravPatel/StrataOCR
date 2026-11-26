from datetime import UTC, datetime

from strataocr.document.fields import extract_fields
from strataocr.pipeline.schema import Block, Line, OCRResult, Page, PageQuality, Word


def _word(text, x0, x1, score=0.9):
    return Word(polygon=[(x0, 0), (x1, 0), (x1, 20), (x0, 20)], text=text, score=score, detection_score=0.9,
                script=None)


def _line(lid, words):
    return Line(id=lid, polygon=[(0, 0), (500, 0), (500, 20), (0, 20)], text=" ".join(w.text for w in words),
                words=words, reading_order=0, script=None, language_hints=[], score=0.9, low_confidence=False)


def _result(blocks):
    page = Page(index=0, width=600, height=400, quality=PageQuality(blur_variance=1, contrast=1, skew_degrees=0),
                blocks=blocks, text="", warnings=[], timings_ms={})
    return OCRResult(request_id="r", created_at=datetime.now(UTC), source={}, models={}, preprocessing_version="t",
                     pages=[page], warnings=[], timings_ms={})


def test_colon_and_gap_key_values_with_provenance():
    b1 = Block(id="b1", type="form_field", polygon=[(0, 0)] * 4, reading_order=0, lines=[
        _line("l0", [_word("Invoice", 0, 60), _word("No:", 65, 90), _word("INV-1234", 100, 170)])])
    b2 = Block(id="b2", type="form_field", polygon=[(0, 0)] * 4, reading_order=1, lines=[
        _line("l1", [_word("Total", 0, 40), _word("₹1,250.00", 300, 380, score=0.4)])])
    f = extract_fields(_result([b1, b2]))
    kv = {k.key: k for k in f.key_values}
    assert kv["Invoice No"].value == "INV-1234"
    assert [r.word_index for r in kv["Invoice No"].value_source.refs] == [2]
    assert kv["Total"].value == "₹1,250.00" and kv["Total"].value_source.min_score == 0.4
    ents = {(e.type, e.text): e for e in f.entities}
    assert ("identifier", "INV-1234") in ents and ents[("amount", "₹1,250.00")].normalized == "1250.00"


def test_no_value_is_not_invented_and_ambiguity_flagged():
    b = Block(id="b", type="form_field", polygon=[(0, 0)] * 4, reading_order=0, lines=[
        _line("l0", [_word("Name:", 0, 50)]),
        _line("l1", [_word("Date:", 0, 50), _word("01/02/2024", 60, 140)]),
        _line("l2", [_word("Date:", 0, 50), _word("05/06/2024", 60, 140)]),
    ])
    f = extract_fields(_result([b]))
    name = [k for k in f.key_values if k.key == "Name"][0]
    assert name.value is None and name.value_source is None
    assert all(k.ambiguous for k in f.key_values if k.key == "Date")
    assert any("ambiguous" in w for w in f.warnings)
