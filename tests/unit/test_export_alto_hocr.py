"""ALTO v4 and hOCR exports (spec v2 §21, REQ-EXP-001)."""

from datetime import UTC, datetime
from html.parser import HTMLParser
from xml.etree import ElementTree as ET

import pytest

from strataocr.pipeline.export import ALTO_NS, EXTENSIONS, FORMATS, export_result
from strataocr.pipeline.schema import Block, Line, OCRResult, Page, PageQuality, Warning_, Word

A = f"{{{ALTO_NS}}}"


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _line(lid, order, text, words, poly):
    return Line(id=lid, polygon=poly, text=text, reading_order=order, script="Devanagari", language_hints=["hi"],
                score=0.9, low_confidence=False,
                words=[Word(polygon=p, text=t, score=s, detection_score=0.9, script=None) for t, p, s in words])


def _result():
    l0 = _line("l0", 0, "नमस्ते दुनिया", [("नमस्ते", _rect(10.4, 20.2, 60.6, 40.9), 0.95),
                                          ("दुनिया", _rect(70, 20, 120, 41), 0.42)], _rect(10.4, 20.2, 120, 41))
    l1 = _line("l1", 1, 'a<b & "c"\x01', [], _rect(10, 50, 200, 70))  # no word geometry; markup + a control char
    q = PageQuality(blur_variance=1, contrast=1, skew_degrees=0)
    page = Page(index=0, width=300, height=400, quality=q, text="", warnings=[], timings_ms={}, blocks=[
        Block(id="b1", type="paragraph", polygon=_rect(10, 50, 200, 70), reading_order=1, lines=[l1]),
        Block(id="b0", type="title", polygon=_rect(10, 20, 120, 41), reading_order=0, lines=[l0]),
        Block(id="f0", type="figure", polygon=_rect(0, 100, 50, 150), reading_order=2, lines=[])])
    failed = Page(index=1, width=10, height=10, quality=q, blocks=[], text="", warnings=[], timings_ms={},
                  error=Warning_(code="decode_failed", message="x"))
    return OCRResult(request_id="req_1", document_id="doc_1", created_at=datetime(2026, 12, 3, tzinfo=UTC),
                     source={"filename": "../../secret/path.png"}, models={}, preprocessing_version="t",
                     pages=[page, failed], warnings=[], timings_ms={})


def test_formats_have_extensions():
    assert {"alto", "hocr"} <= set(FORMATS) and set(FORMATS) == set(EXTENSIONS)


def test_alto_v4_structure_geometry_and_reading_order():
    content, media = export_result(_result(), "alto")
    assert media.startswith("application/xml") and content.startswith(b"<?xml version='1.0' encoding='utf-8'?>")
    root = ET.fromstring(content)
    assert root.tag == f"{A}alto"
    assert root.find(f"{A}Description/{A}MeasurementUnit").text == "pixel"
    assert root.find(f"{A}Description/{A}sourceImageInformation/{A}fileName").text == "doc_1"  # not the client path
    assert b"secret" not in content
    desc = root.find(f"{A}Description/{A}Processing/{A}processingStepDescription").text
    assert "not calibrated" in desc and "may contain recognition errors" in desc
    pages = root.findall(f"{A}Layout/{A}Page")
    assert [p.get("PHYSICAL_IMG_NR") for p in pages] == ["1", "2"] and pages[1].get("PC") == "0"
    assert (pages[0].get("WIDTH"), pages[0].get("HEIGHT")) == ("300", "400")
    blocks = pages[0].findall(f"{A}PrintSpace/{A}TextBlock")
    assert [b.get("ID") for b in blocks] == ["p0_b0", "p0_b1"]  # reading order, not storage order
    assert pages[0].find(f"{A}PrintSpace/{A}Illustration").get("ID") == "p0_f0"
    line = blocks[0].find(f"{A}TextLine")
    strings = line.findall(f"{A}String")
    assert [s.get("CONTENT") for s in strings] == ["नमस्ते", "दुनिया"]
    assert len(line.findall(f"{A}SP")) == 1
    # outward-rounded boxes: 10.4..60.6 x 20.2..40.9 -> HPOS 10, VPOS 20, WIDTH 51, HEIGHT 21
    assert [strings[0].get(k) for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT")] == ["10", "20", "51", "21"]
    assert [s.get("WC") for s in strings] == ["0.9500", "0.4200"]
    # a line without word geometry is one String; markup is escaped by the serializer; control chars replaced
    s1 = blocks[1].find(f"{A}TextLine/{A}String")
    assert s1.get("CONTENT") == 'a<b & "c"�'


class _Collect(HTMLParser):
    def __init__(self):
        super().__init__()
        self.els, self.text = [], []

    def handle_starttag(self, tag, attrs):
        self.els.append((tag, dict(attrs)))

    def handle_data(self, data):
        self.text.append(data)


def test_hocr_classes_bbox_and_escaping():
    content, media = export_result(_result(), "hocr")
    assert media.startswith("text/html")
    doc = content.decode()
    assert "<script" not in doc and "secret" not in doc and "\x01" not in doc
    p = _Collect()
    p.feed(doc)
    by_class: dict[str, list[dict]] = {}
    for _tag, attrs in p.els:
        by_class.setdefault(attrs.get("class", ""), []).append(attrs)
    meta = {a.get("name"): a.get("content") for t, a in p.els if t == "meta" and a.get("name")}
    assert meta["ocr-system"].startswith("StrataOCR") and "ocrx_word" in meta["ocr-capabilities"]
    assert [a["title"] for a in by_class["ocr_page"]] == ["bbox 0 0 300 400; ppageno 0", "bbox 0 0 10 10; ppageno 1"]
    assert [a["id"] for a in by_class["ocr_line"]] == ["p0_b0_l0", "p0_b1_l1"]
    words = by_class["ocrx_word"]
    assert words[0]["title"] == "bbox 10 20 61 41; x_wconf 95" and words[1]["title"].endswith("x_wconf 42")
    assert "a<b & \"c\"�" in "".join(p.text)  # escaped in the markup, restored by an HTML parser


@pytest.mark.parametrize("fmt", ["alto", "hocr"])
def test_empty_result_exports(fmt):
    r = _result()
    r.pages = []
    content, _ = export_result(r, fmt)
    assert content.strip()


def test_ids_are_sanitized_xml_names():
    r = _result()
    r.pages[0].blocks[0].id = 'b 1"<x>'
    root = ET.fromstring(export_result(r, "alto")[0])
    ids = [e.get("ID") for e in root.iter() if e.get("ID")]
    assert "p0_b_1__x_" in ids and len(ids) == len(set(ids))
    assert all(i.replace("_", "").replace("-", "").replace(".", "").isalnum() for i in ids)
    assert b'id="p0_b_1__x_"' in export_result(r, "hocr")[0]


def test_html_block_types_including_layout_v2_classes():
    r = _result()
    page = r.pages[0]
    for t in ("footer", "footnote", "signature", "stamp"):
        page.blocks.append(Block(id=f"x{t}", type=t, polygon=_rect(0, 0, 5, 5), reading_order=9,
                                 lines=[_line(f"l{t}", 9, t, [], _rect(0, 0, 5, 5))]))
    html_doc = export_result(r, "html")[0].decode()
    assert '<h1 class="title">' in html_doc and '<p class="paragraph">' in html_doc
    assert '<footer class="footer">footer</footer>' in html_doc
    assert '<aside class="footnote" role="note">footnote</aside>' in html_doc
    assert '<p class="signature">signature</p>' in html_doc and '<p class="stamp">stamp</p>' in html_doc
