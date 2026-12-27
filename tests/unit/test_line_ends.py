"""Words printed over a line end are whole in the running text; words, lines and geometry stay as printed (ADR-0045)."""

from __future__ import annotations

import threading
from dataclasses import asdict, make_dataclass
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pytest

from strataocr.core.hashing import sha256_file
from strataocr.core.io import atomic_write_json
from strataocr.core.unicode import is_normalized
from strataocr.data.manifest import PageTextRecord
from strataocr.evaluation.pagetext_eval import _outside_regions, _reading
from strataocr.pipeline.calibration import config_fingerprint, settings_in_use
from strataocr.pipeline.cleanup import line_end_words
from strataocr.pipeline.export import export_result
from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig
from strataocr.pipeline.reading_order import Box
from strataocr.pipeline.schema import OCRResult, Page
from strataocr.recognition.language_model import KNESER_NEY, WordLanguageModel
from strataocr.recognition.word_counts import FORMAT, WordCounts, counts_dir

GAIN = 4.0


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    """Counts of old books that know "gaberlunzie", "well", "known" and "గ్రంథాలయోద్యమము"."""
    root = tmp_path_factory.mktemp("artifacts")
    out = counts_dir(root, "old-v1")
    out.mkdir(parents=True)
    (out / "en.tsv").write_text("the\t500\nof\t300\nwell\t90\nknown\t80\nsat\t20\ngaberlunzie\t9\n", encoding="utf-8")
    (out / "te.tsv").write_text("మరియు\t500\nఆ\t300\nఈ\t300\nగ్రంథాలయోద్యమము\t9\n", encoding="utf-8")
    atomic_write_json(out / "counts.json", {"format": FORMAT, "files": {
        lang: {"sha256": sha256_file(out / f"{lang}.tsv")} for lang in ("en", "te")}})
    return root


@pytest.fixture(scope="module")
def gain(artifacts):
    return WordLanguageModel(0.5, WordCounts(counts_dir(artifacts, "old-v1")), KNESER_NEY).join_gain


def _joined(gain, *lines: str, right: tuple[float, ...] = (), below: float = 30, min_gain: float = GAIN):
    """``line_end_words`` of lines 20 high that all end at 400, or at ``right``."""
    ends = [*right, *[400.0] * (len(lines) - len(right))]
    boxes = [Box(10, below * n, x, below * n + 20) for n, x in enumerate(ends)]
    return line_end_words([x.split() for x in lines], boxes, gain, min_gain)


def test_a_hyphen_joins_and_goes_only_when_the_word_is_known_without_it(gain):
    assert _joined(gain, "the gaber-", "lunzie sat") == {0: "gaberlunzie"}
    assert _joined(gain, "the gaber\u2010", "lunzie, sat") == {0: "gaberlunzie,"}
    assert _joined(gain, "ఆ గ్రంథాలయో-", "ద్యమము ఈ") == {0: "గ్రంథాలయోద్యమము"}  # ends in a vowel sign
    assert _joined(gain, "a well-", "known the") == {0: "well-known"}


def test_a_hyphen_between_two_words_stays_whatever_the_word_counts_say():
    for left, right in (("hush-", "hush,"), ("बड़े-", "बड़े।"), ("Anglo-", "Saxon")):  # said twice, and a name
        assert _joined(lambda a, b: 9.0, f"a {left}", f"{right} of") == {0: left + right}
    assert _joined(lambda a, b: 9.0, "A DIS-", "TRICT OF") == {0: "DISTRICT"}
    assert _joined(lambda a, b: 9.0, "का-", "की") == {0: "काकी"}  # only the vowel signs differ


def test_without_a_hyphen_the_word_counts_decide(gain):
    assert _joined(gain, "ఆ గ్రంథాలయో", "ద్యమము, ఈ") == {0: "గ్రంథాలయోద్యమము,"}
    for mark in ".:;?\u2013\u2014":  # a hyphen read as something else
        assert _joined(gain, f"the gaber{mark}", "lunzie sat") == {0: "gaberlunzie"}
    for left, right in (("i.", "e. of"), ("U.", "S., of"), ("sat.", "The"), ("M.", "Ag"), ("ha;", "ha of")):
        assert not _joined(lambda a, b: 9.0, f"the {left}", right)  # initials, a new sentence, a word said twice


@pytest.mark.parametrize("lines", [
    ("the gaber", "lunzie sat"),  # English books print a hyphen
    ("ఆ మరియు", "ఈ ఆ"), ("ఆ ఆ", "ఆ ఈ"),  # two words, and one said twice
    ("the gaber!", "lunzie sat"), ("the gaber —", "lunzie sat"), ("the gaber--", "lunzie sat"),
    ("the gaber-", "“lunzie sat"),
    ("the 12-", "13 of"), ("the ab-", "12 of"), ("the gaber-", "ద్యమము"),  # numbers, codes, two scripts
    ("the gaberlunzie",), (),
])
def test_other_line_ends_stay(gain, lines):
    assert _joined(gain, *lines) == {}


def test_only_a_full_line_goes_on_in_the_line_below(gain):
    lines = "ఆ గ్రంథాలయో", "ద్యమము ఈ"
    assert _joined(gain, *lines, right=(385, 400)) and not _joined(gain, *lines, right=(370, 400))  # verse, last lines
    assert not _joined(gain, *lines, below=5)  # side by side: the columns of a list
    assert not _joined(gain, *lines, min_gain=1000)


def test_columns_read_row_by_row_do_not_go_on_in_each_other():
    boxes = [Box(10, 0, 200, 20), Box(220, 0, 400, 20), Box(10, 30, 200, 50), Box(220, 30, 400, 50)]
    assert line_end_words([["a", "cut-"], ["b", "cut-"], ["c", "cut-"], ["d"]], boxes, lambda a, b: 9.0, GAIN) == {}


def test_the_whole_word_is_nfc():
    left, right = "அவ\u0bc6", "\u0bbeரு"  # the two halves of one vowel sign
    assert not is_normalized(left + right)
    for mark in ("", "-", "."):
        assert _joined(lambda a, b: 9.0, f"ஒரு {left}{mark}", right) == {0: "அவ\u0bcaரு"}


def test_a_word_over_three_lines_is_joined_once():
    assert _joined(lambda a, b: 9.0, "of a-", "b-", "c-", "d of") == {0: "ab-", 2: "cd"}


def _read(artifacts, lines: list[tuple[str, int]], region: str = "paragraph", **cfg) -> Page:
    """``OCRPipeline._process_page`` on lines (text, right end) of words 20 high."""
    found, read = [], []
    for n, (text, end) in enumerate(lines):
        words = text.split()
        wide = (end - 10) / len(words)
        for k, word in enumerate(words):
            a, b, y = 10 + k * wide, 10 + (k + 1) * wide - 6 * (k + 1 < len(words)), 20 + 30 * n
            box = np.array([[a, y], [b, y], [b, y + 20], [a, y + 20]], float)
            found.append(SimpleNamespace(polygon=box, score=0.9))
            read.append(SimpleNamespace(text=word, score=0.9, char_scores=[0.9] * len(word)))
    pipe = object.__new__(OCRPipeline)
    pipe.cfg = PipelineConfig(**{"detect_orientation": False, "page_script_prior": False, "noise_script_score": None,
                                 "skip_outside_page": False, "word_counts": "old-v1", "join_line_ends": GAIN, **cfg})
    pipe._artifacts, pipe._count_lms = artifacts, {}
    pipe._lock, pipe._partner, pipe.table_model = threading.Lock(), None, None
    pipe.detector = SimpleNamespace(detect=lambda gray, **k: found)
    pipe.recognizer = SimpleNamespace(recognize=lambda crops, **k: read)
    whole = SimpleNamespace(category=region, score=0.9, box=(0, 0, 400, 200))
    pipe.layout = SimpleNamespace(predict=lambda *a, **k: [whole])
    pipe.calibration = lambda: None
    return pipe._process_page(np.full((200, 400), 245, np.uint8), 0, None)


CUT = [("the sat of gaber-", 390), ("lunzie", 90)]


def test_the_page_keeps_the_printed_lines_and_the_text_has_the_whole_word(artifacts):
    page, plain = _read(artifacts, CUT), _read(artifacts, CUT, join_line_ends=None)
    assert plain.text == "the sat of gaber-\nlunzie" and page.text == "the sat of gaberlunzie"
    first, second = page.blocks[0].lines
    assert (first.whole_word, second.whole_word) == ("gaberlunzie", None)
    first.whole_word = None
    assert page.blocks == plain.blocks  # nothing else differs: words, polygons, scores


@pytest.mark.parametrize("options", [
    {"word_counts": ""}, {"region": "table"}, {"region": "heading"}, {"region": "list"},
])
def test_line_ends_stay_without_counts_and_outside_running_text(artifacts, options):
    page = _read(artifacts, CUT, **options)
    assert page.text == "the sat of gaber-\nlunzie"
    assert all(line.whole_word is None for b in page.blocks for line in b.lines)


def test_the_setting_counts_neither_for_a_calibration_nor_while_it_is_off():
    plain, on = PipelineConfig(), PipelineConfig(join_line_ends=GAIN)
    assert plain.join_line_ends is None and "join_line_ends" not in settings_in_use(asdict(plain))
    without = {k: v for k, v in asdict(plain).items() if k != "join_line_ends"}
    before = make_dataclass("Before", list(without))(**without)  # the settings a stored calibration was fitted with
    assert config_fingerprint(before) == config_fingerprint(plain) == config_fingerprint(on)


def test_an_evaluation_scores_the_running_text(artifacts):
    page = _read(artifacts, [("the sat of gaber-", 390), ("lunzie sat", 160), ("of", 40)])
    first, second, _ = page.blocks[0].lines
    x, y = map(int, np.mean(second.words[1].polygon, axis=0))  # the transcriber left out "sat" in the second line
    record = PageTextRecord(id="p", image="p.png", sha256="0" * 64, width=400, height=200, language="en",
                            lines=["the sat of gaberlunzie of"], meta={"cluster": "c"},
                            ignore=[{"box": [x - 5, y - 5, x + 5, y + 5], "kind": "text", "reason": "left out"}])
    reading = _reading(record, page)
    assert "\n".join(line["text"] for line in reading["lines"]) == page.text == "the sat of gaberlunzie\nsat\nof"
    whole = reading["lines"][0]["words"][-1]
    assert whole["text"] == "gaberlunzie" and whole["polygon"] == first.words[-1].polygon
    assert _outside_regions(record, reading, None) == (["the sat of gaberlunzie", "", "of"], 1)
    page.blocks[0].lines[0].whole_word = None
    assert [line["words"][0]["text"] for line in _reading(record, page)["lines"]] == ["the", "lunzie", "of"]


def test_text_exports_have_the_whole_word_and_the_others_what_is_printed(artifacts):
    page = _read(artifacts, [("the sat of gaber-", 390), ("lunzie sat", 160)])
    result = OCRResult(request_id="r", created_at=datetime(2026, 12, 27, tzinfo=UTC), source={}, models={},
                       preprocessing_version="t", pages=[page], warnings=[], timings_ms={})
    result = OCRResult.model_validate_json(result.model_dump_json())  # as the server stores it
    out = {fmt: export_result(result, fmt)[0].decode() for fmt in ("txt", "md", "html", "csv", "alto", "hocr")}
    assert out["txt"] == "the sat of gaberlunzie\nsat\n"
    assert "the sat of gaberlunzie\nsat\n" in out["md"]
    assert ">the sat of gaberlunzie<br>sat</p>" in out["html"]
    for fmt in ("csv", "alto", "hocr"):
        assert "gaber-" in out[fmt] and "gaberlunzie" not in out[fmt]
