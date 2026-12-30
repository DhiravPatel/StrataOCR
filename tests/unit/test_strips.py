"""Strips of neighbouring words, read as one image and cut back into words (ADR-0051)."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, make_dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from strataocr.core.errors import Cancelled
from strataocr.pipeline.calibration import config_fingerprint, settings_in_use
from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig, _check_config, pipeline_config_with
from strataocr.pipeline.profiles import BEFORE_RC12, profile_config
from strataocr.pipeline.strips import NO_SPACE, Strip, _cuts, crop_strip, plan_strips, word_rows
from strataocr.recognition.inference import Recognizer, SecondLook
from strataocr.recognition.language_model import WordLanguageModel
from strataocr.recognition.model import TIME_STRIDE
from strataocr.recognition.tokenizer import load_tokenizer

ROOT = Path(__file__).resolve().parents[2]
TOK = load_tokenizer(ROOT / "configs/recognition/vocab-v1.json")
LM = WordLanguageModel(0.5)
BLANK, SPACE = TOK.blank_index, TOK.tokens.index(" ")
WIDEST = 1024 / 48
DIGITS = "0123456789"
GAP_SHADE = 230  # of a gap the model below reads as a space


def shade(digit: str) -> int:
    return 10 + 20 * DIGITS.index(digit)


class _Columns:
    """Says about every time step what its four columns show at half height: a digit for each shade, a space for
    ``GAP_SHADE``, and nothing when they are not all of one shade or of any other. ``calls``: the shape of every
    batch."""

    def __init__(self, sure: float = 0.99):
        self.cfg, self.sure, self.calls = SimpleNamespace(input_height=48), sure, []
        self.said = {shade(d): TOK.tokens.index(d) for d in DIGITS} | {GAP_SHADE: SPACE}
        self.on_call = lambda: None

    def eval(self):
        return self

    def __call__(self, pixels, widths):
        self.calls.append(tuple(pixels.shape))
        self.on_call()
        seen = (pixels[:, 0, 24] * 255).unfold(1, TIME_STRIDE, TIME_STRIDE).transpose(0, 1)  # (time, image, columns)
        out = torch.full((*seen.shape[:2], len(TOK.tokens)), 1e-6)
        out[..., BLANK] = 1 - self.sure
        for t, row in enumerate(seen.tolist()):
            for b, columns in enumerate(row):
                k = min(self.said, key=lambda s: abs(s - columns[0]))
                out[t, b, self.said[k] if all(abs(k - c) <= 2 for c in columns) else BLANK] = self.sure
        return out.log()


def reader(sure: float = 0.99, sha: str = "s") -> Recognizer:
    prov = SimpleNamespace(model_family="f", model_version="v", checkpoint_sha256=sha, smoke_test=False, track="t")
    return Recognizer(_Columns(sure), TOK, prov, "cpu", 1024)  # type: ignore[arg-type]


def box(x0: float, x1: float, y0: float = 20, y1: float = 50) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def row_of_words(count: int, width: float = 60, gap: float = 12) -> list[np.ndarray]:
    return [box(10 + i * (width + gap), 10 + i * (width + gap) + width) for i in range(count)]


def page_with(polygons: list[np.ndarray], ground: int = 255) -> np.ndarray:
    """A page with word i drawn as a block in the shade of digit i % 10."""
    size = np.concatenate(polygons).max(axis=0).astype(int) + 40
    page = np.full((size[1], size[0]), ground, np.uint8)
    for i, p in enumerate(polygons):
        cv2.fillConvexPoly(page, p.round().astype(np.int32), shade(DIGITS[i % 10]))
    return page


def digits_in(piece: torch.Tensor | None) -> str:
    return "" if piece is None else "".join(sorted({TOK.tokens[k] for k in piece.argmax(1).tolist()} & set(DIGITS)))


def strip_rows(rec: Recognizer, page: np.ndarray, polygons: list[np.ndarray], most: int = 6) -> list:
    strips = plan_strips(polygons, most, WIDEST)
    return word_rows(strips, rec.rows([crop_strip(page, s) for s in strips], 8), len(polygons), BLANK, SPACE)


# ---------------------------------------------------------------------------------------------- planning
def words_of(polygons, most: int = 6, widest: float = WIDEST, skip=()) -> list[tuple[int, ...]]:
    return [s.words for s in plan_strips(polygons, most, widest, skip)]


def test_strips_overlap_by_two_words_and_every_word_gets_its_neighbours():
    strips = plan_strips(row_of_words(11), 6, WIDEST)
    assert [s.words for s in strips] == [(0, 1, 2, 3, 4, 5), (4, 5, 6, 7, 8, 9), (8, 9, 10)]
    assert [s.sides for s in strips] == [(2, 2, 2, 2, 2, 1), (1, 2, 2, 2, 2, 1), (1, 2, 2)]
    assert words_of(row_of_words(6)) == [(0, 1, 2, 3, 4, 5)] and words_of(row_of_words(2)) == [(0, 1)]
    assert words_of(row_of_words(4), most=2) == [(0, 1), (1, 2), (2, 3)]
    for most in range(2, 13):
        for count in range(2, 30):
            strips = plan_strips(row_of_words(count), most, 1e9)
            assert max(len(s.words) for s in strips) == min(most, count)
            best = {i: max(s.sides[s.words.index(i)] for s in strips if i in s.words) for i in range(count)}
            assert best == dict.fromkeys(range(count), 2 if most > 2 or count == 2 else 1) | (
                {0: 2, count - 1: 2} if most == 2 else {})


def test_words_that_stand_alone_are_in_no_strip():
    assert words_of([]) == words_of([box(10, 70)]) == []
    assert words_of([box(10, 70), box(10, 70, 80, 110)]) == []  # one word on each of two lines
    # words 30 high: a strip ends before a gap wider than 60, which a line can still have
    assert words_of([box(0, 40), box(50, 90), box(151, 190), box(200, 240)]) == [(0, 1), (2, 3)]
    assert words_of([box(0, 40), box(50, 90), box(150, 190)]) == [(0, 1, 2)]
    dot = np.full((4, 2), 80.0)  # a box without a size
    assert words_of([dot, dot]) == [] and words_of([box(10, 70, 60, 90), dot, box(82, 120, 60, 90)]) == [(0, 2)]


def test_columns_and_table_cells_are_not_read_together():
    left = [box(x, x + 50, y, y + 30) for y in (20, 70, 120) for x in (10, 70)]
    right = [p + [250, 0] for p in left]
    found = words_of([*left, *right])
    assert sorted(found) == [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]
    cells = [box(x, x + 50, y, y + 30) for y in (20, 70) for x in (10, 140, 270)]  # one word in each
    assert words_of(cells) == []


def test_a_strip_that_would_be_too_wide_is_shorter_and_a_pair_that_is_too_wide_is_left_out():
    polygons = row_of_words(5, width=200)  # with its margins a strip of n words is (212 n - 3) x 39
    assert words_of(polygons, widest=(212 * 3 - 3) / 39) == [(0, 1, 2), (1, 2, 3), (2, 3, 4)]
    assert words_of(polygons, widest=(212 * 3 - 3) / 39 - 0.01) == [(0, 1), (1, 2), (2, 3), (3, 4)]
    assert words_of(polygons, widest=10) == []
    assert words_of([box(10, 800), box(810, 1500), box(1510, 1550), box(1560, 1600)]) == [(1, 2, 3)]


def test_a_word_left_out_ends_the_strip():
    assert words_of(row_of_words(6), skip=[3]) == [(0, 1, 2), (4, 5)]
    strips = plan_strips(row_of_words(6), 6, WIDEST, skip=[0, 3])
    assert [(s.words, s.sides) for s in strips] == [((1, 2), (2, 2)), ((4, 5), (2, 2))]


# ---------------------------------------------------------------------------------------------- geometry and cutting
@pytest.mark.parametrize("slope", [0.0, 3.0, -4.0])
@pytest.mark.parametrize("gap", [2, 12])
def test_every_word_gets_the_columns_it_stands_on(slope, gap):
    a = np.radians(slope)
    turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])  # rows are points; y points down
    widths = [90, 40, 25, 130, 60, 75, 30, 110, 55, 80]
    at, polygons = 10.0, []
    for w in widths:
        polygons.append(box(at, at + w, 100, 130) @ turn + [0, 60])
        at += w + gap
    page = page_with(polygons)
    pieces = strip_rows(reader(), page, polygons)
    assert [digits_in(p) for p in pieces] == list(DIGITS)
    for p, w in zip(pieces, widths, strict=True):  # and all of them, but for the steps on its two edges
        steps = int((p.argmax(1) != BLANK).sum())
        assert 0 <= w * 48 / (1.3 * 30) / TIME_STRIDE - steps <= 2.1  # the strip is 1.3 x 30 high and read 48 high


def test_words_given_in_any_order_get_their_own_pieces():
    """The detector does not give its boxes line by line."""
    rng = np.random.default_rng(4)
    for most in (2, 3, 6, 12):
        polygons, said, at = [], [], 0.0
        for line, k in ((line, k) for line in range(4) for k in range(9)):
            width = float(rng.uniform(30, 120))
            at = 20.0 if k == 0 else at + float(rng.uniform(5, 30))
            polygons.append(box(at, at + width, 20 + 70 * line, 50 + 70 * line))
            said.append((k + line) % 10)
            at += width
        order = rng.permutation(len(polygons)).tolist()
        page = page_with(polygons)
        for p, n in zip(polygons, said, strict=True):
            cv2.fillConvexPoly(page, p.round().astype(np.int32), shade(DIGITS[n]))
        pieces = strip_rows(reader(), page, [polygons[i] for i in order], most)
        assert [digits_in(p) for p in pieces] == [DIGITS[said[i]] for i in order]


def test_no_boxes_break_a_strip():
    """Marks without a size, tall and very wide boxes, boxes over each other and outside the page."""
    rng = np.random.default_rng(5)
    page = rng.integers(0, 255, (640, 960), np.uint8)
    for _ in range(30):
        polygons = [cv2.boxPoints(((float(rng.uniform(-30, 990)), float(rng.uniform(-30, 670))),
                                   (float(rng.choice([0, 3, 40, 150, 2500])), float(rng.choice([0, 5, 30, 300]))),
                                   float(rng.uniform(-90, 90)))) for _ in range(int(rng.integers(1, 60)))]
        skip = {0, len(polygons) // 2}
        strips = plan_strips(polygons, 6, WIDEST, skip)
        assert all(2 <= len(set(s.words)) == len(s.words) <= 6 and not skip & set(s.words) for s in strips)
        assert all(min(crop_strip(page, s).shape) >= 4 for s in strips)
        rows = [(n, flat([0.1] * int(rng.integers(1, 256)))) for n in range(len(strips))]
        pieces = word_rows(strips, rows, len(polygons), BLANK, SPACE)
        assert len(pieces) == len(polygons) and {i for i, p in enumerate(pieces) if p is not None} <= {
            w for s in strips for w in s.words}
        # each piece owns its memory: a view would keep the whole batch of strips until the page is done
        assert all(p.untyped_storage().nbytes() == 4 * p.numel() and len(p) >= 2 for p in pieces if p is not None)


def test_words_wider_apart_in_height_and_overlapping_boxes():
    polygons = [box(10, 70), box(66, 120, 25, 60), box(130, 160, 10, 45)]  # the first two overlap by 4 pixels
    pieces = strip_rows(reader(), page_with(polygons), polygons)
    assert [digits_in(p) for p in pieces] == ["0", "1", "2"]


def test_a_box_over_two_words_keeps_the_space_between_them():
    polygons = [box(10, 70), box(82, 202), box(214, 274)]
    page = page_with(polygons)
    page[20:51, 82:138], page[20:51, 138:158] = shade("7"), GAP_SHADE  # the second box holds "7", a space and "1"
    page[20:51, 70:82] = GAP_SHADE
    piece = strip_rows(reader(), page, polygons)[1]
    assert "".join(TOK.tokens[k] for k in dict.fromkeys(piece.argmax(1).tolist()) if k != BLANK) == "7 1"
    letters = [t for t, k in enumerate(piece.argmax(1).tolist()) if TOK.tokens[k] in "71"]
    assert (piece[: letters[0], SPACE] == NO_SPACE).all() and letters[0] > 0  # but not the one before it


def flat(chances: list[float]) -> torch.Tensor:
    """Log-probabilities whose space has these chances over time; the rest is the blank's."""
    out = torch.full((len(chances), len(TOK.tokens)), 1e-9)
    out[:, SPACE] = torch.tensor(chances)
    out[:, BLANK] = 1 - out[:, SPACE]
    return out.log()


def test_the_cut_goes_to_the_space_near_the_gap_and_else_into_its_middle():
    strip = Strip((0, 1), (2, 2), ((0, 40), (60, 100)), (1.0, 0.0), 0, 100, 0, 30)  # one step for 10 pixels
    chances = [0.0] * 10
    assert _cuts(strip, flat(chances)[:, SPACE]) == [0, 5, 10]
    for place, cut in ((2, 2), (6, 6), (8, 8), (1, 5), (9, 5)):  # two steps around the gap from 4 to 6 count
        assert _cuts(strip, flat([0.51 if t == place else 0.0 for t in range(10)])[:, SPACE]) == [0, cut, 10]
    assert _cuts(strip, flat([0.49 if t == 3 else 0.0 for t in range(10)])[:, SPACE]) == [0, 5, 10]


def test_a_strip_with_hardly_any_steps_still_gives_no_wrong_piece():
    strip = Strip((3, 1, 2), (2, 2, 2), ((0, 30), (35, 60), (65, 100)), (1.0, 0.0), 0, 100, 0, 30)
    assert [None if p is None else len(p) for p in word_rows([strip], [(0, flat([0.0] * 3))], 4, BLANK, SPACE)] == [
        None] * 4
    assert [None if p is None else len(p) for p in word_rows([strip], [(0, flat([0.0] * 6))], 4, BLANK, SPACE)] == [
        None, 2, 2, 2]


def spoken(text: str) -> torch.Tensor:
    """Log-probabilities of one step for each sign of ``text``, "-" for the blank."""
    out = torch.full((len(text), len(TOK.tokens)), 1e-4)
    for t, c in enumerate(text):
        out[t, BLANK if c == "-" else TOK.tokens.index(c)] = 0.9
    return out.log()


def one_word(row: torch.Tensor) -> torch.Tensor:
    strip = Strip((0,), (2,), ((0.0, 10.0),), (1.0, 0.0), 0.0, 10.0, 0.0, 3.0)
    piece = word_rows([strip], [(0, row)], 1, BLANK, SPACE)[0]
    assert piece is not None
    return piece


def test_the_space_beside_a_word_is_a_blank_and_the_one_inside_stays():
    row = spoken(" 1-2 34  ")
    before = row.clone()
    piece = one_word(row)
    assert torch.equal(row, before)  # the strip's own row is left alone: two strips may share a batch
    assert torch.equal(piece[1:7], row[1:7])  # from the first to the last letter, with the space between 2 and 3
    for t in (0, 7, 8):
        assert piece[t, SPACE] == NO_SPACE and piece[t].argmax() == BLANK
        assert piece[t, BLANK].exp() == pytest.approx(0.9 + 1e-4)
    rest = [k for k in range(len(TOK.tokens)) if k not in (BLANK, SPACE)]
    assert torch.equal(piece[:, rest], row[:, rest])
    nothing = one_word(spoken(" - "))
    assert set(nothing.argmax(1).tolist()) == {BLANK} and (nothing[:, SPACE] == NO_SPACE).all()


def test_a_word_takes_the_piece_with_a_neighbour_on_both_sides():
    strips = plan_strips(row_of_words(8), 6, WIDEST)
    assert [s.words for s in strips] == [(0, 1, 2, 3, 4, 5), (4, 5, 6, 7)]
    rows = [(n, spoken(str(n) * 60)) for n in range(2)]
    pieces = word_rows(strips, rows, 8, BLANK, SPACE)
    assert [digits_in(p) for p in pieces] == ["0"] * 5 + ["1"] * 3
    pairs = plan_strips(row_of_words(3), 2, WIDEST)  # the middle word has one neighbour in each: the first strip counts
    for order in (rows, rows[::-1]):
        assert [digits_in(p) for p in word_rows(pairs, order, 3, BLANK, SPACE)] == ["0", "0", "1"]


# ---------------------------------------------------------------------------------------------- the recognizer
def image(digit: str, width: int = 32) -> np.ndarray:
    return np.full((48, width), shade(digit), np.uint8)


def heard(says: dict[str, float]) -> torch.Tensor:
    """Log-probabilities of a one-letter word: each letter with its chance."""
    out = torch.full((8, len(TOK.tokens)), 1e-6)
    out[1:, BLANK] = 1.0
    for letter, p in says.items():
        out[0, TOK.tokens.index(letter)] = p
    return out.log()


def test_rows_are_the_readings_in_the_right_place():
    rec = reader()
    images = [image(d, w) for d, w in zip("4729", (200, 32, 90, 500), strict=True)]
    rows = {i: row.clone() for i, row in rec.rows(images, 8)}
    assert sorted(rows) == [0, 1, 2, 3] and [len(rows[i]) for i in range(4)] == [50, 8, 22, 125]
    assert [digits_in(rows[i]) for i in range(4)] == list("4729") and not any(r.requires_grad for r in rows.values())
    assert rec.model.calls == [(4, 1, 48, 512)]


def test_an_extra_reading_has_a_say_like_one_more_recognizer():
    rec, images = reader(), [image("4"), image("7"), image("2")]
    asked = []
    spy = SimpleNamespace(choose=lambda text, rows, *_: asked.append((text, len(rows))) or text)
    plain = rec.recognize(images)
    assert rec.recognize(images, language_model=spy, extra_rows=[None] * 3) == plain and asked == []
    agrees, other = heard({"4": 1.0}), heard({"9": 0.9, "7": 0.1})
    rec.recognize(images, language_model=spy, partner=rec, extra_rows=[agrees, other, None])
    assert asked == [("7", 3)]  # a sure word is only opened again when the extra reading differs
    rec = reader(0.6)
    before = rec.recognize(images)
    for row, text in ((heard({"7": 0.4, "9": 0.6}), "7"), (heard({"9": 1.0, "7": 1e-30}), "9")):
        out = rec.recognize(images, language_model=LM, extra_rows=[None, row, None])
        assert [r.text for r in out] == ["4", text, "2"]
        assert [(r.score, r.min_char_score, r.seen) for r in out] == [
            (r.score, r.min_char_score, r.seen) for r in before]  # scores stay the recognizer's own


def test_an_extra_reading_too_short_for_the_word_has_no_say():
    """Its chance of the word is zero, and no other recognizer could make up for that."""
    word = np.concatenate([image(d, 32) for d in "4477"], axis=1)
    word[:, 28:32] = 255  # between the first two digits
    rec = reader(0.9)
    assert [r.text for r in rec.recognize([word])] == ["447"]
    asked = []
    spy = SimpleNamespace(choose=lambda text, rows, *_: asked.append(len(rows)) or text)
    for steps, readings in ((3, 1), (4, 2)):  # "447" needs a blank between its first two letters
        rec.recognize([word], language_model=spy, extra_rows=[spoken("9---")[:steps]])
        assert asked.pop() == readings
    assert rec.recognize([word], language_model=LM, extra_rows=[spoken("9--")])[0].text == "447"


def test_an_extra_reading_counts_beside_partners_and_the_second_look():
    asked = []
    spy = SimpleNamespace(choose=lambda text, rows, *_: asked.append([digits_in(r) for r in rows]) or text)
    rec, second, third = reader(0.9), reader(0.9), reader(0.9)
    look = SecondLook(lambda i: image("8", 40))
    rec.recognize([image("4"), image("7")], language_model=spy, partner=[second, third], second_look=look,
                  extra_rows=[heard({"9": 1.0}), None])
    assert sorted(asked) == [["4", "4", "4", "9", "8", "8", "8"], ["7", "7", "7", "8", "8", "8"]]


def test_the_extra_reading_keeps_to_the_page_script_as_well():
    asked = []
    spy = SimpleNamespace(choose=lambda text, rows, *_: asked.append(text) or text)
    row = heard({"क": 0.9, "4": 0.1})
    for scripts, opened in ((None, ["4"]), (frozenset({"Latin"}), [])):
        reader().recognize([image("4")], language_model=spy, allowed_scripts=scripts, extra_rows=[row])
        assert asked == opened
        asked.clear()


def test_extra_readings_are_refused_when_they_cannot_be_used():
    for k in ({"extra_rows": [None]}, {"extra_rows": [None] * 2, "language_model": LM}, {"extra_rows": [],
                                                                                         "language_model": LM}):
        with pytest.raises(ValueError, match="extra_rows needs"):
            reader().recognize([image("4")], **k)


# ---------------------------------------------------------------------------------------------- the pipeline
def pipeline(polygons, rec: Recognizer | None = None, partners=(), **settings) -> OCRPipeline:
    cfg = {"word_counts": "", "detect_orientation": False, "strip_words": 6, **settings}
    rec = rec or reader()
    pipe = OCRPipeline(SimpleNamespace(provenance=rec.provenance), rec, partners=partners,  # type: ignore[arg-type]
                       config=PipelineConfig(**cfg))
    pipe._detect = lambda img: [SimpleNamespace(polygon=p, score=1.0) for p in polygons]  # type: ignore[method-assign]
    return pipe


def spied(pipe: OCRPipeline) -> tuple[list, list]:
    """(shapes of the strips read, extra readings of every recognize call) while the pipeline works."""
    rec, strips, extras = pipe.recognizer, [], []
    rows, recognize = rec.rows, rec.recognize

    def read_rows(images, batch_size, cancel):
        assert pipe._lock.locked()  # models are not re-entrant
        strips.append((batch_size, [im.shape for im in images]))
        return rows(images, batch_size, cancel)

    def read_words(images, **k):
        extras.append(k.get("extra_rows"))
        return recognize(images, **k)

    rec.rows, rec.recognize = read_rows, read_words  # type: ignore[method-assign]
    return strips, extras


def test_off_reads_no_strip_and_changes_nothing():
    assert PipelineConfig().strip_words is None
    assert all("strip_words" not in p.options for p in BEFORE_RC12.values())
    polygons = row_of_words(7)
    page = page_with(polygons)
    for settings in ({"strip_words": None}, {"strip_words": 6, "lm_weight": None}):
        pipe = pipeline(polygons, reader(0.9), **settings)
        strips, extras = spied(pipe)
        assert pipe._process_page(page, 0, None).text.split() == list("0123456") and strips == [] and extras == [None]


def test_a_page_is_read_with_strips():
    polygons = [*row_of_words(8), box(10, 70, 100, 130)]  # the last word stands alone
    page = page_with(polygons)
    pipe = pipeline(polygons)
    strips, extras = spied(pipe)
    assert pipe._process_page(page, 0, None).text.split() == list("012345678")
    (batch, shapes), = strips
    assert batch == 8 and shapes == [(39, 429), (39, 285)]  # one reading of 6 and 4 words
    (pieces,) = extras
    assert [digits_in(p) for p in pieces] == [*"01234567", ""] and pieces[8] is None
    assert pipe.recognizer.model.calls[0] == (2, 1, 48, 768)  # a width from ADR-0046
    small = pipeline(polygons, rec_batch_size=4)
    strips, _ = spied(small)
    small._process_page(page, 0, None)
    assert strips[0][0] == 4
    alone = pipeline(polygons[-1:])
    strips, extras = spied(alone)
    assert alone._process_page(page, 0, None).text == "8" and strips == [] and extras == [None]


def test_a_letter_lost_in_the_word_crop_comes_back_through_the_strip():
    """What strips are for: the box cuts the word, the strip shows all of it."""
    polygons = [box(10, 70), box(100, 130), box(150, 210)]
    page = page_with(polygons)
    page[20:51, 82:98] = shade("9")  # the second word begins well before its box
    assert pipeline(polygons, reader(0.9), strip_words=None)._process_page(page, 0, None).text == "0 1 2"
    pipe = pipeline(polygons, reader(0.9))
    _, extras = spied(pipe)
    pipe._process_page(page, 0, None)
    assert [digits_in(p) for p in extras[0]] == ["0", "19", "2"]


def test_later_readings_use_the_same_strips():
    """The other margins and the reading in the page's script: the strips are read once."""
    polygons = row_of_words(5)
    pipe = pipeline(polygons, reader(0.9), partners=[reader(0.9)], rec_tta_pads=(0.1, 0.2), second_look_pad=0.3)
    pipe.page_script = lambda texts: "Devanagari"  # type: ignore[method-assign]
    strips, extras = spied(pipe)
    pipe._process_page(page_with(polygons), 0, None)
    assert len(strips) == 1 and len(extras) == 3 and all(e is extras[0] for e in extras)
    recs = [SimpleNamespace(text=t) for t in ("क", "ক", "ख", "4", "খ")]
    crops = [image("4")] * 5
    pipe._page_script_prior(crops, recs, strips=extras[0])
    assert len(extras[3]) == 2 and extras[3][0] is extras[0][1] and extras[3][1] is extras[0][4]
    pipe._page_script_prior(crops, recs)
    assert extras[4] is None and len(strips) == 1


def test_the_page_direction_does_not_depend_on_strips():
    """Not even when a strip changes a word: scores stay those of the word crops."""
    polygons = row_of_words(6)
    page, got = page_with(polygons), []
    for most in (None, 6):
        pipe = pipeline(polygons, reader(0.7), detect_orientation=True, strip_words=most)
        boxes = pipe._detect(page)
        assert pipe._likely_upright(boxes)
        pipe._lm = lambda: SimpleNamespace(choose=lambda text, rows, *_: text if len(rows) == 1 else "9")  # type: ignore
        _, recs, _ = pipe._read(page, boxes)
        got.append(([r.text for r in recs], pipe._score_from(boxes, recs), [(r.score, r.seen) for r in recs]))
    assert got[0][0] == list("012345") and got[1][0] == ["9"] * 6 and got[0][1:] == got[1][1:]


def test_a_turned_page_reads_its_strips_from_the_turned_image():
    polygons = row_of_words(4)
    upright = page_with(polygons)
    lying = cv2.rotate(upright, cv2.ROTATE_90_COUNTERCLOCKWISE)
    pipe = pipeline(polygons, detect_orientation=True, skip_outside_page=False)
    standing = [box(0, 30, 10 + 72 * i, 70 + 72 * i) for i in range(4)]
    pipe._detect = lambda img: [  # type: ignore[method-assign]
        SimpleNamespace(polygon=p, score=1.0) for p in (polygons if img.shape == upright.shape else standing)]
    pipe._sample_score = lambda img, _: (0.9 if np.array_equal(img, upright) else 0.1, 0, 0.0)  # type: ignore
    strips, extras = spied(pipe)
    done = pipe._process_page(lying, 0, None)
    assert done.rotation_applied == 90 and done.text.split() == list("0123")
    assert len(strips) == 1 and [digits_in(p) for p in extras[0]] == list("0123")


def test_words_printed_sideways_are_in_no_strip():
    polygons = [box(10, 70), box(82, 100, 10, 60), box(112, 170), box(182, 240)]
    page = page_with(polygons)
    pipe = pipeline(polygons, vertical_min_aspect=2.0)
    strips, extras = spied(pipe)
    pipe._process_page(page, 0, None)
    assert [p is None for p in extras[0]] == [True, True, False, False] and len(strips[0][1]) == 1
    # a word that is only found to be sideways later loses its piece before it is read again
    given = []
    pipe._vertical = lambda img, boxes, crops, recs: (crops, recs, [SimpleNamespace(indices=[2], turn=90)])  # type: ignore
    pipe._page_script_prior = lambda *a: given.append(a[4]) or a[1]  # type: ignore[method-assign]
    pipe._process_page(page, 0, None)
    assert [p is None for p in given[0]] == [True, True, True, False]


def test_boxes_joined_before_reading_are_planned_as_one_word():
    polygons = [box(10, 40), box(42, 70), box(90, 150), box(170, 230)]
    pipe = pipeline(polygons, word_merge_gap=0.1)
    _, extras = spied(pipe)
    pipe._process_page(page_with(polygons), 0, None)
    assert [digits_in(p) for p in extras[0]] == ["01", "2", "3"]


def test_words_joined_after_reading():
    """A word cut in two by the detector and a danda with a box of its own: each box has its own piece of the strip, and
    the later rules put them together as ever."""
    letters = {"0": "మ", "1": "ర", "2": "య"}, {"0": "क", "1": "ख", "2": "।"}
    for said, boxes, text in ((letters[0], [box(10, 70), box(72, 130), box(142, 200)], "మర య"),
                              (letters[1], [box(10, 70), box(82, 140), box(150, 158)], "क ख।")):
        rec = reader(0.9)
        rec.model.said = {shade(d): TOK.tokens.index(c) for d, c in said.items()}
        pipe = pipeline(boxes, rec)
        lm = SimpleNamespace(choose=lambda text, rows, *_: text, counts=None,
                             join_gain=lambda a, b: 9.0 if a + b == "మర" else 0.0)
        pipe._lm = lambda lm=lm: lm  # type: ignore[method-assign]
        _, extras = spied(pipe)
        assert pipe._process_page(page_with(boxes), 0, None).text == text
        assert [{TOK.tokens[k] for k in p.argmax(1).tolist() if k != BLANK} for p in extras[0]] == [
            {c} for c in said.values()]


def test_an_empty_box_stays_empty():
    polygons = row_of_words(3)
    page = page_with(polygons)
    page[:, 80:145] = 255  # nothing is printed in the second box
    pipe = pipeline(polygons)
    _, extras = spied(pipe)
    assert pipe._process_page(page, 0, None).text.split() == ["0", "2"] and digits_in(extras[0][1]) == ""


def test_pages_read_at_the_same_time_keep_their_own_strips():
    """Threads may share a pipeline: its lock guards the models, and the pieces belong to the page."""
    polygons = {n: [p + [0, 60 * line] for line in range(2) for p in row_of_words(n)] for n in (4, 5, 7)}
    pages = {n: page_with(p) for n, p in polygons.items()}
    found = {pages[n].shape: [SimpleNamespace(polygon=p, score=1.0) for p in polygons[n]] for n in pages}
    pipe = pipeline([], reader(0.9), partners=[reader(0.9)], second_look_pad=0.3)
    pipe._detect = lambda img: found[img.shape]  # type: ignore[method-assign]
    alone = {n: pipe._process_page(page, 0, None).text for n, page in pages.items()}
    with ThreadPoolExecutor(3) as pool:
        together = list(pool.map(lambda n: (n, pipe._process_page(pages[n], 0, None).text), [*pages] * 4))
    assert len(set(alone.values())) == 3 and all(text == alone[n] for n, text in together)


def test_cancel_stops_between_two_batches_of_strips():
    polygons = [p + [0, 60 * line] for line in range(5) for p in row_of_words(9)]  # two strips a line
    cancel, rec = threading.Event(), reader()
    pipe = pipeline(polygons, rec)
    rec.model.on_call = cancel.set
    with pytest.raises(Cancelled):
        pipe._process_page(page_with(polygons), 0, cancel)
    assert len(rec.model.calls) == 1 and not pipe._lock.locked()


def test_strip_settings():
    plain = PipelineConfig()
    on = pipeline_config_with({"strip_words": 6})
    assert on.strip_words == 6 and isinstance(pipeline_config_with({"strip_words": 6.0}).strip_words, int)
    assert pipeline_config_with({"strip_words": None}, on).strip_words is None
    assert pipeline_config_with({"strip_words": 4}, on).strip_words == 4
    assert profile_config("accurate", on).strip_words == 6
    for bad in ("6", True, 6.5, float("nan"), float("inf"), [6]):
        with pytest.raises(ValueError, match="strip_words"):
            pipeline_config_with({"strip_words": bad})
    for good in (None, 2, 12):
        _check_config(replace(plain, strip_words=good))
    for bad in (0, 1, 13, -6, 2.5):
        with pytest.raises(ValueError, match="strip_words"):
            _check_config(replace(plain, strip_words=bad))


def test_strips_count_in_the_fingerprint_only_when_they_are_read():
    plain = PipelineConfig()
    prints = [config_fingerprint(replace(plain, strip_words=n)) for n in (None, 4, 6)]
    assert len(set(prints)) == 3 and "strip_words" not in settings_in_use(asdict(plain))
    without = {k: v for k, v in asdict(plain).items() if k != "strip_words"}
    before = make_dataclass("Before", list(without))(**without)  # the settings a stored calibration was fitted with
    assert config_fingerprint(before) == prints[0]
    off = replace(plain, lm_weight=None, word_counts="")
    assert config_fingerprint(replace(off, strip_words=6)) == config_fingerprint(off)
