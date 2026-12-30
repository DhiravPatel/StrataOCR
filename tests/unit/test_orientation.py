"""Page direction: a turn must beat the upright reading by ``orientation_margin`` (ADR-0043) and rest on enough
confidently read letters (ADR-0045)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig, _check_config
from strataocr.recognition.inference import RecognitionOutput

LETTERS = 80  # a sample of ordinary words


def _pick(scores: dict[int, float], letters: dict[int, int] | None = None, tall: bool = False, **cfg) -> int:
    """Rotation chosen when the sample of each clockwise turn has the mean score ``scores[k]`` and ``letters[k]``
    letters in confidently read words."""
    cfg = {"orientation_min_letters": 20, **cfg}  # off by default (ADR-0045)
    gray = np.zeros((40, 60), np.uint8)
    w, h = (4, 10) if tall else (10, 4)
    box = SimpleNamespace(polygon=np.array([[0, 0], [w, 0], [w, h], [0, h]], float))
    fake = SimpleNamespace(cfg=PipelineConfig(**cfg), _lock=threading.Lock(), _detect=lambda img: [box],
                           _sample_score=None)
    order = iter([90, 270] if tall and cfg.get("orientation_candidates") == "axis" else [0, 90, 180, 270])

    def score(img, bx):
        k = next(order)
        n = LETTERS if letters is None else letters[k]
        return scores[k], n, n * scores[k]

    fake._sample_score = score
    k, _, _ = OCRPipeline._orient(fake, gray, [box] * 3, {})
    return k


def test_a_near_tie_keeps_the_page_upright():
    assert _pick({0: 0.4814, 90: 0.1, 180: 0.4816, 270: 0.1}) == 0


def test_a_clearly_better_turn_is_taken():
    assert _pick({0: 0.40, 90: 0.1, 180: 0.75, 270: 0.1}) == 180
    assert _pick({0: 0.30, 90: 0.70, 180: 0.2, 270: 0.65}) == 90


def test_margin_zero_restores_the_old_rule():
    assert _pick({0: 0.4814, 90: 0.1, 180: 0.4816, 270: 0.1}, orientation_margin=0.0) == 180


# Sample scores of an upright poster (real validation): 13 to 16 marks found each way, read as dashes and dandas.
DRAWING = {0: 0.481, 90: 0.534, 180: 0.456, 270: 0.575}


def test_a_drawing_read_as_marks_is_not_turned():
    few = {0: 2, 90: 1, 180: 2, 270: 2}
    assert _pick(DRAWING, few) == 0
    assert _pick(DRAWING, few, orientation_min_letters=0) == 270  # off: the old rule


def test_a_turn_with_less_confident_text_than_the_upright_reading_is_refused():
    assert _pick({0: 0.50, 90: 0.2, 180: 0.60, 270: 0.2}, {0: 90, 90: 0, 180: 25, 270: 0}) == 0


def test_a_sparse_turned_page_is_corrected():
    """The sparsest real page in the check: 58 letters read confidently the right way, 28 upside down."""
    assert _pick({0: 0.51, 90: 0.45, 180: 0.60, 270: 0.37}, {0: 28, 90: 8, 180: 58, 270: 7}) == 180
    # an upside-down English page keeps almost as many confident letters, at lower scores
    assert _pick({0: 0.79, 90: 0.4, 180: 0.99, 270: 0.4}, {0: 270, 90: 11, 180: 261, 270: 27}) == 180


def test_a_refused_turn_does_not_hide_a_good_one():
    assert _pick({0: 0.30, 90: 0.72, 180: 0.70, 270: 0.2}, {0: 5, 90: 4, 180: 60, 270: 3}) == 180


def test_axis_candidates_need_the_letters_too():
    scores = {90: 0.5, 270: 0.9}
    assert _pick(scores, {90: 10, 270: 60}, tall=True, orientation_candidates="axis") == 270
    assert _pick(scores, {90: 3, 270: 3}, tall=True, orientation_candidates="axis") == 0


def test_sample_score_counts_letters_of_confident_words_only():
    read = [SimpleNamespace(text=t, score=s) for t, s in (("थी", 0.9), ("—", 0.99), ("abc", 0.4), ("", 1.0))]
    fake = SimpleNamespace(cfg=PipelineConfig(), _lock=threading.Lock(),
                           recognizer=SimpleNamespace(recognize=lambda crops, batch_size: read))
    box = SimpleNamespace(polygon=np.array([[0, 0], [10, 0], [10, 4], [0, 4]], float))
    mean, letters, text = OCRPipeline._sample_score(fake, np.zeros((40, 60), np.uint8), [box] * 4)
    assert (letters, round(text, 6)) == (2, 1.8) and abs(mean - (0.9 + 0.99 + 0.4) / 4) < 1e-9
    assert OCRPipeline._sample_score(fake, np.zeros((40, 60), np.uint8), []) == (0.0, 0, 0.0)


def test_negative_letter_count_is_refused():
    with pytest.raises(ValueError):
        _check_config(PipelineConfig(orientation_min_letters=-1))


def _pick_read(read: float, sample: float = 0.0, turned: dict[int, float] | None = None,
               unseen: int = 0, letters: dict[int, int] | None = None, **cfg) -> tuple[int, list, list]:
    """Rotation of a page whose words have all been read already, with the mean score ``read``; its sample read on its
    own scores ``sample``, and that of each turn ``turned[k]``. Only the language model gave ``unseen`` of the 24 words
    a text. Also returns the turns tried and the samples read."""
    tried: list[int] = []
    sampled: list[int] = []
    gray = np.zeros((40, 60), np.uint8)
    gray[0, 0] = 1  # the marked corner tells the turns apart
    corner = {(0, 0): 0, (0, 1): 90, (1, 1): 180, (1, 0): 270}
    boxes = [SimpleNamespace(polygon=np.array([[x, 0], [x + 10, 0], [x + 10, 4], [x, 4]], float)) for x in range(24)]

    def turn(img) -> int:
        y, x = np.argwhere(img)[0]
        return corner[int(y > 0), int(x > 0)]

    def score(img, bx):
        sampled.append(turn(img))
        s = {0: sample, **(turned or {})}[turn(img)]
        n = (letters or {}).get(turn(img), LETTERS)
        return s, n, n * s

    fake = SimpleNamespace(cfg=PipelineConfig(**cfg), _lock=threading.Lock(), _sample_score=score,
                           _detect=lambda img: tried.append(turn(img)) or boxes)
    fake._score_from = lambda b, r: OCRPipeline._score_from(fake, b, r)
    recs = [RecognitionOutput("थी", s, s, [s, s]) for s in [read - 0.001, read + 0.001] * 12]
    recs[:unseen] = [RecognitionOutput("।", 0.95, 0.95, [0.95], seen=False)] * unseen
    return OCRPipeline._orient(fake, gray, boxes, {}, recs=recs)[0], tried, sampled


def test_a_page_already_read_needs_no_sample():
    assert _pick_read(0.995) == (0, [], [])  # no turn could score 0.02 more
    assert _pick_read(0.90, turned={180: 0.5}) == (0, [180], [180])
    assert _pick_read(0.40, turned={90: 0.1, 180: 0.75, 270: 0.1}) == (180, [90, 180, 270], [90, 180, 270])


def test_words_only_the_language_model_read_do_not_count():
    # 20 words of 0.85 and four of 0: 0.71, under orientation_accept; with those four at 0.95 it would be 0.87
    assert _pick_read(0.85, turned={90: 0.9, 180: 0.1, 270: 0.1}, unseen=4) == (90, [90, 180, 270], [90, 180, 270])


def test_close_calls_are_settled_by_the_sample_on_its_own():
    low = {90: 0.1, 180: 0.1, 270: 0.1}
    assert _pick_read(0.795, sample=0.803, turned=low) == (0, [180], [0, 180])  # orientation_accept
    assert _pick_read(0.805, sample=0.797, turned=low) == (0, [90, 180, 270], [0, 90, 180, 270])
    assert _pick_read(0.978, sample=0.985) == (0, [], [0])  # can a turn win at all?
    assert _pick_read(0.985, sample=0.978, turned={180: 0.999}) == (180, [180], [0, 180])
    near = {90: 0.1, 180: 0.525, 270: 0.1}  # orientation_margin
    assert _pick_read(0.50, sample=0.499, turned=near) == (180, [90, 180, 270], [90, 180, 0, 270])
    assert _pick_read(0.50, sample=0.509, turned=near) == (0, [90, 180, 270], [90, 180, 0, 270])
    # badly read words move further from batch to batch
    assert _pick_read(0.50, sample=0.47, turned={**near, 180: 0.50}) == (180, [90, 180, 270], [90, 180, 0, 270])


def test_the_confident_text_of_the_upright_sample_is_looked_up_only_when_a_turn_wins():
    near = {90: 0.1, 180: 0.6, 270: 0.1}
    few = {0: 80, 180: 25}  # a sparse title page: marks at its edges read a little better upside down than its text
    assert _pick_read(0.50, sample=0.5, turned=near, letters=few) == (180, [90, 180, 270], [90, 180, 270])
    assert _pick_read(0.50, sample=0.5, turned=near, letters=few, orientation_min_letters=1) == (
        0, [90, 180, 270], [90, 180, 0, 270])
    assert _pick_read(0.50, sample=0.5, turned=near, letters={0: 25, 180: 80}, orientation_min_letters=1)[0] == 180
    assert _pick_read(0.90, turned={180: 0.5}, orientation_min_letters=1) == (0, [180], [180])  # no more work


def test_only_pages_that_look_upright_are_read_before_their_direction_is_known():
    def ahead(sizes: list[tuple[int, int]], **cfg) -> bool:
        boxes = [SimpleNamespace(polygon=np.array([[0, 0], [w, 0], [w, h], [0, h]], float)) for w, h in sizes]
        return OCRPipeline._likely_upright(SimpleNamespace(cfg=PipelineConfig(**cfg)), boxes)

    wide, tall = (30, 10), (6, 10)
    assert ahead([wide] * 4)
    assert not ahead([wide] * 2) and not ahead([wide, tall, tall, tall])
    # the sample reads tall words stretched, the page reads them upright
    assert not ahead([wide, wide, wide, tall]) and ahead([wide, wide, wide, tall], tall_words="rotate")
    assert not ahead([wide] * 4, detect_orientation=False)
    assert not ahead([wide] * 4, orientation_candidates="axis")
    assert ahead([wide] * 4, orientation_min_letters=20)  # the letters are only looked up when a turn wins
    assert not ahead([wide] * 4, orientation_sample=0)
    assert not ahead([wide] * 4, word_merge_gap=0.1)
