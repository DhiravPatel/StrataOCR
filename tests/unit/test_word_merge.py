import numpy as np
import pytest

from strataocr.detection.postprocess import DetectedBox
from strataocr.pipeline.ocr import PipelineConfig, pipeline_config_with
from strataocr.pipeline.word_merge import merge_word_fragments


def box(x0, y0, x1, y1, score=0.9):
    return DetectedBox(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32), score)


def spans(boxes):
    return sorted((round(float(b.polygon[:, 0].min())), round(float(b.polygon[:, 0].max())),
                   round(float(b.polygon[:, 1].min()))) for b in boxes)


def test_fragments_of_one_word_are_joined_but_real_spaces_are_kept():
    # line 1: a word split in two (gap 2 px at height 40 = 0.05h), then a real word space (16 px = 0.4h)
    # line 2: two overlapping fragments
    boxes = [box(0, 0, 50, 40, 0.8), box(52, 2, 90, 40, 0.6), box(106, 0, 160, 40),
             box(0, 100, 60, 140), box(55, 100, 120, 140)]
    out = merge_word_fragments(boxes, max_gap=0.15)
    assert spans(out) == [(0, 90, 0), (0, 120, 100), (106, 160, 0)]
    joined = next(b for b in out if float(b.polygon[:, 0].max()) == 90)
    assert joined.score == pytest.approx((0.8 * 50 + 0.6 * 38) / 88)
    # gap 0 joins only overlapping boxes
    assert spans(merge_word_fragments(boxes, max_gap=0.0)) == [(0, 50, 0), (0, 120, 100), (52, 90, 2), (106, 160, 0)]


def test_detached_marks_above_and_the_next_line_are_never_joined():
    boxes = [box(0, 0, 50, 40), box(10, -20, 30, -2), box(0, 44, 50, 84)]  # vowel sign above, next line below
    assert spans(merge_word_fragments(boxes, max_gap=0.5)) == spans(boxes)
    assert merge_word_fragments([], 0.2) == [] and len(merge_word_fragments(boxes[:1], 0.2)) == 1
    with pytest.raises(ValueError):
        merge_word_fragments(boxes, max_gap=-0.1)


def test_unmerged_boxes_are_returned_unchanged_and_order_is_irrelevant():
    boxes = [box(200, 0, 260, 40), box(0, 0, 50, 40), box(52, 0, 90, 40)]
    out = merge_word_fragments(boxes, max_gap=0.15)
    assert any(b is boxes[0] for b in out) and len(out) == 2  # same object, untouched


def test_pipeline_options_are_validated():
    assert pipeline_config_with(None) == PipelineConfig()
    c = pipeline_config_with({"word_merge_gap": 0.15, "det_threshold": 0.2, "page_script_prior": False,
                              "rec_batch_size": 32})
    assert (c.word_merge_gap, c.det_threshold, c.page_script_prior, c.rec_batch_size) == (0.15, 0.2, False, 32)
    assert pipeline_config_with({"word_merge_gap": 0}).word_merge_gap == 0.0  # int accepted for a float field
    assert pipeline_config_with({"word_merge_gap": None}).word_merge_gap is None
    for bad in ({"nope": 1}, {"limits": None}, {"det_threshold": None}, {"det_threshold": "0.2"},
                {"page_script_prior": 1}, {"rec_batch_size": True}, {"rec_batch_size": 1.5},
                {"word_merge_gap": True}):
        with pytest.raises(ValueError):
            pipeline_config_with(bad)
