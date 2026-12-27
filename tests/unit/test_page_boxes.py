"""Word boxes for detector training from pages with a transcription (data/page_boxes.py)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from strataocr.data.page_boxes import align_groups, word_regions
from strataocr.training.detection import DetModelCfg, make_targets

ROWS = [["the", "quick", "brown", "fox"], ["jumps", "over", "the", "lazy"], ["dogs", "near", "river", "banks"],
        ["while", "seven", "geese", "sleep"]]
REF = [w for row in ROWS for w in row]
SPACE = 14


def _box(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def _page(rows=ROWS):
    """A page of printed words and the box of each: 60 px apart, words 14 px apart."""
    img = np.full((60 * len(rows) + 60, 640), 255, np.uint8)
    lines = []
    for r, row in enumerate(rows):
        x, y, line = 30, 60 * r + 60, []
        for w in row:
            (tw, th), base = cv2.getTextSize(w, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            cv2.putText(img, w, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
            line.append((w, _box(x, y - th - 2, x + tw, y + base)))
            x += tw + SPACE
        lines.append(line)
    return img, lines


def _union(a, b):
    p = np.concatenate([a, b])
    return _box(*p.min(0), *p.max(0))


def _labels(out):
    return {r.text: np.array(r.polygon) for r in out.regions if not r.ignore}


def _ignored(out, x, y):
    return any(cv2.pointPolygonTest(np.array(r.polygon, np.float32), (float(x), float(y)), False) >= 0
               for r in out.regions if r.ignore)


def test_groups_join_pieces_and_find_two_words_in_one():
    assert align_groups(REF, REF) == [(i, i + 1, i, i + 1) for i in range(len(REF))]
    split = [*REF[:2], "bro", "wn", *REF[3:]]
    assert (2, 3, 2, 4) in align_groups(REF, split)
    joined = [*REF[:4], "jumpsover", *REF[6:]]
    assert (4, 6, 4, 5) in align_groups(REF, joined)
    assert align_groups(REF, ["x"] * len(REF)) == [] and align_groups([], ["a"]) == []


def test_a_well_read_page_keeps_the_boxes_and_ignores_nothing():
    img, lines = _page()
    out = word_regions(img, lines, REF, "en")
    assert out.reason is None and out.stats["kept"] == len(REF)
    assert not [r for r in out.regions if r.ignore]
    assert all(r.level == "word" and (r.ignore or r.language == "en") for r in out.regions)


def test_a_word_cut_in_two_gets_one_box():
    img, lines = _page()
    _, p = lines[1][3]
    mid = p[:, 0].mean()
    left, right = p.copy(), p.copy()
    left[1:3, 0], right[[0, 3], 0] = mid - 2, mid + 2
    lines[1][3:] = [("la", left), ("zy", right)]
    out = word_regions(img, lines, REF)
    assert out.stats["joined"] == 1
    np.testing.assert_allclose(_labels(out)["lazy"], p, atol=8)  # fitted to the ink


def test_two_words_in_one_box_are_cut_at_the_white_gap():
    img, lines = _page()
    (_, a), (_, b) = lines[0][1:3]
    lines[0][1:3] = [("quickbrown", _union(a, b))]
    out = word_regions(img, lines, REF)
    assert out.stats["cut"] == 2
    got = _labels(out)
    assert abs(got["quick"][:, 0].max() - a[:, 0].max()) < 5 and abs(got["brown"][:, 0].min() - b[:, 0].min()) < 5


def test_words_without_a_visible_gap_are_ignored_not_guessed():
    img, lines = _page()
    (_, a), (_, b) = lines[0][1:3]
    y = int(a[:, 1].mean())
    cv2.rectangle(img, (int(a[0, 0]), y - 8), (int(b[1, 0]), y + 8), 0, -1)
    lines[0][1:3] = [("quickbrown", _union(a, b))]
    out = word_regions(img, lines, REF)
    assert out.stats["no_gap"] == 2 and "quick" not in _labels(out)
    assert _ignored(out, *a.mean(0)) and _ignored(out, *b.mean(0))


def test_text_the_detector_missed_is_masked_out_of_the_loss():
    img, lines = _page()
    _, missed = lines[2].pop(1)
    out = word_regions(img, lines, REF)
    assert out.reason is None and _ignored(out, *missed.mean(0))
    polys, ign = [np.array(r.polygon) for r in out.regions], [r.ignore for r in out.regions]
    target, mask = make_targets(polys, ign, img.shape, DetModelCfg())
    x, y = (missed.mean(0) / 2).astype(int)
    assert mask[y, x] == 0 and target[y, x] == 0
    for _, p in lines[0]:  # trusted words stay in the loss
        x, y = (p.mean(0) / 2).astype(int)
        assert mask[y, x] == 1 and target[y, x] == 1


def test_a_box_over_two_lines_is_never_a_label():
    img, lines = _page()
    (_, a), (_, b) = lines[0][0], lines[1][0]
    lines[0][0] = ("the", _union(a, b))
    out = word_regions(img, lines, REF)
    assert out.stats["two_lines"] == 1
    assert all(np.ptp(np.array(r.polygon)[:, 1]) < 60 for r in out.regions if not r.ignore)
    assert "jumps" in _labels(out)  # the word it covers has its own box


@pytest.mark.parametrize("texts", [("er", "lazy"), ("lazy", ",")])
def test_neighbouring_pieces_and_marks_are_not_joined_to_a_word(texts):
    """The tail of a word broken at the line end, or a mark that print sets apart."""
    img, lines = _page()
    _, p = lines[1][3]
    mid = p[:, 0].mean()
    left, right = p.copy(), p.copy()
    left[1:3, 0], right[[0, 3], 0] = mid - 2, mid + 2
    lines[1][3:] = list(zip(texts, (left, right), strict=True))
    out = word_regions(img, lines, REF)
    assert out.stats["joined"] == 0


def test_pages_with_too_few_labels_are_refused():
    img, lines = _page()
    assert word_regions(img, lines[:2], REF).reason == "too_few_labelled"
    assert word_regions(img, [[("zz", p) for _, p in ln] for ln in lines], REF).reason == "too_few_anchors"


def test_half_a_line_in_one_box_is_cut_into_its_words():
    """Small print with wide spaces: the detector joins four words and more."""
    img, lines = _page()
    boxes = [p for _, p in lines[1]]
    lines[1] = [("jumps over the lazy", _union(boxes[0], boxes[-1]))]
    out = word_regions(img, lines, REF)
    assert out.stats["cut"] == 4
    got = _labels(out)
    for (w, p) in zip(ROWS[1], boxes, strict=True):
        assert np.abs(got[w][:, 0] - p[:, 0]).max() < 6


def test_a_box_is_fitted_to_the_ink_of_its_word():
    img, lines = _page()
    word, p = lines[1][1]
    x0, y0, x1, y1 = p[0, 0], p[0, 1], p[2, 0], p[2, 1]
    lines[1][1] = (word, _box(x0, y0, x1 + 12, y1 - 9))  # runs on into the white and cuts off the feet
    got = _labels(word_regions(img, lines, REF))[word]
    ink = np.argwhere(img[int(y0):int(y1), int(x0):int(x1)] < 128)
    np.testing.assert_allclose(got[2], [x0 + ink[:, 1].max(), y0 + ink[:, 0].max()], atol=4)


def test_a_box_is_not_stretched_over_a_rule_that_touches_the_word():
    img, lines = _page()
    word, p = lines[1][1]
    y = int(p[:, 1].mean())
    cv2.line(img, (0, y), (639, y), 0, 2)
    got = _labels(word_regions(img, lines, REF))
    assert word not in got or np.ptp(got[word][:, 0]) < np.ptp(p[:, 0]) + 10


def test_a_mark_set_apart_gets_its_own_box_and_a_close_one_does_not():
    def page(gap):
        img, lines = _page()
        _, p = lines[3][3]
        x = int(p[1, 0]) + gap
        cv2.rectangle(img, (x, int(p[0, 1]) + 4), (x + 3, int(p[2, 1]) - 8), 0, -1)
        lines[3][3] = ("sleep।", _box(p[0, 0], p[0, 1], x + 6, p[2, 1]))
        return img, lines

    ref = [*REF[:-1], "sleep।"]
    far = _labels(word_regions(*page(24), ref))
    assert {"sleep", "।"} <= set(far) and far["sleep"][1, 0] < far["।"][0, 0]
    assert "sleep।" in _labels(word_regions(*page(4), ref))
    # typed as two words
    assert {"sleep", "।"} <= set(_labels(word_regions(*page(24), [*REF, "।"])))
    out = word_regions(*page(4), [*REF, "।"])
    assert "sleep" not in _labels(out) and out.stats["boxes"] == len(REF)  # one box without a text


def test_two_words_with_a_mark_between_them_are_never_one_label():
    img, lines = _page()
    (_, a), (_, b) = lines[0][1:3]
    lines[0][1:3] = [("quick-brown", _union(a, b))]
    y = int(a[:, 1].mean())
    cv2.line(img, (int(a[1, 0]) - 4, y), (int(b[0, 0]) + 4, y), 0, 3)  # no gap to cut at
    out = word_regions(img, lines, [*REF[:2], "-", *REF[2:]])
    assert out.stats["no_gap"] == 3 and _ignored(out, *a.mean(0)) and _ignored(out, *b.mean(0))


def test_pieces_put_on_two_lines_by_mistake_are_joined_when_they_are_level():
    img, lines = _page()
    _, p = lines[1][3]
    mid = p[:, 0].mean()
    left, right = p.copy(), p.copy()
    left[1:3, 0], right[[0, 3], 0] = mid - 2, mid + 2
    lines[1:2] = [[*lines[1][:3], ("la", left)], [("zy", right)]]
    out = word_regions(img, lines, REF)
    assert out.stats["joined"] == 1 and "lazy" in _labels(out)


def test_a_mark_far_from_its_word_is_dirt():
    img, lines = _page()
    cv2.rectangle(img, (600, 100), (604, 120), 0, -1)
    lines[3].append(("।", _box(596, 96, 608, 124)))
    out = word_regions(img, lines, [*REF[:-1], "sleep।"])
    assert out.stats["boxes"] == len(REF) and _ignored(out, 602, 110)


def test_a_dash_without_a_box_is_ignored_and_a_rule_is_not():
    img, lines = _page()
    cv2.line(img, (440, 170), (470, 170), 0, 2)
    cv2.line(img, (20, 280), (620, 280), 0, 2)
    out = word_regions(img, lines, REF)
    assert _ignored(out, 455, 170) and not _ignored(out, 300, 280)


def test_the_full_stop_of_small_print_stays_in_its_box():
    img, lines = _page()
    small = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    word, p = lines[1][3]
    x, y = int(p[1, 0] / 2) + 1, 120 // 2 - 2
    small[y:y + 2, x:x + 2] = 0
    lines = [[(t, q / 2) for t, q in ln] for ln in lines]
    lines[1][3] = ("lazy.", _box(p[0, 0] / 2, p[0, 1] / 2, x + 4, p[2, 1] / 2))
    ref = [w + "." if w == "lazy" else w for w in REF]
    assert _labels(word_regions(small, lines, ref))["lazy."][1, 0] >= x + 2


def test_words_read_in_another_order_keep_their_boxes():
    """Two columns or verse: the transcription has them in another order than we read them."""
    ref = [w for row in (ROWS[0], ROWS[2], ROWS[1], ROWS[3]) for w in row]
    img, lines = _page()
    out = word_regions(img, lines, ref)
    assert out.stats["kept"] >= len(REF) - 1  # "the" is too short and too common to look for elsewhere
    assert {"jumps", "over", "dogs", "river"} <= set(_labels(out))
    assert align_groups(REF, ["zz"] * 12 + REF[:2]) == []  # still too little of the page


def test_one_word_for_a_far_longer_one_is_not_a_label():
    img, lines = _page()
    (_, a), (_, b) = lines[0][1:3]
    lines[0][1:3] = [("quickbrow", _union(a, b))]  # two words in one box, one of them not transcribed
    ref = [w for w in REF if w != "brown"]
    out = word_regions(img, lines, ref)
    assert not {"quick", "brown"} & set(_labels(out)) and _ignored(out, *b.mean(0))


def test_a_word_broken_at_the_line_end_and_cut_again_gets_two_boxes():
    img, lines = _page()
    (_, a), (_, b) = lines[1][3], lines[2][0]
    mid = a[:, 0].mean()
    left, right = a.copy(), a.copy()
    left[1:3, 0], right[[0, 3], 0] = mid - 2, mid + 2
    lines[1][3:], lines[2][0] = [("la", left), ("zy", right)], ("dogs", b)
    ref = [*REF[:7], "lazydogs", *REF[9:]]
    out = word_regions(img, lines, ref)
    assert out.stats["broken_at_line_end"] == 1 and out.stats["boxes"] == len(REF)
    assert any(np.allclose(np.array(r.polygon), a, atol=8) for r in out.regions if not r.ignore)


def test_a_sign_below_the_word_belongs_to_its_box():
    img, lines = _page()
    _, p = lines[1][1]
    x, y = int(p[:, 0].mean()), 121 + 3  # the letters of "over" end on the base line
    lines[1][1] = ("over", _box(p[0, 0], p[0, 1], p[1, 0], 122))
    cv2.line(img, (x - 8, y + 2), (x + 8, y + 2), 0, 3)
    got = _labels(word_regions(img, lines, REF))["over"]
    assert got[:, 1].max() >= y + 4
    cv2.line(img, (x - 8, y + 2), (x + 8, y + 2), 200, 3)  # print that shows through from the back is lighter
    assert _labels(word_regions(img, lines, REF))["over"][:, 1].max() < y + 4


def test_a_mark_of_the_next_line_is_no_sign_of_the_word_above():
    img, lines = _page()
    _, p = lines[1][1]
    x = int(p[:, 0].mean())
    lines[1][1] = ("over", _box(p[0, 0], p[0, 1], p[1, 0], 122))
    cv2.rectangle(img, (x, 124), (x + 4, 138), 0, -1)
    out = word_regions(img, lines, REF)
    assert _labels(out)["over"][:, 1].max() < 126 and _ignored(out, x + 2, 131)


def test_dandas_and_dot_leaders_without_a_box_are_ignored():
    img, lines = _page()
    cv2.rectangle(img, (480, 100), (483, 121), 0, -1)  # danda
    cv2.rectangle(img, (540, 100), (543, 113), 0, -1)  # "!"
    cv2.rectangle(img, (540, 118), (543, 121), 0, -1)
    cv2.rectangle(img, (600, 110), (603, 113), 0, -1)  # speck
    for x in range(440, 620, 12):
        cv2.rectangle(img, (x, 176), (x + 4, 180), 0, -1)
    out = word_regions(img, lines, REF)
    assert _ignored(out, 481, 110) and _ignored(out, 541, 106) and _ignored(out, 541, 120)
    assert _ignored(out, 530, 179) and not _ignored(out, 601, 111)


def test_a_heading_far_larger_than_the_text_keeps_its_whole_box():
    img, lines = _page()
    big = np.full((130, img.shape[1]), 255, np.uint8)
    cv2.putText(big, "HOi", (30, 115), cv2.FONT_HERSHEY_SIMPLEX, 4.0, 0, 6)
    lines = [[(t, p + [0, 130]) for t, p in ln] for ln in lines]
    lines.insert(0, [("HOi", _box(24, 20, 270, 122))])
    got = _labels(word_regions(np.concatenate([big, img]), lines, ["HOi", *REF]))["HOi"]
    assert np.ptp(got[:, 0]) > 150 and np.ptp(got[:, 1]) > 80  # not only the dot of the i


@pytest.mark.parametrize("space", [0, 9])
def test_a_box_is_only_cut_where_the_print_has_a_space(space):
    """Typists also put a space where the print has none: "bookshelf" typed as two words. The gaps between its letters
    are all alike then, and a cut would go between two of them."""
    img, lines = _page([*ROWS, []])
    x = 30
    for k, c in enumerate("bookshelf"):
        x += space if k == 4 else 0
        ink = np.full((60, 60), 255, np.uint8)
        cv2.putText(ink, c, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
        ink = ink[:, np.flatnonzero(ink.min(axis=0) < 128)]
        img[260:320, x:x + ink.shape[1]] = ink
        x += ink.shape[1] + 5
    lines[-1] = [("bookshelf", _box(28, 275, x - 3, 308))]
    out = word_regions(img, lines, [*REF, "book", "shelf"])
    if space:
        assert {"book", "shelf"} <= set(_labels(out))
    else:
        assert out.stats["cut"] == 0 and out.stats["no_gap"] == 2 and _ignored(out, x / 2, 292)
