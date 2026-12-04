"""Property-based tests (Hypothesis): Unicode, tokenizer, metrics, geometry, manifests."""

import numpy as np
import yaml
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from strataocr.core.aksara import aksaras
from strataocr.core.unicode import graphemes, normalize, validate_label
from strataocr.data.validate import validate_dataset
from strataocr.detection.geometry import order_clockwise, polygon_iou
from strataocr.evaluation.metrics import evaluate_pairs, levenshtein
from strataocr.pipeline.reading_order import Box, group_lines, xy_cut
from strataocr.recognition.tokenizer import build_standard_vocab
from strataocr.training.data import prepare_line_image

TOK = build_standard_vocab()
VOCAB_TEXT = st.text(alphabet=st.sampled_from(TOK.tokens[1:]), max_size=80)


@given(st.text(max_size=200))
def test_graphemes_partition_text(s):
    assert "".join(graphemes(s)) == s


INDIC_TEXT = st.text(alphabet=st.one_of(st.characters(min_codepoint=0x0900, max_codepoint=0x0D7F),
                                        st.sampled_from(["\u200c", "\u200d", " ", "a", "1", "\u0301"])), max_size=120)


@given(st.one_of(INDIC_TEXT, st.text(max_size=120)))
def test_aksaras_partition_text(s):
    parts = aksaras(s)
    assert "".join(parts) == s and all(parts)
    assert aksaras(s) == parts  # deterministic


@given(INDIC_TEXT)
def test_aksaras_never_split_inside_a_non_indic_grapheme(s):
    """Aksara boundaries are a subset of grapheme boundaries outside the Indic blocks."""
    n = normalize(s)
    if all(not ("\u0900" <= ch <= "\u0d7f" or ch in "\u200c\u200d") for ch in n):
        assert aksaras(n) == graphemes(n)


@given(st.text(max_size=200))
def test_validate_label_never_crashes(s):
    validate_label(s)


@given(VOCAB_TEXT)
def test_tokenizer_round_trip_after_nfc(s):
    n = normalize(s)
    if not TOK.unknown_chars(n):
        assert TOK.decode(TOK.encode(n)) == n


@given(st.text(max_size=30), st.text(max_size=30))
def test_levenshtein_metric_axioms(a, b):
    d = levenshtein(a, b)
    assert d == levenshtein(b, a)
    assert abs(len(a) - len(b)) <= d <= max(len(a), len(b))
    assert (d == 0) == (a == b)


@given(st.lists(st.tuples(st.text(min_size=1, max_size=20), st.text(max_size=20)), min_size=1, max_size=10))
def test_metrics_bounds(pairs):
    r = evaluate_pairs([(a, b, None) for a, b in pairs])["strict"]["overall"]
    assert 0 <= r["exact_line_accuracy"] <= 1
    assert r["cer"] is None or r["cer"] >= 0


coord = st.floats(-1e4, 1e4, allow_nan=False, allow_infinity=False)


@given(
    st.lists(st.tuples(coord, coord), min_size=3, max_size=8), st.lists(st.tuples(coord, coord), min_size=3, max_size=8)
)
@settings(suppress_health_check=[HealthCheck.too_slow])
@example(a=[(0.0, 0.0), (0.0, 1.0), (1.0, -1.0)], b=[(0.0, -1.0), (1.0, 9.078926297042028e-30), (-1.0, 0.0)])
@example(a=[(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 5.960464477539063e-08)], b=[(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)])
def test_iou_bounded_and_symmetric_for_any_polygons(a, b):
    import cv2

    ha = cv2.convexHull(np.array(a, np.float32)).reshape(-1, 2)
    hb = cv2.convexHull(np.array(b, np.float32)).reshape(-1, 2)
    if len(ha) < 3 or len(hb) < 3:
        return
    iou = polygon_iou(ha, hb)
    assert 0.0 <= iou <= 1.0 + 1e-6
    assert abs(iou - polygon_iou(hb, ha)) < 1e-3
    assert len(order_clockwise(ha)) == len(ha)


@given(st.integers(1, 3000), st.integers(1, 400))
@settings(max_examples=40)
def test_prepare_line_image_extreme_dims(w, h):
    out = prepare_line_image(np.full((h, w), 255, np.uint8), 48, 1024)
    assert out.shape[0] == 48 and 4 <= out.shape[1] <= 1024


box = st.builds(
    lambda x, y, w, h: Box(x, y, x + w, y + h),
    st.floats(0, 2000),
    st.floats(0, 2000),
    st.floats(1, 300),
    st.floats(1, 80),
)


@given(st.lists(box, max_size=60))
@settings(max_examples=60, suppress_health_check=[HealthCheck.too_slow])
def test_reading_order_is_a_partition(boxes):
    lines = group_lines(boxes)
    assert sorted(i for ln in lines for i in ln.word_indices) == list(range(len(boxes)))
    lb = [ln.box for ln in lines]
    blocks = xy_cut(lb, 10.0) if lb else []
    assert sorted(i for b in blocks for i in b) == list(range(len(lb)))


@given(
    st.recursive(
        st.none() | st.booleans() | st.integers() | st.text(max_size=10),
        lambda c: st.lists(c, max_size=4) | st.dictionaries(st.text(max_size=8), c, max_size=4),
        max_leaves=20,
    )
)
@settings(max_examples=60, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_malformed_manifests_fail_closed(tmp_path_factory, data):
    p = tmp_path_factory.mktemp("m") / "manifest.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert not validate_dataset(p).passed


region = st.tuples(st.sampled_from(["paragraph", "table", "figure", "title"]), st.floats(0, 1), box)


@given(st.lists(box, max_size=40), st.lists(region, max_size=8))
@settings(max_examples=60, suppress_health_check=[HealthCheck.too_slow])
def test_assemble_blocks_assigns_every_line_once(lines, regions):
    from strataocr.pipeline.reading_order import assemble_blocks

    units = assemble_blocks(lines, 12.0, regions or None)
    assigned = sorted(i for u in units for i in u.lines)
    assert assigned == list(range(len(lines)))
    assert all(u.lines or u.type == "figure" for u in units)
