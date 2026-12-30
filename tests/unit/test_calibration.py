"""Word confidence calibration (spec v2 §7.7, §14.4, ADR-0029)."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from strataocr.pipeline.calibration import (
    CALIBRATION_VERSION,
    apply_platt,
    brier,
    calibration_path,
    config_fingerprint,
    ece,
    fit_platt,
    load_calibration,
)
from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig


def test_platt_fit_recovers_a_known_mapping_and_reduces_ece():
    rng = np.random.default_rng(0)
    raw = rng.uniform(0.3, 0.999, 20000)
    true_p = apply_platt(raw, 0.6, -1.2)  # over-confident raw scores
    labels = (rng.random(raw.size) < true_p).astype(int)
    a, b = fit_platt(raw, labels)
    assert abs(a - 0.6) < 0.05 and abs(b + 1.2) < 0.08
    cal = apply_platt(raw, a, b)
    assert ece(cal, labels) < 0.02 < ece(raw, labels)
    assert brier(cal, labels) < brier(raw, labels)


def test_fit_is_stable_on_separable_data():
    a, b = fit_platt(np.array([0.2, 0.3, 0.9, 0.95]), np.array([0, 0, 1, 1]))
    assert np.isfinite(a) and np.isfinite(b)


def test_fingerprint_ignores_limits_but_not_reading_settings():
    base = PipelineConfig()
    assert config_fingerprint(base) == config_fingerprint(replace(base, document_timeout_s=5, rec_batch_size=8))
    assert config_fingerprint(base) != config_fingerprint(replace(base, crop_pad=0.25))
    assert config_fingerprint(base) != config_fingerprint(replace(base, profile="accurate", rec_tta_pads=(0.1,)))


@pytest.mark.parametrize("change", [
    {"layout_min_area": 2}, {"gutter_split": False}, {"region_column_order": False}, {"column_gap": 1.5},
    {"topological_order": False}, {"row_merge_width": None}, {"region_merge_overlap": None},
    {"region_merge_types": "body"}, {"region_merge_line_share": None},
])
def test_layout_and_column_settings_need_their_own_calibration(change):
    """They decide what a line and a table is, so other noise lines, edge marks and dandas come out (ADR-0045)."""
    base = PipelineConfig()
    assert config_fingerprint(base) != config_fingerprint(replace(base, **change))


# Every PipelineConfig field must be classified: in the fingerprint (it changes recognised words, their scores or
# which of them are output) or ignored (it does not). A new field that is in neither list fails here, so adding a
# setting can never silently switch calibrated_confidence off again (as layout_min_area did in session 28).
FINGERPRINTED = {
    "max_side", "det_threshold", "det_box_threshold", "crop_pad", "crop_pad_x", "low_confidence",
    "deskew_min_degrees", "deskew_max_degrees", "detect_orientation", "use_layout", "orientation_sample",
    "gutter_short_side", "join_cut_words",
    "orientation_candidates", "orientation_accept", "orientation_margin", "rec_tta_pads", "page_script_prior",
    "page_script_min_share",
    "page_script_min_letters", "page_latin_min_share", "word_merge_gap", "table_reader", "profile", "tall_words",
    "vertical_min_aspect", "lm_weight", "word_counts", "lm_letters", "mark_cleanup", "noise_script_score",
    "attach_dandas", "min_line_score", "edge_mark_score", "orientation_min_letters", "danda_strokes",
    "det_split_tall", "skip_outside_page", "layout_min_area", "gutter_split", "row_merge_width",
    "region_merge_overlap", "region_merge_types", "region_merge_line_share", "region_column_order", "column_gap",
    "topological_order", "second_look_pad", "second_look_max_score", "dark_ground_area", "strip_words",
    "stray_mark_score",
    "loose_marks",
    "word_spaces",
    "drawn_rule_height",
    "row_tall_words", "row_hole_white", "row_box_height",
}


def test_every_pipeline_setting_is_classified_for_the_fingerprint():
    from dataclasses import fields

    from strataocr.pipeline.calibration import _FINGERPRINT_IGNORE

    names = {f.name for f in fields(PipelineConfig)}
    assert FINGERPRINTED.isdisjoint(_FINGERPRINT_IGNORE)
    assert names == FINGERPRINTED | set(_FINGERPRINT_IGNORE), (
        "classify new PipelineConfig fields: add them to FINGERPRINTED here or to calibration._FINGERPRINT_IGNORE")


def _write(tmp_path, **over):
    rep = {"version": CALIBRATION_VERSION, "report_id": "r1", "params": {"a": 0.5, "b": -1.0},
           "fitted_on": {"detector_sha256": "d", "recognizer_sha256": "r", "config_fingerprint": "f",
                         "layout_sha256": None}}
    rep["fitted_on"].update(over)
    path = calibration_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rep))


def test_calibration_applies_only_to_the_exact_configuration(tmp_path):
    assert load_calibration(tmp_path, "d", "r", "f") is None  # no report: never a number
    _write(tmp_path)
    cal = load_calibration(tmp_path, "d", "r", "f")
    assert cal is not None and cal.report_id == "r1" and 0 < cal(0.9) < 0.9
    assert load_calibration(tmp_path, "other-detector", "r", "f") is None
    assert load_calibration(tmp_path, "d", "other-recognizer", "f") is None
    assert load_calibration(tmp_path, "d", "r", "other-config") is None
    assert load_calibration(tmp_path, "d", "r", "f", "some-partner") is None  # fitted without a partner
    calibration_path(tmp_path).write_text("{not json")
    assert load_calibration(tmp_path, "d", "r", "f") is None


def test_calibration_is_tied_to_the_layout_model(tmp_path):
    _write(tmp_path, layout_sha256="l")
    assert load_calibration(tmp_path, "d", "r", "f", None, "l") is not None
    assert load_calibration(tmp_path, "d", "r", "f", None, "other-layout") is None
    assert load_calibration(tmp_path, "d", "r", "f") is None  # fitted with a layout model, none in use
    # a file from before the field existed does not say which layout model it was fitted with
    path = calibration_path(tmp_path)
    rep = json.loads(path.read_text())
    del rep["fitted_on"]["layout_sha256"]
    path.write_text(json.dumps(rep))
    assert load_calibration(tmp_path, "d", "r", "f", None, "l") is None
    assert load_calibration(tmp_path, "d", "r", "f") is None


def _pipeline(rec_dir) -> OCRPipeline:
    """A pipeline that knows only its settings and the checksums of its models."""
    pipe = OCRPipeline.__new__(OCRPipeline)
    pipe.det_ref, pipe.rec_ref, pipe._partner_ref, pipe.layout_ref = (
        SimpleNamespace(checkpoint_sha256=sha) for sha in ("d", "r", "p", "l"))
    pipe._partner, pipe.cfg = object(), PipelineConfig(word_counts="")
    pipe.rec_dir, pipe._cal_cache = rec_dir, None
    return pipe


@pytest.mark.parametrize("fitted_with", ["p", None])
@pytest.mark.parametrize("read_first", [True, False])
def test_switching_the_partner_off_never_keeps_the_other_calibration(tmp_path, fitted_with, read_first):
    pipe = _pipeline(tmp_path)
    _write(tmp_path, config_fingerprint=config_fingerprint(pipe.cfg), partner_sha256=fitted_with, layout_sha256="l")
    if read_first:  # with_config copies the filled cache
        assert (pipe.calibration() is not None) == (fitted_with == "p")
    alone = pipe.with_config(replace(pipe.cfg, use_partner=False))
    assert (alone.calibration() is not None) == (fitted_with is None)
    assert (pipe.calibration() is not None) == (fitted_with == "p")


def test_a_calibration_needs_exactly_the_partners_it_was_fitted_with(tmp_path):
    one, two = _pipeline(tmp_path), _pipeline(tmp_path)
    two._more_partners = ((object(), SimpleNamespace(checkpoint_sha256="a")),)
    for fitted_with in ("p", "a", "a+p", None):
        _write(tmp_path, config_fingerprint=config_fingerprint(one.cfg), partner_sha256=fitted_with, layout_sha256="l")
        one._cal_cache = two._cal_cache = None
        assert (one.calibration() is not None) == (fitted_with == "p")
        assert (two.calibration() is not None) == (fitted_with == "a+p")


def test_an_unused_layout_model_does_not_count(tmp_path):
    pipe = _pipeline(tmp_path)
    off = pipe.with_config(replace(pipe.cfg, use_layout=False))
    assert (pipe.layout_sha256, off.layout_sha256) == ("l", None)
    _write(tmp_path, config_fingerprint=config_fingerprint(off.cfg), partner_sha256="p")
    assert off.calibration() is not None and pipe.calibration() is None


def test_fit_converges_when_raw_scores_pile_up_near_one():
    """The first real fit diverged (a ~ 4e10): 89% of raw scores were ~1.0 while only 28% of words were correct."""
    rng = np.random.default_rng(1)
    raw = np.concatenate([rng.uniform(0.9995, 1.0, 30000), rng.uniform(0.2, 0.999, 4000)])
    labels = np.concatenate([rng.random(30000) < 0.30, rng.random(4000) < 0.05]).astype(int)
    a, b = fit_platt(raw, labels)
    assert np.isfinite(a) and np.isfinite(b) and 0 < a < 20
    cal = apply_platt(raw, a, b)
    assert ece(cal, labels) < 0.05 < ece(raw, labels)


def test_bad_calibrations_are_refused():
    from strataocr.pipeline.calibration import calibration_acceptable

    assert calibration_acceptable(0.5, -1.0, 0.4, 0.05) == []
    assert calibration_acceptable(4e10, 7e9, 0.46, 0.62)  # the diverged fit
    assert calibration_acceptable(-0.5, 1.0, 0.4, 0.05)  # inverted
    assert calibration_acceptable(0.5, -1.0, 0.05, 0.06)  # no improvement
