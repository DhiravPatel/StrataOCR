"""Word confidence calibration (spec v2 §7.7, §14.4, ADR-0029)."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np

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
from strataocr.pipeline.ocr import PipelineConfig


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


def _write(tmp_path, **over):
    rep = {"version": CALIBRATION_VERSION, "report_id": "r1", "params": {"a": 0.5, "b": -1.0},
           "fitted_on": {"detector_sha256": "d", "recognizer_sha256": "r", "config_fingerprint": "f"}}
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
    calibration_path(tmp_path).write_text("{not json")
    assert load_calibration(tmp_path, "d", "r", "f") is None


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
