"""Pipeline profiles (spec v2 §14.2, ADR-0028): presets over one set of models, recorded in results."""

from __future__ import annotations

from dataclasses import replace

import pytest

from strataocr.pipeline import profiles
from strataocr.pipeline.ocr import PipelineConfig, pipeline_config_with
from strataocr.pipeline.profiles import (
    AFTER_RC12,
    BEFORE_RC12,
    DEFAULT_PROFILE,
    PROFILES,
    describe,
    missing_parts,
    profile_config,
)


@pytest.fixture
def after(monkeypatch):
    """The settings for the time after RC12, as if the owner had switched to them."""
    monkeypatch.setattr(profiles, "PROFILES", AFTER_RC12)


def test_profiles_and_default():
    assert list(PROFILES) == ["fast", "balanced", "accurate"] and DEFAULT_PROFILE == "balanced"
    assert PROFILES is BEFORE_RC12 or PROFILES is AFTER_RC12  # nothing in between
    with pytest.raises(ValueError, match="unknown profile"):
        profile_config("turbo")


def test_profile_keeps_base_limits_and_records_its_name():
    base = PipelineConfig(document_timeout_s=12.0, use_layout=True)
    cfg = profile_config("fast", base)
    assert cfg.profile == "fast" and cfg.document_timeout_s == 12.0 and cfg.limits == base.limits
    for k, v in PROFILES["fast"].options.items():
        assert getattr(cfg, k) == v


def test_explicit_options_apply_on_top_of_a_profile():
    cfg = pipeline_config_with({"rec_tta_pads": [0.2], "crop_pad": 0.3}, profile_config("accurate"))
    assert cfg.profile == "accurate" and cfg.rec_tta_pads == (0.2,) and cfg.crop_pad == 0.3
    with pytest.raises(ValueError, match="list of numbers"):
        pipeline_config_with({"rec_tta_pads": ["x"]})
    with pytest.raises(ValueError, match="unknown pipeline option"):
        pipeline_config_with({"profile": "fast"})  # profiles are chosen by name, not as an option


def test_describe_is_json_ready():
    import json

    d = describe()
    assert [p["name"] for p in d if p["default"]] == ["balanced"]
    json.dumps(d)


def test_profiles_module_does_not_import_the_model_stack():
    """The API process lists profiles (capabilities) without loading torch."""
    import subprocess
    import sys

    code = "import sys, strataocr.pipeline.profiles; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"


def test_settings_before_rc12_are_the_ones_that_were_served():
    assert {name: p.options for name, p in BEFORE_RC12.items()} == {
        "fast": {"use_layout": False, "orientation_candidates": "axis", "table_reader": "rules", "use_partner": False},
        "balanced": {},
        "accurate": {"rec_tta_pads": (0.10, 0.20)}}
    assert not any(p.partners or p.word_counts for p in BEFORE_RC12.values())  # so no result gets a new warning


def test_settings_after_rc12(after):
    before = replace(PipelineConfig(), **BEFORE_RC12["fast"].options, profile="fast")
    assert profile_config("fast") == before  # fast does the same work per page
    balanced, accurate = profile_config("balanced"), profile_config("accurate")
    assert (balanced.strip_words, balanced.join_line_ends, balanced.max_partners) == (6, 6.0, 1)
    assert balanced.second_look_pad is None
    best = {"strip_words": 6, "second_look_pad": 0.3, "second_look_max_score": 0.9, "join_line_ends": 6.0,
            "stray_mark_score": 0.7, "word_spaces": 5.0, "drawn_rule_height": 2.0, "loose_marks": 3.0}
    assert accurate == pipeline_config_with(best, PipelineConfig(profile="accurate"))  # exactly what was measured
    assert describe()[1]["settings"]["strip_words"] == 6


def test_a_profile_names_what_it_lacks(after):
    assert missing_parts("accurate", 2, True) == missing_parts("balanced", 1, True) == []
    assert missing_parts("accurate", 1, True) == ["1 of 2 partner recognizer(s)"]
    assert missing_parts("balanced", 0, False) == ["1 of 1 partner recognizer(s)", "word counts"]
    assert missing_parts("fast", 0, False) == missing_parts("somebody's own", 0, False) == []
