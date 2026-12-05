"""Pipeline profiles (spec v2 §14.2, ADR-0028): presets over one set of models, recorded in results."""

from __future__ import annotations

from dataclasses import replace

import pytest

from strataocr.pipeline.ocr import PipelineConfig, pipeline_config_with
from strataocr.pipeline.profiles import DEFAULT_PROFILE, PROFILES, describe, profile_config


def test_profiles_and_default():
    assert list(PROFILES) == ["fast", "balanced", "accurate"] and DEFAULT_PROFILE == "balanced"
    assert profile_config("balanced") == replace(PipelineConfig(), profile="balanced")  # balanced = the defaults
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
