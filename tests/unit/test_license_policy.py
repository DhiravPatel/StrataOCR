import copy

import pytest

from strataocr.data.license_policy import evaluate_license
from strataocr.data.manifest import DatasetManifest

BASE = {
    "dataset": {"id": "ds-test", "name": "t", "version": "1.0.0", "description": "d", "maintainer": "m"},
    "origin": {"type": "public", "source_description": "somewhere", "source_url": "https://example.org"},
    "license": {
        "spdx": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "verified": True,
        "verified_by": "reviewer",
        "verified_on": "2026-11-01",
        "commercial_use": "allowed",
        "redistribution": "allowed",
        "derivatives": "allowed",
        "model_weights_redistribution": "allowed",
    },
    "privacy": {"contains_personal_data": False, "consent_status": "not_applicable"},
    "tasks": ["recognition"],
    "languages": ["en"],
    "scripts": ["Latin"],
    "annotation": {"format": "strata-lines-jsonl"},
    "split_policy": {"description": "x"},
    "splits": {"train": {"annotations": "train.jsonl", "sha256": "0" * 64, "count": 1}},
}


def make(**overrides):
    d = copy.deepcopy(BASE)
    for path, value in overrides.items():
        cur = d
        keys = path.split("__")
        for k in keys[:-1]:
            cur = cur[k]
        cur[keys[-1]] = value
    return DatasetManifest.model_validate(d)


def test_verified_permissive_allowed():
    assert evaluate_license(make()).allowed


@pytest.mark.parametrize(
    "overrides",
    [
        {"license__spdx": "UNVERIFIED"},
        {"license__spdx": "SomeCustomLicense"},
        {"license__verified": False},
        {"license__verified_by": None},
        {"license__license_url": None},
        {"license__commercial_use": "unknown"},
        {"license__model_weights_redistribution": "unknown"},
        {"privacy__contains_personal_data": None},
        {"privacy__contains_personal_data": True, "privacy__consent_status": "unknown"},
        {"license__spdx": "CC-BY-NC-4.0", "license__commercial_use": "prohibited"},
    ],
)
def test_fail_closed_for_commercial_training(overrides):
    decision = evaluate_license(make(**overrides), "training-commercial")
    assert not decision.allowed and decision.reasons


def test_research_only_path():
    m = make(license__spdx="CC-BY-NC-4.0", license__commercial_use="prohibited")
    d = evaluate_license(m, "training-research")
    assert d.allowed and d.research_only
    unknown = make(license__commercial_use="unknown")
    assert not evaluate_license(unknown, "training-research").allowed


def test_unverified_blocked_for_every_purpose():
    m = make(license__spdx="UNVERIFIED", license__verified=False)
    for purpose in ("training-commercial", "training-research", "evaluation"):
        assert not evaluate_license(m, purpose).allowed


def test_manifest_schema_rejects_bad_language_script():
    with pytest.raises(ValueError):
        make(languages=["xx"])
    with pytest.raises(ValueError):
        make(languages=["hi"])  # Devanagari not in scripts
    with pytest.raises(ValueError):
        DatasetManifest.model_validate({**BASE, "unexpected": 1})
