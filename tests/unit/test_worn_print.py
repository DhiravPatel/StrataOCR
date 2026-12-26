"""Worn print (synthetic/worn.py): opt-in, reproducible, earlier datasets unchanged, small marks kept."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap

import cv2
import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from strataocr.synthetic import pages, worn
from strataocr.synthetic.crops import CropsConfig, _page_config, config_dict
from strataocr.synthetic.pages import PagesConfig, render_page
from tests.conftest import REPO

BASE = {"seed": 9, "dataset": {"id": "worn-test", "name": "c", "description": "c"}, "languages": {"hi": 1, "ta": 1},
        "pages": {"train": 2}, "words_per_page": 6, "workers": 1, "output_dir": "x"}
CONFIG = REPO / "configs/synthetic/crops-v7-worn.yaml"


def _page_cfg(**kw) -> dict:
    return _page_config(CropsConfig.model_validate({**BASE, **kw}))


def _digest(cfg: dict, idx: int) -> str:
    img, regions, meta = render_page(cfg, 0, idx)
    return hashlib.sha256(img.tobytes() + json.dumps([regions, meta], sort_keys=True).encode()).hexdigest()


def _ink() -> np.ndarray:
    """Letters 6 pixels thick, each with a separate dot above it."""
    ink = np.zeros((300, 600), np.float32)
    for x in range(30, 560, 60):
        for y in (60, 160, 260):
            cv2.rectangle(ink, (x, y - 30), (x + 34, y), 1.0, 6)
            cv2.circle(ink, (x + 17, y - 45), 5, 1.0, -1)
    return ink


def test_unset_option_is_not_recorded_or_passed_on():
    cfg = CropsConfig.model_validate(BASE)
    assert "worn_print" not in config_dict(cfg) and "worn_print" not in _page_config(cfg)
    assert config_dict(cfg.model_copy(update={"worn_print": 0.5}))["worn_print"] == 0.5
    assert _page_cfg(worn_print=0.5)["worn_print"] == 0.5


@pytest.mark.parametrize("value", [-0.1, 1.1, "often"])
def test_probability_is_validated(value):
    with pytest.raises(ValidationError):
        CropsConfig.model_validate({**BASE, "worn_print": value})
    with pytest.raises(ValidationError):
        PagesConfig.model_validate({**_page_cfg(), "worn_print": value})


def test_pages_that_are_not_worn_are_unchanged(monkeypatch):
    """Neither the unset option nor a page the option does not pick changes one byte."""
    def fail(*_):
        raise AssertionError("worn_page called")

    monkeypatch.setattr(pages, "worn_page", fail)
    for extra in ({}, {"print_realism": 1.0}):
        assert _digest(_page_cfg(**extra), 0) == _digest(_page_cfg(**extra, worn_print=1e-9), 0)


@pytest.mark.parametrize("version", ["v1", "v2", "v3", "v4"])
def test_published_crops_keep_their_bytes(version):
    """Re-render pages of the published r9 sets and compare the crops with the files made before worn print existed."""
    from strataocr.pipeline.ocr import crop_word

    data = REPO / f"datasets/synthetic/strata-synth-crops-{version}-r9"
    if not (data / "test.jsonl").exists():
        pytest.skip("published dataset is not on this machine")
    config = REPO / f"configs/synthetic/crops-{version}-vocab2.yaml"
    cfg = CropsConfig.model_validate(yaml.safe_load(config.read_text("utf-8")))
    records = [json.loads(line) for line in (data / "test.jsonl").read_text("utf-8").splitlines()]
    checked = 0
    for index in range(4):
        img, regions, _ = render_page(_page_config(cfg), 0, index)
        rng = np.random.default_rng([cfg.seed, 0, index, 7])
        words = [r for r in regions if r.get("text") and r.get("level") == "word"]
        if len(words) > cfg.words_per_page:
            pick = rng.choice(len(words), size=cfg.words_per_page, replace=False)
            words = [words[int(k)] for k in sorted(pick)]
        crops = {}
        for k, r in enumerate(words):
            poly = np.array(r["polygon"], np.float64)
            h = float(np.ptp(poly[:, 1])) or 1.0
            poly = poly + rng.uniform(-cfg.jitter * h, cfg.jitter * h, size=poly.shape)
            crops[f"test-{index:06d}-{k:03d}"] = crop_word(img, poly, cfg.crop_pad, cfg.crop_pad_x,
                                                           upright=cfg.upright_tall_words)
        for rec in (r for r in records if r["meta"]["page"] == f"test-{index:06d}"):
            stored = cv2.imread(str(data / rec["image"]), cv2.IMREAD_GRAYSCALE)
            assert np.array_equal(crops[rec["id"]], stored), rec["id"]
            checked += 1
    assert checked > 40


def test_worn_pages_keep_words_and_replace_the_older_effects():
    _, plain, m0 = render_page(_page_cfg(print_realism=1.0), 0, 0)
    img, regions, meta = render_page(_page_cfg(print_realism=1.0, worn_print=1.0), 0, 0)
    assert [r["text"] for r in plain] == [r["text"] for r in regions] and m0["layout"] == meta["layout"]
    ops = meta["degradations"]
    assert ops[0] == "worn_ink" and ops[1] in {f"scan_{s}" for s in worn.SCANS}
    assert set(ops) <= {"worn_ink", ops[1], "show_through", "low_res", "rotate", "perspective"}
    assert img.dtype == np.uint8


def test_worn_page_is_deterministic_and_leaves_its_input_alone():
    ink = _ink()
    before = ink.copy()
    a, ops_a = worn.worn_page(ink, np.random.default_rng(3))
    b, ops_b = worn.worn_page(ink, np.random.default_rng(3))
    c, _ = worn.worn_page(ink, np.random.default_rng(4))
    assert np.array_equal(ink, before) and np.array_equal(a, b) and ops_a == ops_b and not np.array_equal(a, c)
    assert a.shape == ink.shape and a.dtype == np.float32 and a.min() >= 0 and a.max() <= 1


def test_empty_page_is_scanned_without_error():
    page, _ = worn.worn_page(np.zeros((80, 120), np.float32), np.random.default_rng(1))
    assert np.isfinite(page).all() and page.mean() > 0.6


def test_half_width_measures_letters_not_ruling_lines():
    ink = _ink()
    alone = worn.half_width(ink)
    assert 2.0 <= alone <= 4.0
    for y in range(75, 300, 6):
        if not ink[y].any():
            ink[y] = 1.0
    assert worn.half_width(ink) == pytest.approx(alone, abs=0.6)
    assert worn.half_width(np.zeros((5, 5), np.float32)) == 0.0


def test_wear_never_erases_a_dot_but_does_change_the_strokes():
    ink = _ink()
    hw = worn.half_width(ink)
    changed = []
    for seed in range(25):
        out = worn.wear_ink(ink, np.random.default_rng(seed), hw)
        for x in range(30, 560, 60):
            for y in (60, 160, 260):
                assert out[y - 45, x + 17] > 0.5, (seed, x, y)
        changed.append(float(np.abs(out - ink).sum() / ink.sum()))
    assert min(changed) > 0.05 and max(changed) < 0.9


HASHSEED_SCRIPT = textwrap.dedent("""
    import hashlib, sys
    from strataocr.synthetic.crops import CropsConfig, generate_crops
    cfg = CropsConfig.model_validate({"seed": 5, "dataset": {"id": "hs-worn", "name": "h", "description": "h"},
        "output_dir": sys.argv[1], "languages": {"hi": 1, "te": 1}, "mix_prob": 0.2, "pages": {"train": 3},
        "words_per_page": 6, "worn_print": 1.0, "workers": int(sys.argv[2])})
    m = generate_crops(cfg, overwrite=True)
    h = hashlib.sha256((m.parent / "train.jsonl").read_bytes())
    for p in sorted((m.parent / "images" / "train").iterdir()):
        h.update(p.read_bytes())
    print(h.hexdigest())
""")


def test_identical_across_processes_and_hash_seeds(tmp_path):
    def run(seed: str, workers: str) -> str:
        proc = subprocess.run([sys.executable, "-c", HASHSEED_SCRIPT, str(tmp_path / seed), workers], cwd=REPO,
                              env={**os.environ, "PYTHONHASHSEED": seed}, capture_output=True, text=True, check=True)
        return proc.stdout.strip().splitlines()[-1]

    assert run("0", "1") == run("3", "2")


def test_shipped_config_is_valid_and_opts_in():
    cfg = CropsConfig.model_validate(yaml.safe_load(CONFIG.read_text("utf-8")))
    assert cfg.worn_print and cfg.upright_tall_words
    assert cfg.output_dir == f"datasets/synthetic/{cfg.dataset.id}"
    others = [yaml.safe_load(p.read_text("utf-8")) for p in sorted(CONFIG.parent.glob("crops-*.yaml")) if p != CONFIG]
    assert cfg.seed not in [c["seed"] for c in others] and cfg.dataset.id not in [c["dataset"]["id"] for c in others]
