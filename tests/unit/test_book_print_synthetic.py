"""T-062: serif/letterpress fonts (inventory-v2) and print realism are opt-in and keep earlier datasets identical."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from strataocr.data.validate import validate_dataset
from strataocr.synthetic.crops import CropsConfig, _page_config, generate_crops
from strataocr.synthetic.pages import PagesConfig, config_dict, render_page

BASE = {"seed": 9, "dataset": {"id": "crops-test", "name": "c", "description": "c"}, "languages": {"en": 1, "kn": 1},
        "pages": {"train": 2, "test": 1}, "words_per_page": 6, "workers": 1}


def _digest(cfg: dict, idx: int) -> str:
    img, regions, meta = render_page(cfg, 0, idx)
    return hashlib.sha256(img.tobytes() + json.dumps([regions, meta], sort_keys=True).encode()).hexdigest()


def test_unset_options_are_not_recorded_and_keep_the_config_hash():
    cfg = PagesConfig.model_validate(yaml.safe_load(Path("configs/synthetic/pages-smoke.yaml").read_text()))
    d = config_dict(cfg)
    assert "font_inventory" not in d and "print_realism" not in d
    assert "font_inventory" in config_dict(cfg.model_copy(update={"font_inventory": "x.yaml"}))


def test_print_realism_uses_its_own_rng_stream():
    """Opting in changes the pixels but not the page content: same words, same boxes before degradation draws."""
    plain = _page_config(CropsConfig.model_validate({**BASE, "output_dir": "x"}))
    real = {**plain, "print_realism": 1.0}
    _, r0, m0 = render_page(plain, 0, 0)
    img1, r1, m1 = render_page(real, 0, 0)
    assert [r["text"] for r in r0] == [r["text"] for r in r1] and m0["layout"] == m1["layout"]
    assert {"ink_spread", "ink_starve"} & set(m1["degradations"])
    assert _digest(real, 0) == _digest(real, 0)  # deterministic


def test_book_print_crops_validate_and_reproduce(tmp_path):
    def make(out):
        return generate_crops(CropsConfig.model_validate({
            **BASE, "output_dir": str(out), "font_inventory": "configs/fonts/inventory-v2.yaml", "print_realism": 1.0,
        }), overwrite=True)

    m1, m2 = make(tmp_path / "a"), make(tmp_path / "b")
    rep = validate_dataset(m1, purpose="training-commercial")
    assert rep.passed, [i.to_dict() for i in rep.errors]
    assert (m1.parent / "train.jsonl").read_bytes() == (m2.parent / "train.jsonl").read_bytes()
    assert "inventory-v2" in " ".join(yaml.safe_load(m1.read_text())["license"]["components"])


def test_missing_glyph_falls_back_deterministically_and_never_renders_tofu():
    from strataocr.synthetic.fonts import FontRegistry
    from strataocr.synthetic.render import segment_runs

    reg = FontRegistry.load("configs/fonts/inventory-v2.yaml")
    old = reg.by_id["oldstandard-regular"]  # no ₹ glyph
    with pytest.raises(Exception, match="does not cover"):
        segment_runs("₹500", {"Latin": old}, old)
    runs = segment_runs("₹500", {"Latin": old}, old, tuple(sorted(reg.fonts, key=lambda f: f.id)))
    assert all(r.font.covers(r.text) for r in runs) and "".join(r.text for r in runs) == "₹500"


def test_inventory_v2_is_a_pinned_superset_of_v1():
    v1 = yaml.safe_load(Path("configs/fonts/inventory.yaml").read_text())["fonts"]
    v2 = yaml.safe_load(Path("configs/fonts/inventory-v2.yaml").read_text())["fonts"]
    assert v1 == v2[: len(v1)]
    assert len({f["file"] for f in v2}) == len(v2) and all(f["license"] == "OFL-1.1" for f in v2)
    assert np.all([len(f["sha256"]) == 64 for f in v2])


def test_letter_spacing_units_never_split_conjuncts():
    from strataocr.synthetic.render import spacing_units

    cases = {
        "ਪ੍ਰਕਾਸ਼": ["ਪ੍ਰ", "ਕਾ", "ਸ਼"],  # UAX #29 splits ਪ੍ | ਰ: subjoined ra must stay attached
        "ಕನ್ನಡ": ["ಕ", "ನ್ನ", "ಡ"],
        "क्षत्रिय": ["क्ष", "त्रि", "य"],
        "ന്റെ": ["ന്റെ"],
        "கற்க": ["க", "ற்க"],  # Tamil pulli: kept with the next letter (no visible change, just less spacing)
        "book": ["b", "o", "o", "k"],
    }
    for text, units in cases.items():
        assert spacing_units(text) == units and "".join(units) == text


def test_tracked_rendering_is_wider_and_zero_tracking_is_unchanged():
    from strataocr.synthetic.fonts import FontRegistry
    from strataocr.synthetic.render import render_mask_with_baseline, segment_runs, text_width

    reg = FontRegistry.load("configs/fonts/inventory-v2.yaml")
    font = reg.for_script("Malayalam", "regular")[0]
    runs = segment_runs("അങ്ങയ്ക്കറിഞ്ഞു", {"Malayalam": font}, reg.for_script("Latin", "regular")[0])
    plain, b0 = render_mask_with_baseline(runs, 24)
    same, b1 = render_mask_with_baseline(runs, 24, 0.0)
    assert np.array_equal(plain, same) and b0 == b1
    wide, _ = render_mask_with_baseline(runs, 24, 0.3)
    assert wide.shape[1] > plain.shape[1] + 0.3 * 24 * 3  # 5 units -> 4 gaps of 7.2 px (glyph overhangs aside)
    units = ("അ", "ങ്ങ", "യ്ക്ക", "റി", "ഞ്ഞു")
    assert text_width(runs, 24, 0.3) == pytest.approx(sum(font.pil_font(24).getlength(u) for u in units)
                                                      + 4 * 0.3 * 24)


def test_letter_spacing_is_opt_in_recorded_and_reproducible():
    cfg = PagesConfig.model_validate(yaml.safe_load(Path("configs/synthetic/pages-smoke.yaml").read_text()))
    assert "letter_spacing" not in config_dict(cfg)
    on = config_dict(cfg.model_copy(update={"letter_spacing": 1.0, "languages": {"ml": 1.0}}))
    _, regions, meta = render_page(on, 0, 0)
    assert 0.08 <= meta["letter_spacing"] <= 0.35 and any(r["level"] == "word" for r in regions)
    assert _digest(on, 0) == _digest(on, 0)
    off = config_dict(cfg.model_copy(update={"letter_spacing": None, "languages": {"ml": 1.0}}))
    assert "letter_spacing" not in render_page(off, 0, 0)[2]
