import numpy as np
import pytest

from strataocr.core.errors import ValidationFailed
from strataocr.synthetic.corpus import TextSampler, script_inventory
from strataocr.synthetic.degrade import DegradationConfig, apply_homography, degrade, rotate
from strataocr.synthetic.fonts import FontRegistry
from strataocr.synthetic.lines import LinesConfig, generate_lines
from strataocr.synthetic.render import render_line_mask, segment_runs


@pytest.fixture(scope="module")
def reg():
    return FontRegistry.load()


def test_fonts_verified_and_licensed(reg):
    assert len(reg.fonts) >= 20
    assert all(f.license == "OFL-1.1" for f in reg.fonts)
    for script in ["Latin", "Devanagari", "Gujarati", "Bengali", "Tamil", "Telugu", "Kannada", "Malayalam", "Gurmukhi"]:
        assert reg.for_script(script)


def test_segment_runs_mixed(reg):
    hi = reg.for_script("Devanagari")[0]
    lat = reg.for_script("Latin")[0]
    runs = segment_runs("Total राशि 100।", {"Devanagari": hi, "Latin": lat}, lat)
    assert "".join(r.text for r in runs) == "Total राशि 100।"
    assert any(r.font is hi for r in runs) and any(r.font is lat for r in runs)


def test_uncovered_grapheme_fails(reg):
    lat = reg.for_script("Latin")[0]
    with pytest.raises(ValidationFailed):
        segment_runs("漢", {"Latin": lat}, lat)


def test_render_produces_ink(reg):
    lat = reg.for_script("Latin")[0]
    mask = render_line_mask(segment_runs("Hello", {"Latin": lat}, lat), 32)
    assert mask.shape[0] > 10 and mask.max() > 0.9


def test_syllables_are_valid():
    sampler = TextSampler()
    rng = np.random.default_rng(0)
    from strataocr.core.unicode import validate_label

    for script in ["Devanagari", "Tamil", "Malayalam", "Gurmukhi"]:
        inv = script_inventory(script)
        assert inv.consonants and inv.vowel_signs
        for _ in range(50):
            assert validate_label(sampler.syllable_word(script, rng)) == []


def test_degrade_range_and_determinism():
    img = np.ones((40, 200), np.float32)
    img[10:30, 20:180] = 0.1
    cfg = DegradationConfig(probability=1.0, max_ops=4)
    a, ops_a, _ = degrade(img, np.random.default_rng(5), cfg)
    b, ops_b, _ = degrade(img, np.random.default_rng(5), cfg)
    assert ops_a == ops_b and np.array_equal(a, b)
    assert a.min() >= 0 and a.max() <= 1


def test_rotation_homography_maps_points():
    img = np.ones((100, 200), np.float32)
    img[45:55, 95:105] = 0
    out, m = rotate(img, np.random.default_rng(1), max_deg=10)
    cx, cy = apply_homography(np.array([[100.0, 50.0]]), m)[0]
    assert out[int(round(cy)), int(round(cx))] < 0.5


def test_generation_is_deterministic(tmp_path):
    def cfg(out):
        return LinesConfig.model_validate(
            {
                "seed": 3,
                "dataset": {"id": "det-test", "name": "d", "description": "d"},
                "output_dir": str(out),
                "languages": {"en": 1, "bn": 1},
                "splits": {"train": 10, "test": 4},
                "workers": 1,
            }
        )

    m1 = generate_lines(cfg(tmp_path / "a"), overwrite=True)
    m2 = generate_lines(cfg(tmp_path / "b"), overwrite=True)
    for split in ("train", "test"):
        assert (m1.parent / f"{split}.jsonl").read_bytes() == (m2.parent / f"{split}.jsonl").read_bytes()


def test_generator_refuses_foreign_directory(tmp_path):
    out = tmp_path / "precious"
    out.mkdir()
    (out / "notes.txt").write_text("user data")
    cfg = LinesConfig.model_validate(
        {
            "dataset": {"id": "x-test", "name": "d", "description": "d"},
            "output_dir": str(out),
            "languages": {"en": 1},
            "splits": {"train": 2},
            "workers": 1,
        }
    )
    with pytest.raises(ValidationFailed):
        generate_lines(cfg, overwrite=True)
    assert (out / "notes.txt").exists()
