"""T-066: traditional-orthography fonts, oblique type and v2 syllables are opt-in; earlier datasets are unchanged."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from strataocr.synthetic.corpus import TextSampler
from strataocr.synthetic.crops import CropsConfig, _page_config
from strataocr.synthetic.pages import PagesConfig, config_dict, render_page
from strataocr.synthetic.render import shear_mask

TAMIL_ANUSVARA, TAMIL_PULLI = "ஂ", "்"
CHILLUS = set("ൺൻർൽൾ")


def _smoke(**update) -> dict:
    cfg = PagesConfig.model_validate(yaml.safe_load(Path("configs/synthetic/pages-smoke.yaml").read_text()))
    return config_dict(cfg.model_copy(update=update))


def test_inventory_v3_is_a_pinned_ofl_superset_of_v2():
    v2 = yaml.safe_load(Path("configs/fonts/inventory-v2.yaml").read_text())["fonts"]
    v3 = yaml.safe_load(Path("configs/fonts/inventory-v3.yaml").read_text())["fonts"]
    assert v2 == v3[: len(v2)]
    added = {f["id"] for f in v3[len(v2):]}
    assert {"rachana-regular", "rachana-bold", "mandali-regular", "peddana-regular", "suranna-regular"} <= added
    assert len({f["file"] for f in v3}) == len(v3) and all(f["license"] == "OFL-1.1" for f in v3)
    # pinned to a commit, never a moving branch
    assert all("/main/" not in f["source_url"] and "/master/" not in f["source_url"] for f in v3[len(v2):])


def test_shear_mask_slants_right_keeps_rows_and_rejects_negative():
    mask = np.zeros((20, 6), np.float32)
    mask[:, 2:4] = 1.0  # a vertical stroke
    assert shear_mask(mask, 0.0) is mask
    out = shear_mask(mask, 0.25)
    assert out.shape[0] == 20 and out.shape[1] >= 2 + int(0.25 * 19)  # 2 px stroke + 4.75 px lean, ink-cropped
    top, bottom = np.argmax(out[0] > 0.5), np.argmax(out[-1] > 0.5)
    assert top > bottom  # leans right: the top of the stroke is further right than its foot
    assert np.allclose(out.sum(axis=1), mask.sum(axis=1), atol=0.05)  # rows keep their ink
    with pytest.raises(ValueError):
        shear_mask(mask, -0.1)


def test_oblique_is_opt_in_recorded_reproducible_and_keeps_the_page_content():
    assert "oblique" not in _smoke()
    off = _smoke(languages={"ta": 1.0})
    on = _smoke(languages={"ta": 1.0}, oblique=1.0)
    img0, r0, m0 = render_page(off, 0, 0)
    img1, r1, m1 = render_page(on, 0, 0)
    assert 0.12 <= m1["oblique"] <= 0.30 and "oblique" not in m0
    # own RNG stream: the page's first draws are unchanged (wider words may then wrap differently)
    assert m0["layout"] == m1["layout"] and m0["body_font_size"] == m1["body_font_size"] and r0[0] != r1[0]
    assert r0[0]["text"] == r1[0]["text"]
    width = lambda r: r["polygon"][1][0] - r["polygon"][0][0]  # noqa: E731
    assert width(r1[0]) > width(r0[0])  # the same word, slanted, is wider
    img2, r2, _ = render_page(on, 0, 0)
    assert np.array_equal(img1, img2) and r1 == r2


def test_v2_syllables_fix_tamil_and_add_malayalam_chillus_only():
    rng = np.random.default_rng(3)
    ta = [TextSampler(syllables="v2").syllable_word("Tamil", rng) for _ in range(500)]
    assert not any(TAMIL_ANUSVARA in w for w in ta) and sum(w.endswith(TAMIL_PULLI) for w in ta) > 50
    rng = np.random.default_rng(3)
    ml = "".join(TextSampler(syllables="v2").syllable_word("Malayalam", rng) for _ in range(500))
    assert CHILLUS & set(ml)
    # v1 (the default) is unchanged, and v2 leaves every other script's draws identical
    for script in ("Tamil", "Telugu", "Devanagari"):
        a, b = np.random.default_rng(5), np.random.default_rng(5)
        assert [TextSampler().syllable_word(script, a) for _ in range(50)] == [
            TextSampler(syllables="v1").syllable_word(script, b) for _ in range(50)]
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    assert [TextSampler().syllable_word("Telugu", a) for _ in range(50)] == [
        TextSampler(syllables="v2").syllable_word("Telugu", b) for _ in range(50)]
    with pytest.raises(ValueError):
        TextSampler(syllables="v3")


def test_new_options_pass_through_crops_and_stay_out_of_the_hash_when_unset():
    base = {"seed": 9, "dataset": {"id": "c", "name": "c", "description": "c"}, "languages": {"ta": 1},
            "pages": {"train": 1}, "output_dir": "x"}
    plain = _page_config(CropsConfig.model_validate(base))
    assert not {"oblique", "syllables"} & set(plain)
    opted = _page_config(CropsConfig.model_validate({**base, "oblique": 0.5, "syllables": "v2",
                                                      "font_inventory": "configs/fonts/inventory-v3.yaml"}))
    assert opted["oblique"] == 0.5 and opted["syllables"] == "v2"
    assert PagesConfig.model_validate(opted).syllables == "v2"
    with pytest.raises(ValueError):
        PagesConfig.model_validate({**opted, "syllables": "v9"})


def test_long_s_rule():
    from strataocr.synthetic.pages import long_s_word

    assert [long_s_word(w) for w in ("state", "business", "was", "offset", "sister", "ass")] == \
        ["ſtate", "buſineſs", "was", "offset", "ſiſter", "aſs"]


def test_long_s_pages_only_touch_english_and_are_recorded():
    from strataocr.synthetic.pages import PagesConfig, config_dict, render_page

    base = {"seed": 77, "dataset": {"id": "ls", "name": "t", "description": "t"}, "output_dir": "unused",
            "languages": {"en": 1, "hi": 1}, "splits": {"train": 1}, "layouts": {"paragraphs": 1}, "mix_prob": 0.0}
    assert "long_s" not in config_dict(PagesConfig.model_validate(base))
    d = config_dict(PagesConfig.model_validate({**base, "long_s": 1.0}))
    seen_en = seen_other = False
    for i in range(8):
        img, regions, meta = render_page(d, 2, i)
        text = "".join(r["text"] for r in regions if r["level"] == "word")
        if meta["language"] == "en":
            seen_en = True
            assert meta.get("long_s") is True and "ſ" in text
        else:
            seen_other = True
            assert "long_s" not in meta and "ſ" not in text
    assert seen_en and seen_other


def test_vocab_v2_is_v1_plus_long_s():
    from strataocr.recognition.tokenizer import CodepointTokenizer

    v1 = CodepointTokenizer.load("configs/recognition/vocab-v1.json")
    v2 = CodepointTokenizer.load("configs/recognition/vocab-v2.json")
    assert list(v2.tokens) == [*v1.tokens, "ſ"] and v2.encode("caſe")
