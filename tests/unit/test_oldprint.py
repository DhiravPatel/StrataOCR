"""T-103: old print (synthetic/oldprint.py) is opt-in, keeps labels honest and leaves earlier datasets unchanged."""

from __future__ import annotations

import numpy as np
import pytest

from strataocr.core.aksara import category
from strataocr.synthetic.crops import CropsConfig, _page_config
from strataocr.synthetic.oldprint import old_drawing, old_spelling
from strataocr.synthetic.pages import PagesConfig, config_dict, render_page

ARASUNNA, DOT_REPH = "ఁ", "ൎ"


def test_old_drawing_changes_only_hindi_and_gujarati_letter_forms():
    assert old_drawing("और आकाश अनुराग ओस इस", "hi") == "ग्रौर ग्राकाश ग्रनुराग ग्रोस इस"
    assert old_drawing("હતો ચૌદ કે", "gu") == "હતેા ચૈાદ કે"
    for lang in ("mr", "en", "te", "ml"):
        assert old_drawing("और હતો", lang) == "और હતો"  # Marathi books use the modern a


@pytest.mark.parametrize(("word", "expected"), [
    ("കർമ്മം", "കൎമ്മം"),  # dot reph before a consonant
    ("കൺ", "കൺ"),  # other chillus unchanged
    ("അവർ", "അവർ"),  # a final chillu has no consonant after it
    ("വർഷം,", "വൎഷം,"),
])
def test_malayalam_dot_reph(word, expected):
    assert old_spelling(word, "ml", np.random.default_rng(0)) == expected


def test_malayalam_u_endings_keep_trailing_punctuation():
    seen = {old_spelling("നമുക്ക്.", "ml", np.random.default_rng(i)) for i in range(40)}
    assert seen == {"നമുക്കു.", "നമുക്കു്."}
    assert old_spelling("അവൻ", "ml", np.random.default_rng(0)) == "അവൻ"  # no virama ending


def test_telugu_arasunna_follows_a_vowel_and_precedes_a_consonant_or_the_end():
    rng = np.random.default_rng(1)
    out = [old_spelling("వాడు,", "te", rng) for _ in range(400)]
    changed = [w for w in out if w != "వాడు,"]
    assert 0.2 < len(changed) / len(out) < 0.4
    assert set(changed) == {"వాఁడు,", "వాడుఁ,"}  # before the comma at the end, never after it
    assert all(w.count(ARASUNNA) <= 1 for w in out)
    assert old_spelling("అందు", "te", np.random.default_rng(0)).count(ARASUNNA) <= 1
    assert old_spelling("123", "te", np.random.default_rng(0)) == "123"
    assert old_spelling("और", "hi", np.random.default_rng(0)) == "और"  # Hindi: drawing only


def _pages(**extra) -> dict:
    base = {"seed": 31, "dataset": {"id": "op", "name": "t", "description": "t"}, "output_dir": "unused",
            "languages": {"hi": 1, "gu": 1, "te": 1, "ml": 1, "mr": 1}, "splits": {"train": 1},
            "layouts": {"paragraphs": 1}, "mix_prob": 0.0, "text": "v3"}
    return config_dict(PagesConfig.model_validate({**base, **extra}))


def test_old_print_is_opt_in_recorded_and_does_not_touch_other_pages():
    off = _pages()
    assert "old_print" not in off
    on = _pages(old_print=1.0)
    langs = set()
    for i in range(10):
        img0, r0, m0 = render_page(off, 2, i)
        img1, r1, m1 = render_page(on, 2, i)
        langs.add(m1["language"])
        assert "old_print" not in m0
        if m1["language"] == "mr":  # not an old-print language: byte-identical
            assert "old_print" not in m1 and np.array_equal(img0, img1) and r0 == r1
            continue
        assert m1["old_print"] is True
        text1 = "".join(r["text"] for r in r1 if r["level"] == "word")
        if m1["language"] in ("hi", "gu"):  # drawing only: the same words and labels, other ink
            assert r0[0]["text"] == r1[0]["text"] and not np.array_equal(img0, img1)
            assert "ग्र" + "ौ" not in text1 and "ેા" not in text1  # labels keep the standard spelling
        img2, r2, _ = render_page(on, 2, i)
        assert np.array_equal(img1, img2) and r1 == r2  # reproducible
    assert {"hi", "gu", "mr"} <= langs


def test_old_print_spellings_appear_in_labels():
    on = _pages(old_print=1.0, languages={"te": 1, "ml": 1})
    text = {"te": "", "ml": ""}
    for i in range(6):
        _, regions, meta = render_page(on, 2, i)
        text[meta["language"]] += " " + " ".join(r["text"] for r in regions if r["level"] == "word")
    assert ARASUNNA in text["te"]
    words = [w.rstrip(".,;:!?\"'”’)-—–") for w in text["ml"].split()]
    assert words and not [w for w in words for i in range(len(w) - 1)
                          if w[i] == "ർ" and category(w[i + 1]) == "Consonant"]  # all dot reph
    # no modern ending consonant + virama (the old endings are u and u + virama)
    assert not [w for w in words if len(w) > 1 and w[-1] == "\u0d4d" and category(w[-2]) == "Consonant"]
    assert any(w.endswith(("ു", "ു്")) for w in words)


def test_old_print_passes_through_crops_and_is_validated():
    base = {"seed": 9, "dataset": {"id": "c", "name": "c", "description": "c"}, "languages": {"te": 1},
            "pages": {"train": 1}, "output_dir": "x"}
    assert "old_print" not in _page_config(CropsConfig.model_validate(base))
    assert _page_config(CropsConfig.model_validate({**base, "old_print": 0.3}))["old_print"] == 0.3
    with pytest.raises(ValueError):
        CropsConfig.model_validate({**base, "old_print": 1.5})
