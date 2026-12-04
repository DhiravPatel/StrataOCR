import unicodedata

import pytest

from strataocr.core.unicode import (
    LANGUAGE_SCRIPTS,
    char_script,
    dominant_script,
    graphemes,
    normalize,
    script_histogram,
    validate_label,
)

SAMPLES = {
    "Latin": "Invoice",
    "Devanagari": "नमस्ते",
    "Gujarati": "ગુજરાત",
    "Bengali": "বাংলা",
    "Tamil": "தமிழ்",
    "Telugu": "తెలుగు",
    "Kannada": "ಕನ್ನಡ",
    "Malayalam": "മലയാളം",
    "Gurmukhi": "ਪੰਜਾਬ",
}


@pytest.mark.parametrize("script,text", SAMPLES.items())
def test_dominant_script(script, text):
    assert dominant_script(text) == script


def test_common_and_inherited():
    assert char_script("1") == "Common"
    assert char_script(" ") == "Common"
    assert char_script("।") == "Common"  # danda shared across scripts
    assert char_script("‍") == "Inherited"
    assert char_script("́") == "Inherited"


def test_mixed_script_histogram():
    h = script_histogram("Total राशि 100")
    assert set(h) == {"Latin", "Devanagari"}


def test_graphemes_keep_marks_with_base():
    assert graphemes("कि") == ["कि"]
    assert graphemes("é") == ["é"]
    # Every grapheme of an Indic word starts with a non-mark.
    for text in SAMPLES.values():
        for g in graphemes(text):
            assert not unicodedata.category(g[0]).startswith("M")
        assert "".join(graphemes(text)) == text


def test_normalization_nukta():
    decomposed = "क़"  # KA + NUKTA
    precomposed = "क़"  # QA (composition-excluded)
    assert normalize(precomposed) == decomposed
    assert normalize(decomposed) == decomposed


@pytest.mark.parametrize(
    "text,code",
    [
        ("", "empty"),
        (" lead", "edge_whitespace"),
        ("a  b", "double_space"),
        ("a\u0000b", "control"),
        ("a", "private_use"),
        ("िक", "leading_mark"),
        ("é", "not_nfc"),
        ("a​b", "format_char"),
    ],
)
def test_validate_label_rejects(text, code):
    assert code in {i.code for i in validate_label(text)}


def test_validate_label_accepts_zwj_zwnj_and_scripts():
    assert validate_label("क्‍ष") == []
    assert validate_label("Total राशि ₹100।") == []
    assert {i.code for i in validate_label("abc", allowed_scripts={"Devanagari"})} == {"script_not_allowed"}


def test_language_table():
    assert LANGUAGE_SCRIPTS["mr"] == LANGUAGE_SCRIPTS["hi"] == "Devanagari"
    assert LANGUAGE_SCRIPTS["pa"] == "Gurmukhi"
    assert len(LANGUAGE_SCRIPTS) == 10


def test_script_share():
    from strataocr.core.unicode import script_share

    assert script_share("नमस्ते 2026") == 1.0
    assert script_share("नमस्ते hello") == round(6 / 11, 4)  # 6 Devanagari, 5 Latin code points
    assert script_share("2026 !") is None

