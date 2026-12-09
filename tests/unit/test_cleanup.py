"""Word clean-up from line and page context (ADR-0037)."""

from __future__ import annotations

import pytest

from strataocr.pipeline.cleanup import clean_word, noise_words


@pytest.mark.parametrize(("text", "script", "want"), [
    ("l", "Devanagari", "।"), ("I", "Bengali", "।"), ("|", "Gurmukhi", "।"), ("ll", "Gurmukhi", "॥"),
    ("।।", "Devanagari", "॥"), ("हैl", "Devanagari", "है।"), ("ਕਾਰll", "Gurmukhi", "ਕਾਰ॥"), ("हैI”", "Devanagari", "है।”"),
    ("II", "Devanagari", "II"), ("Il", "Devanagari", "Il"), ("all", "Devanagari", "all"), ("l", "Tamil", "l"),
    ("l", None, "l"), ("I", "Latin", "I"), ("।", "Latin", "I"), ("।", "Devanagari", "।"),
    ("છેાડ", "Gujarati", "છોડ"), ("જાેઈ", "Gujarati", "જોઈ"), ("कोई", "Devanagari", "कोई"),
])
def test_clean_word(text, script, want):
    got, scores = clean_word(text, [0.9] * len(text), script)
    assert got == want and len(scores) == len(want)


def test_a_merged_code_point_gets_the_lower_score():
    assert clean_word("છેાડ", [0.9, 0.4, 0.8, 0.7], "Gujarati") == ("છોડ", [0.9, 0.4, 0.7])


GURMUKHI = [("ਅਸੰਖ ਭਗਤ ਗੁਣ ਗਿਆਨ ਵੀਚਾਰ ਅਸੰਖ ਸਤੀ ਅਸੰਖ ਦਾਤਾਰ", 0.9)]


def test_low_scoring_words_in_a_foreign_script_are_noise():
    page = [*GURMUKHI, ("శ్తథ", 0.3), ("క", 0.7), ("ਕਰ", 0.2), ("abc", 0.2), ("12", 0.1)]
    assert noise_words(page, 0.6, 20) == {1}  # not a sure word, the page's own script, Latin or a number


def test_a_real_second_language_is_kept():
    assert noise_words([*GURMUKHI, ("नमस्ते दुनिया", 0.9), ("भारत", 0.3)], 0.6, 20) == set()


def test_a_page_with_little_sure_text_is_not_judged():
    assert noise_words([("ਕਰ", 0.9), ("శ్తథ", 0.3)], 0.6, 20) == set()
