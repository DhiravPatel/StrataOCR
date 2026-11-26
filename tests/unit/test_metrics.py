import pytest

from strataocr.evaluation.metrics import RecognitionMetrics, evaluate_pairs, levenshtein


@pytest.mark.parametrize(
    "a,b,d",
    [("", "", 0), ("abc", "", 3), ("", "ab", 2), ("kitten", "sitting", 3), ("abc", "abc", 0), ("abc", "acb", 2)],
)
def test_levenshtein(a, b, d):
    assert levenshtein(a, b) == d
    assert levenshtein(list(a), list(b)) == d


def test_corpus_level_cer_wer():
    r = evaluate_pairs([("hello world", "hello word", "en"), ("abc", "abc", "en")])["strict"]["overall"]
    assert r["cer"] == pytest.approx(1 / 14, abs=1e-6)
    assert r["wer"] == pytest.approx(1 / 3, abs=1e-6)
    assert r["exact_line_accuracy"] == 0.5


def test_grapheme_vs_codepoint():
    # One wrong vowel sign: 1 code-point edit, 1 grapheme edit, but grapheme count < code points.
    m = RecognitionMetrics()
    m.add("किताब", "कताब", "hi")
    o = m.result()["overall"]
    assert o["char_errors"] == 1 and o["chars"] == 5
    assert o["grapheme_errors"] == 1 and o["graphemes"] == 3


def test_per_language_and_script():
    r = evaluate_pairs([("नमस्ते", "नमस्ते", "hi"), ("abc", "abd", "en")])["strict"]
    assert r["by_language"]["hi"]["cer"] == 0
    assert r["by_language"]["en"]["cer"] == pytest.approx(1 / 3, abs=1e-6)
    assert set(r["by_script"]) == {"Devanagari", "Latin"}


def test_normalized_mode_collapses_whitespace():
    r = evaluate_pairs([("a b", " a  b ", None)])
    assert r["strict"]["overall"]["cer"] > 0
    assert r["normalized"]["overall"]["cer"] == 0


def test_empty_reference():
    r = evaluate_pairs([("", "x", None)])["strict"]["overall"]
    assert r["cer"] is None and r["char_errors"] == 1
