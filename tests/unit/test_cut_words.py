"""Long words the detector cut in two are joined again when the word counts say so (ADR-0045)."""

from __future__ import annotations

import math
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from strataocr.core.hashing import sha256_file
from strataocr.core.io import atomic_write_json
from strataocr.pipeline.cleanup import cut_words
from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig
from strataocr.recognition.language_model import KNESER_NEY, WordLanguageModel
from strataocr.recognition.word_counts import FORMAT, WordCounts, counts_dir

GAIN = PipelineConfig().join_cut_words


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    """Counts of old books that know the words "gaberlunzie" and "గ్రంథాలయోద్యమము"."""
    root = tmp_path_factory.mktemp("artifacts")
    out = counts_dir(root, "old-v1")
    out.mkdir(parents=True)
    (out / "en.tsv").write_text("the\t500\nof\t300\nsat\t20\ngaberlunzie\t9\n", encoding="utf-8")
    (out / "te.tsv").write_text("మరియు\t500\nఆ\t300\nఈ\t300\nగ్రంథాలయోద్యమము\t9\n", encoding="utf-8")
    (out / "ta.tsv").write_text("ஒரு\t500\nகொடுத்தான்\t9\n", encoding="utf-8")
    atomic_write_json(out / "counts.json", {"format": FORMAT, "files": {
        lang: {"sha256": sha256_file(out / f"{lang}.tsv")} for lang in ("en", "te", "ta")}})
    return root


@pytest.fixture(scope="module", params=["", KNESER_NEY])
def lm(artifacts, request):
    return WordLanguageModel(0.5, WordCounts(counts_dir(artifacts, "old-v1")), request.param)


def test_the_counts_tell_a_cut_word_from_two_words(lm):
    assert lm.join_gain("gaber", "lunzie") > 10
    assert lm.join_gain("“Gaber", "lunzie,”") == pytest.approx(lm.join_gain("gaber", "lunzie"))  # marks and case
    assert lm.join_gain("the gaber", "lunzie sat") == pytest.approx(lm.join_gain("gaber", "lunzie"))
    assert lm.join_gain("గ్రంథాలయో", "ద్యమము,") > 10
    assert lm.join_gain("of", "the") < 0 and lm.join_gain("ఆ", "మరియు") < 0


def test_the_gain_is_the_log_ratio_of_the_chances(lm):
    model = lm._script_model("Latin")
    new = len(model.seen)

    def chance(word: str) -> float:
        return (model.seen[word] + new * math.exp(model.log_p(word))) / (model.running + new)

    ratio = chance("gaberlunzie") / (chance("gaber") * chance("lunzie"))
    assert lm.join_gain("gaber", "lunzie") == pytest.approx(math.log(ratio))


def test_a_very_long_unknown_word_has_a_gain_too(lm):
    model = lm._script_model("Latin")
    left, right = "xq" * 100, "qx" * 100  # e to the log of its chance is 0 as a float
    assert math.exp(model.log_p(left + right)) == 0
    share = math.log(len(model.seen) / (model.running + len(model.seen)))
    assert lm.join_gain(left, right) == pytest.approx(
        model.log_p(left + right) - model.log_p(left) - model.log_p(right) - share)


@pytest.mark.parametrize(("left", "right"), [
    ("gaber-", "lunzie"), ("gaber", "-lunzie"), ("gaber.", "lunzie"), ("gaber", "“lunzie"),  # a mark at the cut
    ("gaber", "12"), ("gaber1", "lunzie"), ("గ్రంథా", "౧౨"), ("గ్రంథా౧", "లయో"), ("gaber", "ద్యమము"),
    ("gaber", "—"), ("", "lunzie"), ("gaber", ""),
])
def test_nothing_is_said_when_letters_do_not_meet(lm, left, right):
    assert lm.join_gain(left, right) is None


def test_nothing_is_said_without_counts():
    assert WordLanguageModel(0.5).join_gain("gaber", "lunzie") is None


def test_pieces_join_one_after_the_other_and_only_when_close(lm):
    def cuts(gaps, texts=("మరియు", "గ్రంథా", "లయో", "ద్యమము", "ఆ"), script="Telugu", gain=GAIN):
        return cut_words(texts, gaps, script, lm.join_gain, gain)

    assert cuts([0, 0.3, 0.05, -0.1, 0.3]) == [2, 3]
    assert cuts([0, 0.3, 0.25, 0.25, 0.3]) == []  # spaces between words
    assert cuts([0, 0.0], ("ఆ", "మరియు")) == []  # two words printed close together
    assert cuts([0, 0.0], ("గ్రంథాలయో", "ద్యమము"), gain=1e6) == []
    assert cuts([0, 0.0], ("gaber", "lunzie"), "Latin") == []  # only scripts whose words the detector cuts
    assert cuts([], ()) == []


def test_a_third_piece_is_judged_against_the_word_joined_so_far():
    asked = []

    def gain(left: str, right: str) -> float:
        asked.append((left, right))
        return 9.0 if right != "d" else 0.0

    assert cut_words("abcde", [0] * 5, "Telugu", gain, 5.0) == [1, 2, 4]
    assert asked == [("a", "b"), ("ab", "c"), ("abc", "d"), ("d", "e")]


def _read(artifacts, words: list[tuple[str, float, float, float]], region: str | None = None, counts: str = "old-v1",
          **cfg):
    """``OCRPipeline._process_page`` on words (text, x0, x1, y0) that are 20 high."""
    found = [SimpleNamespace(polygon=np.array([[a, y], [b, y], [b, y + 20], [a, y + 20]], float), score=0.9 - i / 100)
             for i, (_, a, b, y) in enumerate(words)]
    read = [SimpleNamespace(text=t, score=0.9, char_scores=[0.95] * (len(t) - 1) + [0.8]) for t, *_ in words]
    pipe = object.__new__(OCRPipeline)
    pipe.cfg = PipelineConfig(detect_orientation=False, page_script_prior=False, noise_script_score=None,
                              skip_outside_page=False, word_counts=counts, **cfg)
    pipe._artifacts, pipe._count_lms = artifacts, {}
    pipe._lock, pipe._partner, pipe.table_model = threading.Lock(), None, None
    pipe.detector = SimpleNamespace(detect=lambda gray, **k: found)
    pipe.recognizer = SimpleNamespace(recognize=lambda crops, **k: read)
    whole = SimpleNamespace(category=region, score=0.9, box=(0, 0, 400, 200))
    pipe.layout = SimpleNamespace(predict=lambda *a, **k: [whole]) if region else None
    pipe.calibration = lambda: None
    return pipe._process_page(np.full((200, 400), 245, np.uint8), 0, None)


CUT = [("మరియు", 10, 50, 40), ("గ్రంథాలయో", 58, 120, 40), ("ద్యమము", 121, 180, 40), ("ఆ", 188, 220, 40)]


def test_the_joined_word_keeps_box_and_scores(artifacts):
    page = _read(artifacts, CUT)
    assert page.text == "మరియు గ్రంథాలయోద్యమము ఆ"
    line = page.blocks[0].lines[0]
    word = line.words[1]
    assert [w.text for w in line.words] == ["మరియు", "గ్రంథాలయోద్యమము", "ఆ"]
    xs = np.asarray(word.polygon)[:, 0]
    assert (xs.min(), xs.max()) == (58, 180)
    assert word.score == 0.9 and word.min_char_score == 0.8 and word.detection_score == 0.88 and word.script == "Telugu"
    assert line.min_token_score == 0.8  # one score per letter, or the line could not be scored


@pytest.mark.parametrize("options", [
    {"counts": ""}, {"join_cut_words": None}, {"region": "table"}, {"join_cut_words": 1000.0},
])
def test_the_words_stay_apart_without_counts_in_tables_and_when_switched_off(artifacts, options):
    assert _read(artifacts, CUT, **options).text.split() == [w[0] for w in CUT]


def test_words_do_not_join_over_a_line_end_or_a_hyphen(artifacts):
    rows = [("మరియు", 10, 50, 40), ("గ్రంథాలయో", 58, 120, 40), ("ద్యమము", 10, 70, 70), ("ఆ", 78, 120, 70)]
    assert _read(artifacts, rows).text.split() == [w[0] for w in rows]
    hyphen = [("మరియు", 10, 50, 40), ("గ్రంథాలయో-", 58, 120, 40), ("ద్యమము", 121, 180, 40)]
    assert _read(artifacts, hyphen).text == "మరియు గ్రంథాలయో- ద్యమము"


def test_the_halves_of_one_vowel_sign_become_one_letter(artifacts, lm):
    """A cut between the two parts of a Tamil o: the joined word is NFC, known to the counts, and has a score for each
    of its code points."""
    left, right = "க\u0bc6", "\u0bbeடுத்தான்"
    assert lm.join_gain(left, right) > 10
    assert len(left + right) == len("கொடுத்தான்") + 1
    page = _read(artifacts, [("ஒரு", 10, 50, 40), (left, 58, 80, 40), (right, 81, 180, 40), ("ஒரு", 188, 230, 40)])
    assert page.text == "ஒரு கொடுத்தான் ஒரு"
    line = page.blocks[0].lines[0]
    assert line.words[1].text == "கொடுத்தான்" and line.words[1].min_char_score == line.min_token_score == 0.8


def test_a_joined_word_stays_on_the_page(artifacts):
    """The box around two halves at different heights is tilted, and its corner must not leave the page."""
    page = _read(artifacts, [("గ్రంథాలయో", 0, 200, 0), ("ద్యమము", 201, 400, 6)])
    word = page.blocks[0].lines[0].words[0]
    assert word.text == "గ్రంథాలయోద్యమము"
    assert np.asarray(word.polygon).min() >= 0
