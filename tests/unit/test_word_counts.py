"""Word counts from real training pages in the language model (PipelineConfig.word_counts)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from strataocr.core.errors import IntegrityError, ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.pipeline.calibration import config_fingerprint
from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig, _check_config, pipeline_config_with
from strataocr.recognition.decode import _token_scripts
from strataocr.recognition.language_model import (
    _BITS,
    KN_ORDER,
    KN_WEIGHT,
    KNESER_NEY,
    WordLanguageModel,
    _CountModel,
    _KneserNeyModel,
    n_best,
)
from strataocr.recognition.tokenizer import load_tokenizer
from strataocr.recognition.word_counts import WordCounts, activate_counts, active_counts, build_word_counts, counts_dir

ROOT = Path(__file__).resolve().parents[2]
TOK = load_tokenizer(ROOT / "configs/recognition/vocab-v1.json")
SCRIPTS = _token_scripts(TOK)
MANIFEST = """
manifest_version: 1
dataset: {{id: {id}, name: Pages, version: 0.1.0, description: test pages, maintainer: StrataOCR}}
origin: {{type: public, source_description: test, source_url: https://example.org}}
license:
  spdx: CC-BY-SA-4.0
  license_url: https://creativecommons.org/licenses/by-sa/4.0/
  evidence: written for this test
  verified: {verified}
  verified_by: test
  verified_on: '2026-12-25'
  commercial_use: allowed
  redistribution: allowed
  derivatives: allowed
  model_weights_redistribution: allowed
  attribution_required: true
  attribution_text: test
privacy: {{contains_personal_data: false, consent_status: not_applicable}}
tasks: [recognition]
languages: [en, hi]
scripts: [Latin, Devanagari]
annotation: {{format: strata-pagetext-jsonl}}
split_policy: {{description: by book, isolate_by: [source_document]}}
splits:
  {split}: {{annotations: {split}.jsonl, sha256: {sha}, count: {n}}}
"""


def dataset(tmp_path: Path, name: str, split: str, pages: list[tuple[str, str, str]], verified: bool = True) -> Path:
    """``pages``: (language, scan file, text)."""
    root = tmp_path / name
    root.mkdir()
    file = root / f"{split}.jsonl"
    file.write_text("".join(
        json.dumps({"id": f"{name}-{i}", "image": f"images/{i}.jpg", "sha256": "0" * 64, "width": 10, "height": 10,
                    "language": lang, "lines": text.split("\n"), "meta": {"scan_file": scan}}) + "\n"
        for i, (lang, scan, text) in enumerate(pages)), encoding="utf-8")
    path = root / "manifest.yaml"
    path.write_text(MANIFEST.format(id=f"test-{name}", split=split, sha=sha256_file(file), n=len(pages),
                                    verified=str(verified).lower()), encoding="utf-8")
    return path


@pytest.fixture
def counts(tmp_path):
    train = dataset(tmp_path, "train", "train", [
        ("en", "Old Tale.djvu", "The gaberlunzie sat, the GABERLUNZIE slept.\nNo 12 gaberlunzie"),
        ("en", "Secret Book, vol. 2.pdf", "forbidden words"),
        ("hi", "कथा.pdf", "वह घर गया। वह आया"),
    ])
    evaluation = dataset(tmp_path, "evaluation", "test", [("en", "Secret Book, vol. 1.djvu", "forbidden")])
    out = counts_dir(tmp_path, "old-v1")
    return out, build_word_counts([train, train], [evaluation], out), train, evaluation


def test_counts_leave_out_evaluation_books_and_read_each_page_once(counts):
    out, index, _, _ = counts
    c = WordCounts(out)
    assert c.language("en") == {"gaberlunzie": 3, "the": 2, "no": 1, "sat": 1, "slept": 1}
    assert c.language("hi")["वह"] == 2 and c.language("ta") == {}
    assert index["pages_left_out"] == 1 and index["pages_with_evaluation_text"] == 0
    assert [s["pages"] for s in index["sources"]] == [2, 0]


def test_sources_fail_closed(tmp_path, counts):
    _, _, train, evaluation = counts
    with pytest.raises(ValidationFailed, match="evaluation"):
        build_word_counts([train], [], tmp_path / "x")
    unverified = dataset(tmp_path, "unverified", "train", [("en", "A.pdf", "text")], verified=False)
    with pytest.raises(ValidationFailed):
        build_word_counts([unverified], [evaluation], tmp_path / "x")
    (train.parent / "train.jsonl").write_text("{}\n")
    with pytest.raises(IntegrityError):
        build_word_counts([train], [evaluation], tmp_path / "x")
    assert not (tmp_path / "x").exists()


def test_pages_with_evaluation_text_are_not_counted_whatever_their_title(tmp_path):
    text = "a page that was printed in two different books"
    train = dataset(tmp_path, "train", "train", [("en", "Old Tale.djvu", "an ordinary page of some other old book"),
                                                 ("en", "New Title.pdf", text.replace(" two ", ", two ") + ".")])
    evaluation = dataset(tmp_path, "evaluation", "test", [("en", "Secret Book.djvu", text)])
    index = build_word_counts([train], [evaluation], tmp_path / "out")
    assert index["pages_with_evaluation_text"] == 1 and index["pages_left_out"] == 0
    assert index["sources"][0]["pages"] == 1 and "printed" not in WordCounts(tmp_path / "out").language("en")


def test_a_damaged_evaluation_set_is_refused(tmp_path):
    """Its missing rows may name the very book that has to stay out."""
    train = dataset(tmp_path, "train", "train", [("en", "Secret Book, vol. 2.pdf", "forbidden words")])
    evaluation = dataset(tmp_path, "evaluation", "test", [("en", "Other.pdf", "x"), ("en", "Secret Book.pdf", "y")])
    file = evaluation.parent / "test.jsonl"
    file.write_text(file.read_text("utf-8").split("\n")[0] + "\n", "utf-8")
    with pytest.raises(IntegrityError, match="test annotations"):
        build_word_counts([train], [evaluation], tmp_path / "x")
    assert not (tmp_path / "x").exists()


def test_counts_that_change_after_the_start_are_refused(counts):
    c = WordCounts(counts[0])
    (counts[0] / "en.tsv").write_text("evil\t999\n", encoding="utf-8")
    with pytest.raises(IntegrityError, match="en.tsv"):  # a language is read when its first page comes in
        c.language("en")
    assert c.language("hi")["वह"] == 2


def test_changed_or_missing_counts_are_refused(tmp_path, counts):
    out, *_ = counts
    for name in ("../old-v1", "a/b", "", "Old", "active"):
        with pytest.raises(ValidationFailed):
            counts_dir(tmp_path, name)
    with pytest.raises(IntegrityError):
        WordCounts(tmp_path / "word-counts" / "none")
    (out / "en.tsv").write_text("the\t1000000\n", encoding="utf-8")
    with pytest.raises(IntegrityError, match="en.tsv"):
        WordCounts(out)


def rows(steps: list[dict[str, float]]) -> torch.Tensor:
    """One time step per dict of token -> probability, with a blank step after each."""
    out = []
    for step in steps:
        p = torch.full((len(TOK.tokens),), 1e-6)
        for token, prob in step.items():
            p[TOK.tokens.index(token)] = prob
        blank = torch.full((len(TOK.tokens),), 1e-6)
        blank[TOK.blank_index] = 1.0
        out += [p.log(), blank.log()]
    return torch.stack(out)


def choose(lm: WordLanguageModel, text: str, steps: list[dict[str, float]]) -> str:
    return lm.choose(text, [rows(steps)], TOK.tokens, SCRIPTS, TOK.blank_index)


@pytest.mark.parametrize("letters", ["", KNESER_NEY])
def test_a_word_known_only_from_the_pages_wins_a_near_tie(counts, letters):
    near = [{c: 1.0} for c in "gaber"] + [{"i": 0.6, "l": 0.4}] + [{c: 1.0} for c in "unzie"]
    assert choose(WordLanguageModel(0.5), "gaberiunzie", near) == "gaberiunzie"
    lm = WordLanguageModel(0.5, WordCounts(counts[0]), letters)
    assert choose(lm, "gaberiunzie", near) == "gaberlunzie"
    clear = [{c: 1.0} for c in "gaber"] + [{"i": 0.9999999, "l": 1e-7}] + [{c: 1.0} for c in "unzie"]
    assert choose(lm, "gaberiunzie", clear) == "gaberiunzie"  # clear evidence stays
    assert choose(lm, "10", [{"1": 0.5, "l": 0.5}, {"0": 0.5, "o": 0.5}]) == "10"
    assert choose(lm, "aक", [{"a": 0.6, "e": 0.4}, {"क": 0.6, "फ": 0.4}]) == "aक"


@pytest.mark.parametrize("kind", [_CountModel, _KneserNeyModel])
def test_the_guided_search_keeps_scores_and_finds_words_the_plain_one_drops(counts, kind):
    model = kind(("en",), WordCounts(counts[0]))
    word = "gaberlunzie"
    steps = [{c: 0.3, **{x: 0.35 for x in "qx"}} for c in word]
    row, allowed = rows(steps), [s in ("blank", "Common", "Inherited", "Latin") for s in SCRIPTS]
    ids = tuple(TOK.tokens.index(c) for c in word)
    plain = dict(n_best(row, allowed, TOK.blank_index))
    guided = dict(n_best(row, allowed, TOK.blank_index, tokens=TOK.tokens, guide=model))
    assert ids not in plain and ids in guided
    assert guided[ids] == pytest.approx(len(word) * math.log(0.3), abs=0.01)  # the picture's score, without the guide


@pytest.mark.parametrize("kind", [_CountModel, _KneserNeyModel])
def test_word_chances_are_a_distribution_over_seen_and_unseen_words(counts, kind):
    model = kind(("en",), WordCounts(counts[0]))
    score = lambda w: (model.bonus(w, 0.5) - 2.0 * (len(w) + 1)) / model.weight  # noqa: E731
    assert score("the") > score("gaberlunzie") > score("gaberlunzix")
    assert sum(math.exp(score(w)) for w in list(model.seen)[:3000]) < 1.0
    new = len(model.seen)
    chance = (model.seen["the"] + new * math.exp(model.log_p("the"))) / (model.running + new)
    assert score("the") == pytest.approx(math.log(chance))


def test_kneser_ney_counts_what_comes_before():
    assert KN_ORDER * _BITS < 64  # a packed letter sequence fits in one number

    class Tiny(_KneserNeyModel):
        _listed = staticmethod(lambda lang: ["aaan", "baan", "caan", "cos", "tos", "dos", "eos", "p"])

    class Pages:
        def __init__(self, times: int):
            self.language = lambda lang: {"cos": times}

    model, once = Tiny(("en",), Pages(1000)), Tiny(("en",), Pages(1))  # type: ignore[arg-type]
    # "n" ends three words but only ever follows "a"; "o" follows four letters. How often "cos" occurs says nothing.
    assert model._p("zzzzz", "o") > 5 * model._p("zzzzz", "n") > 0
    assert model.log_p("cos") == once.log_p("cos")
    alphabet = "abcdenopst$" + "".join(chr(0x4E00 + n) for n in range(109))  # with letters never seen: 1 / UNSEEN
    for history in ("^^^^^", "^^^co", "aaaaa", "zzzzz"):
        assert sum(model._p(history, c) for c in alphabet) == pytest.approx(1.0)
    assert model._p("^^^co", "s") > model._p("^^^co", "n") > 0
    # the search adds up the same chances as the choice
    after, total = model.start, 0.0
    for c in "cap":
        more, after = model.step(after, c)
        total += more
    end = KN_WEIGHT * math.log(model._p(after, "$"))
    assert total + end == pytest.approx(KN_WEIGHT * model.log_p("cap") + 2.0 * 3)


def test_the_active_set_is_used_by_default_and_checked(tmp_path, counts):
    pipe = OCRPipeline.__new__(OCRPipeline)
    pipe._artifacts = tmp_path
    assert active_counts(tmp_path) == "" and pipe._with_counts(PipelineConfig()).word_counts == ""
    with pytest.raises(IntegrityError):
        activate_counts(tmp_path, "none")
    assert activate_counts(tmp_path, "old-v1")["name"] == "old-v1" == active_counts(tmp_path)
    assert pipe._with_counts(PipelineConfig()).word_counts == "old-v1"
    assert pipe._with_counts(PipelineConfig(word_counts="")).word_counts == ""
    assert pipe._with_counts(PipelineConfig(lm_weight=None)).word_counts == ""
    index = counts[0] / "counts.json"
    index.write_text(index.read_text() + " ", encoding="utf-8")
    with pytest.raises(IntegrityError, match="do not match"):
        active_counts(tmp_path)
    (tmp_path / "word-counts/active.json").write_text('{"name": "../x", "index_sha256": ""}', encoding="utf-8")
    with pytest.raises(IntegrityError):
        active_counts(tmp_path)
    activate_counts(tmp_path, None)
    assert active_counts(tmp_path) == ""


def test_the_result_names_the_set_in_use(tmp_path, counts):
    pipe = OCRPipeline.__new__(OCRPipeline)
    pipe._artifacts, pipe._count_lms = tmp_path, {}
    pipe.cfg = PipelineConfig(word_counts="old-v1")
    ref = pipe.word_counts_ref
    assert ref is not None and (ref.name, ref.sha256) == ("old-v1", sha256_file(counts[0] / "counts.json"))
    for off in (PipelineConfig(word_counts=""), PipelineConfig(word_counts="", lm_weight=None)):
        pipe.cfg = off
        assert pipe.word_counts_ref is None


def test_the_setting_counts_for_the_calibration():
    cfg = PipelineConfig()
    assert cfg.word_counts == "active"  # nothing is used until a set is activated
    assert config_fingerprint(cfg) == config_fingerprint(PipelineConfig(word_counts=""))
    on = pipeline_config_with({"word_counts": "old-v1"})
    assert config_fingerprint(on) != config_fingerprint(cfg)
    assert config_fingerprint(on) != config_fingerprint(pipeline_config_with({"word_counts": "old-v2"}))
    with pytest.raises(ValueError, match="lm_weight"):
        _check_config(pipeline_config_with({"word_counts": "old-v1", "lm_weight": None}))


def test_the_letter_model_is_a_setting_that_only_matters_with_counts(tmp_path, counts):
    assert PipelineConfig().lm_letters == KNESER_NEY
    assert config_fingerprint(PipelineConfig()) == config_fingerprint(PipelineConfig(lm_letters=""))
    on, before = (pipeline_config_with({"word_counts": "old-v1", "lm_letters": x}) for x in (KNESER_NEY, ""))
    assert config_fingerprint(on) != config_fingerprint(before)
    with pytest.raises(ValueError, match="lm_letters"):
        _check_config(pipeline_config_with({"lm_letters": "best"}))
    with pytest.raises(ValueError, match="letter model"):
        WordLanguageModel(0.5, None, "best")
    pipe = OCRPipeline.__new__(OCRPipeline)
    pipe._artifacts, pipe._count_lms = tmp_path, {}
    for cfg, kind in ((on, _KneserNeyModel), (before, _CountModel), (on, _KneserNeyModel)):
        pipe.cfg = cfg
        assert type(pipe._lm()._script_model("Latin")) is kind
    assert len(pipe._count_lms) == 2
