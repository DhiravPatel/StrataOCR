"""Further recognizers that read along, and the second look at uncertain words (ADR-0041)."""

from __future__ import annotations

import threading
from dataclasses import asdict, make_dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from strataocr.core.device import KEEP_BYTES
from strataocr.core.errors import Cancelled
from strataocr.pipeline.calibration import config_fingerprint
from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig, _check_config, crop_word
from strataocr.recognition import inference
from strataocr.recognition.inference import Recognizer, SecondLook
from strataocr.recognition.language_model import WordLanguageModel
from strataocr.recognition.model import TIME_STRIDE
from strataocr.recognition.tokenizer import load_tokenizer

ROOT = Path(__file__).resolve().parents[2]
TOK = load_tokenizer(ROOT / "configs/recognition/vocab-v1.json")
LM = WordLanguageModel(0.5)
FIRST, OTHER, EMPTY = 100, 200, 255  # shades: the model below knows by the first pixel which crop it sees


class _Net:
    """Says about every image of one shade what it was told: one letter, with a chance for each choice."""

    def __init__(self, said: dict[int, dict[str, float]], height: int = 48):
        self.said, self.cfg, self.calls = said, SimpleNamespace(input_height=height), []
        self.on_call = lambda: None

    def eval(self):
        return self

    def __call__(self, pixels, widths):
        shades = (pixels[:, 0, 0, 0] * 255).round().int().tolist()
        self.calls.append(shades)
        self.on_call()
        out = torch.full((pixels.shape[3] // TIME_STRIDE, len(shades), len(TOK.tokens)), 1e-6)
        out[1:, :, TOK.blank_index] = 1.0
        for b, shade in enumerate(shades):
            for letter, p in self.said.get(shade, {}).items():
                out[0, b, TOK.tokens.index(letter)] = p
            if shade not in self.said:
                out[0, b, TOK.blank_index] = 1.0
        return out.log()


def reader(first: dict[str, float], other: dict[str, float] | None = None, **k) -> Recognizer:
    net = _Net({FIRST: first} | ({OTHER: other} if other else {}), k.pop("height", 48))
    prov = SimpleNamespace(model_family="f", model_version=k.pop("version", "v"), checkpoint_sha256=k.pop("sha", "s"),
                           smoke_test=False, track="t")
    return Recognizer(net, k.pop("tok", TOK), prov, k.pop("device", "cpu"), 512)  # type: ignore[arg-type]


def image(shade: int = FIRST) -> np.ndarray:
    return np.full((48, 32), shade, np.uint8)


def read(main: Recognizer, images=None, **k) -> list[str]:
    return [r.text for r in main.recognize(images or [image()], language_model=LM, **k)]


def test_a_third_reader_has_a_say_and_the_order_of_the_others_does_not_matter():
    main, same, sure = reader({"4": 0.6, "9": 0.4}), reader({"4": 0.6, "9": 0.4}), reader({"9": 0.95, "4": 0.05})
    assert read(main) == read(main, partner=same) == read(main, partner=[same, same]) == ["4"]
    assert read(main, partner=[same, sure]) == read(main, partner=[sure, same]) == ["9"]
    alone = main.recognize([image()])[0]
    both = main.recognize([image()], language_model=LM, partner=(same, sure))[0]
    assert (both.score, both.min_char_score) == (alone.score, alone.min_char_score)  # scores stay the first reader's


def test_a_sure_word_is_only_reopened_when_any_reader_disagrees():
    asked = []
    lm = SimpleNamespace(choose=lambda text, rows, *_: asked.append(len(rows)) or text)
    sure, other = reader({"4": 0.999, "9": 0.001}), reader({"4": 0.02, "9": 0.98})
    sure.recognize([image()], language_model=lm, partner=[sure, sure])
    assert asked == []
    sure.recognize([image()], language_model=lm, partner=[sure, other])
    assert asked == [3]


def test_every_way_to_give_one_partner_reads_the_same():
    rng = np.random.default_rng(0)
    images = [np.concatenate([image(), rng.integers(0, 255, (48, 8 * i + 8), dtype=np.uint8)], 1) for i in range(9)]
    main, second = reader({"4": 0.6, "9": 0.4}), reader({"9": 0.95, "4": 0.05})
    one = main.recognize(images, 4, language_model=LM, partner=second)
    assert main.recognize(images, 4, language_model=LM, partner=[second]) == one
    assert main.recognize(images, 4, language_model=LM, partner=(second,), second_look=None, cancel=None) == one
    alone = main.recognize(images, 4, language_model=LM)
    assert alone == main.recognize(images, 4, language_model=LM, partner=[]) and alone != one


def test_the_second_look_reads_only_uncertain_words_again():
    main = reader({"4": 0.6, "9": 0.4}, {"9": 0.95, "4": 0.05})
    main.model.said[150] = {"7": 1.0}  # a sure word
    asked = []

    def crop(i):
        asked.append(i)
        return image(OTHER)

    images = [image(150), image(), image(EMPTY), image()]
    assert read(main, images) == ["7", "4", "", "4"]
    assert read(main, images, second_look=SecondLook(crop)) == ["7", "9", "", "9"]
    assert asked == [1, 3] and [s for call in main.model.calls[-1:] for s in call[:2]] == [OTHER, OTHER]
    assert read(main, images, second_look=SecondLook(crop, max_score=0.5)) == ["7", "4", "", "4"] and asked == [1, 3]
    assert read(main, images, second_look=SecondLook(crop, max_score=0.7)) == ["7", "9", "", "9"]


def test_a_page_of_many_uncertain_words_gets_its_second_look_in_parts(monkeypatch):
    """Their readings wait in memory: thousands of wide boxes would need 10 GB."""
    main, asked, before = reader({"4": 0.6, "9": 0.4}, {"9": 0.95, "4": 0.05}), [], []
    look = SecondLook(lambda i: asked.append(i) or before.append(len(main.model.calls)) or image(OTHER))
    images = [image()] * 9
    assert read(main, images, batch_size=2, second_look=look) == ["9"] * 9
    assert set(before) == {5}  # an ordinary page: once, after all its batches
    del asked[:], before[:], main.model.calls[:]
    monkeypatch.setattr(inference, "SECOND_LOOK_BYTES", 3 * 8 * len(TOK.tokens) * 4)  # three words of 8 time steps
    assert read(main, images, batch_size=2, second_look=look) == ["9"] * 9
    assert sorted(asked) == list(range(9)) and max(before.count(n) for n in before) == 4


def test_the_second_look_counts_every_reader_and_may_have_another_width():
    main, second = reader({"4": 0.6, "9": 0.4}, {"4": 0.6, "9": 0.4}), reader({"4": 0.6, "9": 0.4}, {"9": 0.99})
    wide = SecondLook(lambda i: np.full((48, 20), OTHER, np.uint8))
    assert read(main, second_look=wide) == read(main, partner=second) == ["4"]
    assert read(main, partner=second, second_look=wide) == ["9"]


def test_a_second_look_that_reads_nothing_leaves_a_reading():
    main = reader({"4": 0.6, "9": 0.4})
    assert read(main, second_look=SecondLook(lambda i: image(EMPTY))) == ["4"]


def test_cancel_stops_between_batches_and_before_the_second_look():
    images, cancel = [image() for _ in range(5)], threading.Event()
    main = reader({"4": 0.6, "9": 0.4}, {"9": 0.95, "4": 0.05})
    main.model.on_call = cancel.set
    with pytest.raises(Cancelled):
        read(main, images, batch_size=2, cancel=cancel)
    assert len(main.model.calls) == 1
    cancel.clear()
    asked = []
    look = SecondLook(lambda i: asked.append(i) or image(OTHER))
    with pytest.raises(Cancelled):
        read(main, images, batch_size=8, second_look=look, cancel=cancel)
    assert len(main.model.calls) == 2 and not any(OTHER in call for call in main.model.calls)
    cancel.clear()
    main.model.on_call = lambda: None
    assert read(main, images, batch_size=2, second_look=look, cancel=cancel) == ["9"] * 5


def test_every_partner_must_match_and_needs_the_language_model():
    main, good = reader({"4": 1.0}), reader({"4": 1.0})
    letters = SimpleNamespace(tokens=[*TOK.tokens[:-1], "?"], blank_index=0)
    for bad in (reader({"4": 1.0}, tok=letters), reader({"4": 1.0}, height=64), reader({"4": 1.0}, device="other")):
        with pytest.raises(ValueError, match="same vocabulary"):
            read(main, partner=[good, bad])
        with pytest.raises(ValueError, match="same vocabulary"):
            _pipeline(main, partners=[good, bad])
        with pytest.raises(ValueError, match="same vocabulary"):
            _pipeline(main, partner=bad, partners=[good])
    with pytest.raises(ValueError, match="partner needs"):
        main.recognize([image()], partner=[good])
    with pytest.raises(ValueError, match="second_look needs"):
        main.recognize([image()], second_look=SecondLook(lambda i: image()))


def _pipeline(main: Recognizer, config: PipelineConfig | None = None, **k) -> OCRPipeline:
    return OCRPipeline(SimpleNamespace(provenance=main.provenance), main,  # type: ignore[arg-type]
                       config=config or PipelineConfig(word_counts=""), **k)


def test_the_pipeline_names_every_partner_and_can_leave_them_out():
    a, b, c = (reader({"4": 1.0}, version=v, sha=s) for v, s in (("1", "sa"), ("2", "sb"), ("3", "sc")))
    pipe = _pipeline(a, partner=c, partner_status="stable", partners=[b])
    assert pipe.partners == (c, b) and pipe.partner is c
    assert {k: (r.version, r.status) for k, r in pipe.partner_refs.items()} == {
        "recognizer_partner": ("3", "stable"), "recognizer_partner_2": ("2", "unregistered")}
    assert pipe.detector.keep_bytes == 2 * KEEP_BYTES and not hasattr(_pipeline(a, partner=c).detector, "keep_bytes")
    result = pipe.process_pages([], source={})
    assert [k for k in result.models if "recognizer" in k] == ["recognizer", *pipe.partner_refs]
    for cfg in (replace(pipe.cfg, use_partner=False), replace(pipe.cfg, lm_weight=None)):
        off = pipe.with_config(cfg)
        assert (off.partners, off.partner_refs, off.partners_sha256) == ((), {}, None)
    assert _pipeline(a, partners=[c]).partner_refs.keys() == {"recognizer_partner"}


def test_a_profile_can_leave_out_the_third_reader():
    a, b, c = (reader({"4": 1.0}, sha=s) for s in ("sa", "sb", "sc"))
    pipe = _pipeline(a, partner=b, partners=[c])
    one = pipe.with_config(replace(pipe.cfg, max_partners=1))
    assert one.partners == (b,) and list(one.partner_refs) == ["recognizer_partner"] and one.partners_sha256 == "sb"
    assert pipe.with_config(replace(pipe.cfg, max_partners=2)).partners == pipe.partners == (b, c)
    assert config_fingerprint(one.cfg) == config_fingerprint(pipe.cfg)  # the partners are compared by their checksums
    assert _pipeline(a, one.cfg).partners == ()
    with pytest.raises(ValueError, match="max_partners"):
        _pipeline(a, replace(pipe.cfg, max_partners=0))


def test_a_result_says_what_its_profile_lacks(monkeypatch):
    from strataocr.pipeline import profiles

    a, b = reader({"4": 1.0}), reader({"4": 1.0})
    cfg = PipelineConfig(word_counts="")

    def warned(pipe: OCRPipeline) -> list[str]:
        return [w.message for w in pipe.process_pages([], source={}).warnings if w.code == "profile_incomplete"]

    monkeypatch.setattr(profiles, "PROFILES", profiles.BEFORE_RC12)
    assert warned(_pipeline(a, cfg)) == []
    monkeypatch.setattr(profiles, "PROFILES", profiles.AFTER_RC12)
    lacks = "profile balanced was read without {}; it was measured with them"
    assert warned(_pipeline(a, cfg)) == [lacks.format("1 of 1 partner recognizer(s) and word counts")]
    assert warned(_pipeline(a, cfg, partner=b)) == [lacks.format("word counts")]
    assert warned(_pipeline(a, replace(cfg, profile="fast"))) == []


def test_every_reading_of_a_page_uses_all_partners_and_can_be_cancelled():
    """The first reading, the other margins and the reading in the page's script."""
    main, same, sure = reader({"4": 0.6, "9": 0.4}), reader({"4": 0.6, "9": 0.4}), reader({"9": 0.95, "4": 0.05})
    page, corners = np.full((60, 200), FIRST, np.uint8), np.array([[0, 0], [30, 0], [30, 20], [0, 20]], float)
    boxes = [SimpleNamespace(polygon=corners + [40 * i + 5, 10], score=1.0) for i in range(3)]
    cfg = PipelineConfig(word_counts="", detect_orientation=False, rec_tta_pads=(0.1,), second_look_pad=0.3)
    cancel, asked, real = threading.Event(), [], main.recognize

    def recognize(crops, **k):
        asked.append((k["partner"], k["cancel"], k.get("second_look") is not None, k.get("allowed_scripts")))
        return real(crops, **k)

    main.recognize = recognize  # type: ignore[method-assign]
    for partners, letter in (([same, sure], "9"), ([same, same], "4")):
        pipe = _pipeline(main, cfg, partners=partners)
        pipe._detect = lambda img: boxes  # type: ignore[method-assign]
        pipe.page_script = lambda texts: asked.append(texts) or "Greek"  # type: ignore[method-assign]
        assert pipe._process_page(page, 0, cancel).text.split() == [letter] * 3
        assert asked == [(tuple(partners), cancel, True, None), (tuple(partners), cancel, False, None), [letter] * 3]
        asked.clear()
    pipe._page_script_prior([page], [SimpleNamespace(text="क")], lambda words: None, cancel)
    assert asked[1:] == [((same, same), cancel, False, frozenset({"Greek", "Latin"}))]


def test_a_detector_keeps_the_buffers_the_pipeline_allows(monkeypatch):
    from strataocr.detection import inference

    kept = []
    monkeypatch.setattr(inference, "trim_device_cache", lambda device, keep: kept.append(keep))
    a = reader({"4": 1.0})
    net = torch.nn.Identity()
    net.cfg = None  # type: ignore[assignment]
    detector = inference.Detector(net, a.provenance, "cpu")  # type: ignore[arg-type]
    detector.probability(np.zeros((4, 4), np.float32))
    OCRPipeline(detector, a, config=PipelineConfig(word_counts=""), partners=[a, a, a])
    detector.probability(np.zeros((4, 4), np.float32))
    assert kept == [KEEP_BYTES, 3 * KEEP_BYTES]


def test_a_calibration_knows_all_partners_but_not_their_order():
    a, b, c = (reader({"4": 1.0}, sha=s) for s in ("sa", "sb", "sc"))
    assert _pipeline(a).partners_sha256 is None
    assert _pipeline(a, partner=b).partners_sha256 == "sb"  # as before there could be several
    assert _pipeline(a, partners=[b, c]).partners_sha256 == _pipeline(a, partner=c, partners=[b]).partners_sha256
    assert _pipeline(a, partners=[b, c]).partners_sha256 not in ("sb", "sc")


def test_second_look_settings():
    plain = PipelineConfig()
    assert plain.second_look_pad is None and plain.second_look_max_score is None
    on = replace(plain, second_look_pad=0.3)
    prints = {config_fingerprint(c) for c in (plain, on, replace(on, second_look_max_score=0.9))}
    assert len(prints) == 3
    without = {k: v for k, v in asdict(plain).items() if not k.startswith("second_look")}
    before = make_dataclass("Before", list(without))(**without)  # the settings a stored calibration was fitted with
    assert config_fingerprint(before) == config_fingerprint(plain)
    # settings of a second look that never happens change nothing
    off = replace(plain, lm_weight=None, word_counts="")
    for same, change in ((plain, {"second_look_max_score": 0.9}), (off, {"second_look_pad": 0.3}),
                         (off, {"second_look_max_score": 0.9}),
                         (off, {"second_look_pad": 0.3, "second_look_max_score": 0.9})):
        assert config_fingerprint(replace(same, **change)) == config_fingerprint(same)
    for bad in ({"second_look_pad": -0.1}, {"second_look_pad": 2.0}, {"second_look_max_score": 0.0},
                {"second_look_max_score": 1.5}):
        with pytest.raises(ValueError, match="second_look"):
            _check_config(replace(plain, **bad))


def test_the_wider_crop_of_a_word_at_the_page_edge():
    main = reader({"4": 1.0})
    page = np.tile(np.arange(60, dtype=np.uint8), (40, 1))
    corner = np.array([[0, 0], [30, 0], [30, 20], [0, 20]], float)
    dot = np.array([[59, 39], [59, 39], [59, 39], [59, 39]], float)
    boxes = [SimpleNamespace(polygon=corner), SimpleNamespace(polygon=dot)]
    pipe = _pipeline(main, PipelineConfig(word_counts="", second_look_pad=0.3))
    look = pipe._second_look(page, boxes, [1, 0])
    assert look is not None and look.max_score is None
    crop = look.crop(1)  # the word at the corner: a third of a line above it is off the page, and repeats its edge
    assert crop.shape == (32, 30) and np.array_equal(crop[0], crop[6])
    assert np.array_equal(crop, crop_word(page, corner, 0.3, 0.0, upright=True))
    assert min(look.crop(0).shape) >= 4  # a box without a size still gives an image
    tall = [SimpleNamespace(polygon=np.array([[20, 5], [30, 5], [30, 35], [20, 35]], float))]
    best = _pipeline(main, PipelineConfig(word_counts="", second_look_pad=0.3, tall_words="best"))
    for flag, shape in ((True, (48, 10)), (False, (16, 30))):  # cut the way the reading that was kept was cut
        assert best._second_look(page, tall, [0], upright=[flag]).crop(0).shape == shape
    assert best._second_look(page, tall, [0]).crop(0).shape == (16, 30)  # the first reading is not upright yet
    assert pipe._second_look(page, tall, [0]).crop(0).shape == (48, 10)
    assert _pipeline(main)._second_look(page, boxes, [0]) is None
    off = PipelineConfig(word_counts="", second_look_pad=0.3, lm_weight=None)
    assert _pipeline(main, off)._second_look(page, boxes, [0]) is None


def test_the_pipeline_asks_for_the_second_look_of_the_right_words():
    """Also when only some words are read again for the page's script."""
    main = reader({"4": 1.0})
    asked = []

    def recognize(crops, second_look=None, allowed_scripts=None, **_):
        asked.append([second_look.crop(i).shape for i in range(len(crops))])
        texts = ["यह हिन्दी में लिखा हुआ पाठ है", "abc", "और यह दूसरी पंक्ति है"][: len(crops)]
        return [SimpleNamespace(text="क" if allowed_scripts else t, score=0.9) for t in texts]

    main.recognize = recognize  # type: ignore[method-assign]
    pipe = _pipeline(main, PipelineConfig(word_counts="", second_look_pad=0.5, page_script_min_share=0.5))
    boxes = [SimpleNamespace(polygon=np.array([[5, 5], [5 + w, 5], [5 + w, 25], [5, 25]], float)) for w in (40, 50, 60)]
    page = np.full((60, 90), 255, np.uint8)
    crops, recs, _ = pipe._read(page, boxes)
    assert asked == [[(40, 40), (40, 50), (40, 60)]] and [c.shape for c in crops] == [(26, 40), (26, 50), (26, 60)]
    pipe.page_script = lambda texts: "Bengali"  # type: ignore[method-assign]
    recs[1].text = "কখ"
    out = pipe._page_script_prior(crops, recs, lambda words: pipe._second_look(page, boxes, words))
    assert asked[1] == [(40, 40), (40, 60)] and [r.text for r in out] == ["क", "কখ", "क"]
