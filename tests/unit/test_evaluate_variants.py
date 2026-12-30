"""Several variants evaluated at once give what each gives on its own, with fewer model calls (ADR-0052)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from strataocr.core import env
from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.data.wikisource import ImportReport, write_dataset
from strataocr.detection.postprocess import DetectedBox
from strataocr.evaluation import pagetext_eval
from strataocr.evaluation.page_memory import PageMemory
from strataocr.evaluation.pagetext_eval import Variant, evaluate_pages, evaluate_variants, read_variants
from strataocr.pipeline import ocr
from strataocr.pipeline.ocr import OCRPipeline
from strataocr.pipeline.schema import WordCountsRef
from strataocr.recognition.decode import _token_scripts
from strataocr.recognition.inference import Recognizer
from strataocr.recognition.language_model import WordLanguageModel
from strataocr.recognition.model import TIME_STRIDE
from strataocr.recognition.tokenizer import load_tokenizer

ROOT = Path(__file__).resolve().parents[2]
TOK = load_tokenizer(ROOT / "configs/recognition/vocab-v1.json")
WORDS = [(x, y, x + w, y + 24) for y in range(20, 380, 40) for x, w in ((20, 30), (70, 60), (150, 100))]
VARIANTS = [Variant("base", options={"word_counts": ""}),
            Variant("other", recognizer="b", options={"word_counts": ""}),
            Variant("three", recognizer="b", partners=["p", "a"],
                    options={"word_counts": "", "second_look_pad": 0.3, "second_look_max_score": 0.9}),
            Variant("dark", options={"word_counts": "", "dark_ground_area": 0.001})]


class _Net(torch.nn.Module):
    """Reads a digit from the shade of a word. How sure it is depends on all pixels of the batch: a reading from
    another batch would be another reading."""

    def __init__(self, seed: int):
        super().__init__()
        self.seed, self.calls, self.cfg = seed, 0, SimpleNamespace(input_height=48)

    def forward(self, pixels, widths):
        self.calls += 1
        out = torch.full((pixels.shape[3] // TIME_STRIDE, len(pixels), len(TOK.tokens)), 1e-6)
        out[1:, :, TOK.blank_index] = 1.0
        luck = float(pixels.sum()) * (self.seed + 1) % 1
        for b, shade in enumerate((pixels[:, 0, 24, 14] * 255).round().int().tolist()):
            digit = shade // 20
            sure = 0.3 + 0.69 * ((luck + 0.37 * shade * (self.seed + 1)) % 1)
            out[0, b, TOK.tokens.index(str(digit % 10))] = sure
            out[0, b, TOK.tokens.index(str((digit + 1) % 10))] = 0.999 - sure
        return out.log()


class _Detector:
    def __init__(self):
        self.provenance, self.calls, self.stop_at = _provenance("detector"), 0, None

    def detect(self, gray, **options):
        self.calls += 1
        if self.calls == self.stop_at:
            raise KeyboardInterrupt
        turned = gray.shape[1] > gray.shape[0]
        return [DetectedBox(np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float), 0.9)
                for x0, y0, x1, y1 in WORDS[: 9 if turned else None]]


def _provenance(name: str) -> SimpleNamespace:
    return SimpleNamespace(model_family="f", model_version=name, checkpoint_sha256=name, smoke_test=False, track="t")


class _Models:
    """Stands in for the registry: models called a, b and p (partner)."""

    def __init__(self):
        self.detector, self.table = _Detector(), None
        self.readers = {name: Recognizer(_Net(n), TOK, _provenance(name), "cpu", 512) for n, name in enumerate("abp")}

    def load(self, artifacts, *, recognizer_ref, partner_ref, config, beside, **_):
        partners = [self.readers[p] for p in partner_ref or ["p"]]
        return OCRPipeline(self.detector, self.readers[recognizer_ref or "a"], partners=partners, config=config,
                           table_model=self.table, artifacts=artifacts)

    @property
    def calls(self) -> int:
        return self.detector.calls + sum(r.model.calls for r in self.readers.values())


@pytest.fixture()
def models(monkeypatch):
    """A function that puts new models into the registry, without a memory around them."""
    monkeypatch.setattr(env, "git_commit", lambda: "c0de")  # on a busy machine git takes too long and gives "unknown"

    def new() -> _Models:
        fresh = _Models()
        monkeypatch.setattr(OCRPipeline, "from_registry", fresh.load)
        return fresh

    return new


@pytest.fixture()
def dataset(tmp_path) -> Path:
    rows = []
    for n in range(3):
        rng = np.random.default_rng(n)
        page, digits = np.full((400, 300), 250, np.uint8), rng.integers(0, 10, len(WORDS))
        for (x0, y0, x1, y1), d in zip(WORDS, digits, strict=True):
            page[y0:y1, x0:x1] = 20 * d + 5
        image = tmp_path / f"set/images/p{n}.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(page).save(image)
        rows.append({"id": f"p{n}", "image": f"images/p{n}.png", "sha256": sha256_file(image), "width": 300,
                     "height": 400, "language": "en", "lines": [" ".join(map(str, digits))],
                     "meta": {"cluster": f"en:{n}", "scan_license": "public domain"}})
    return write_dataset(tmp_path / "set", {"validation": rows}, [ImportReport("en")], "strata-real-unit", "0.1.0")


def _together(tmp_path: Path, dataset: Path, variants=VARIANTS, **options) -> list[dict]:
    return evaluate_variants(dataset, "validation", variants, artifacts=tmp_path / "together", device="cpu",
                             out_dir=tmp_path / "together", **options)


def _alone(tmp_path: Path, dataset: Path, v: Variant, **options) -> dict:
    return evaluate_pages(dataset, "validation", artifacts=tmp_path / "alone", device="cpu", label=v.label,
                          out_dir=tmp_path / "alone", recognizer_ref=v.recognizer, partner_ref=v.partners,
                          pipeline_options=v.options, **options)


def _files(folder: Path) -> dict[str, object]:
    """Reports and page texts without their times."""
    out: dict[str, object] = {}
    for f in sorted(folder.rglob("strata-real-unit*")):
        if f.suffix == ".json":
            out[f.name] = _timeless(json.loads(f.read_text("utf-8")))
        else:
            header, *rows = gzip.decompress(f.read_bytes()).decode("utf-8").splitlines()
            head = json.loads(header)
            out[f.name] = head | {"report": _timeless(head["report"])}, rows
    return out


def _timeless(report: dict) -> dict:
    return {k: v for k, v in report.items() if k not in ("created_at", "performance")}


@pytest.mark.parametrize("options", [{}, {"rotate_deg": 5.0}, {"max_pages": 2}])
def test_every_variant_gives_what_it_gives_alone(tmp_path, dataset, models, options):
    calls = 0
    for v in VARIANTS:
        own = models()
        _alone(tmp_path, dataset, v, **options)
        calls += own.calls
    shared = models()
    reports = _together(tmp_path, dataset, **options)
    alone, together = _files(tmp_path / "alone"), _files(tmp_path / "together")
    assert len(alone) == 2 * len(VARIANTS) and together == alone
    assert shared.calls < 0.6 * calls and {r["evaluator_git_commit"] for r in reports} == {"c0de"}
    assert len({json.dumps(r["per_page"]) for r in reports}) == 3  # "dark" finds nothing dark, the others differ
    assert reports[1]["performance"] == {
        "seconds_per_page_p50": None, "total_seconds": None, "shared_with": ["base", "three", "dark"],
        "note": "not measured: --variants shares model results between variants"}


def test_variants_that_differ_in_one_setting_do_not_get_the_results_of_each_other(tmp_path, dataset, models):
    base = {"word_counts": "", "second_look_pad": 0.3}
    others: list[dict] = [{}, {"crop_pad": 0.2}, {"crop_pad_x": 0.1}, {"second_look_pad": 0.2}, {"rec_batch_size": 4},
                          {"second_look_max_score": 0.6}, {"use_partner": False}, {"lm_weight": 0.8}]
    variants = [Variant(f"v{n}", options=base | other) for n, other in enumerate(others)]
    for v in variants:
        models()
        _alone(tmp_path, dataset, v)
    models()
    reports = _together(tmp_path, dataset, variants)
    assert _files(tmp_path / "together") == _files(tmp_path / "alone")
    assert len({json.dumps(r["per_page"]) for r in reports}) > 4  # most settings do change what is read


def test_a_stopped_evaluation_goes_on_at_the_page_it_was_at(tmp_path, dataset, models):
    models()
    _together(tmp_path, dataset)
    want = _files(tmp_path / "together")
    (tmp_path / "together").rename(tmp_path / "whole")

    first = models()
    first.detector.stop_at = 6  # it looks at every page in four directions: in the middle of the second page
    with pytest.raises(KeyboardInterrupt):
        _together(tmp_path, dataset)
    parts = sorted((tmp_path / "together/page-texts").glob("*.part.jsonl"))
    assert [len(p.read_text("utf-8").splitlines()) for p in parts] == [2] * 4  # what they are, and page one
    with parts[0].open("ab") as fh:  # the machine stopped while a page was written, in the middle of a letter
        fh.write('{"id": "p1", "text": "\u0915'.encode()[:-1])

    again = models()
    _together(tmp_path, dataset)
    assert _files(tmp_path / "together") == want and not list(tmp_path.rglob("*.part.jsonl"))
    whole = models()
    evaluate_variants(dataset, "validation", VARIANTS, artifacts=tmp_path / "x", device="cpu", out_dir=tmp_path / "x")
    assert whole.detector.calls == 12 and again.detector.calls == 8


def test_pages_read_with_other_code_are_read_again(tmp_path, dataset, models, monkeypatch):
    for code, calls in (("old", 6), ("new", 6), ("new", 2)):  # the third time page one is there
        monkeypatch.setattr(pagetext_eval, "_code_sha256", lambda code=code: code)
        now = models()
        now.detector.stop_at = calls
        with pytest.raises(KeyboardInterrupt):
            _together(tmp_path, dataset)
        rows = [p.read_text("utf-8").splitlines() for p in (tmp_path / "together/page-texts").glob("*.part.jsonl")]
        assert {json.loads(r[0])["code"] for r in rows} == {code} and {len(r) for r in rows} == {2}


def test_failed_pages_and_pages_of_other_models_are_read_again(tmp_path, dataset, models):
    """The report does not name the table model, and a page that failed says nothing about the next try."""
    def stop(calls: int, table: str = "one", broken: bool = False) -> list[list[str]]:
        now = models()
        now.detector.stop_at, now.table = calls, SimpleNamespace(provenance=_provenance(table))
        if broken:
            now.readers["b"].max_width = None  # every page fails with this recognizer
        with pytest.raises(KeyboardInterrupt):
            _together(tmp_path, dataset, VARIANTS[:2])
        parts = sorted((tmp_path / "together/page-texts").glob("*.part.jsonl"))
        return [[json.loads(x)["page_error"] for x in p.read_text("utf-8").splitlines()[1:]] for p in parts]

    assert stop(6, broken=True) == [[None], ["page_failed"]]
    assert stop(1) == [[None], []]  # stopped while the page that failed was read again
    assert stop(1, table="two") == [[], []]


def test_a_file_left_behind_after_the_report_was_written_goes_away(tmp_path, dataset, models):
    models()
    _together(tmp_path, dataset)
    part = tmp_path / "together/page-texts/strata-real-unit-0.1.0-validation-dark.part.jsonl"
    part.write_text("{}\n")
    _together(tmp_path, dataset)
    assert not part.exists()


def test_the_same_model_under_another_name_or_status_is_no_other_model(tmp_path, dataset, models):
    now = models()
    first = _together(tmp_path, dataset, VARIANTS[:1])
    now.readers["the same"] = now.readers["a"]
    now.detector.calls = 0
    assert _together(tmp_path, dataset, [Variant("base", recognizer="the same", options=VARIANTS[0].options)]) \
        == json.loads(json.dumps(first)) and now.detector.calls == 0
    file = tmp_path / "together/strata-real-unit-0.1.0-validation-base.json"
    file.write_text(file.read_text("utf-8").replace('"status": "unregistered"', '"status": "stable"'), "utf-8")
    _together(tmp_path, dataset, VARIANTS[:1])
    assert now.detector.calls == 0


def test_one_variant_is_read_without_the_memory(tmp_path, dataset, models, monkeypatch, capsys):
    """run-judge.sh reads variants one by one when gpu-check.sh does not trust the memory."""
    monkeypatch.setattr(PageMemory, "join", lambda *_: pytest.fail("a memory for one variant"))
    own = models()
    _alone(tmp_path, dataset, VARIANTS[2])
    single = models()
    _together(tmp_path, dataset, [VARIANTS[2]])
    assert _files(tmp_path / "together") == _files(tmp_path / "alone") and single.calls == own.calls
    assert "page 3/3\n" in capsys.readouterr().err


def test_finished_variants_are_not_read_again_and_other_settings_are_refused(tmp_path, dataset, models):
    models()
    first = _together(tmp_path, dataset, VARIANTS[:2])
    now = models()
    more = _together(tmp_path, dataset, VARIANTS[:3])
    assert more[:2] == json.loads(json.dumps(first)) and now.readers["p"].model.calls > 0
    now = models()
    assert _together(tmp_path, dataset, VARIANTS[:3]) == json.loads(json.dumps(more)) and now.calls == 0
    for changed, options in ((Variant("base", recognizer="b", options={"word_counts": ""}), {}),
                             (Variant("base", options={"word_counts": "", "crop_pad": 0.2}), {}),
                             (VARIANTS[0], {"max_pages": 1})):
        with pytest.raises(ValidationFailed, match="other models, settings or pages"):
            _together(tmp_path, dataset, [changed], **options)
    file = tmp_path / "together/strata-real-unit-0.1.0-validation-base.json"
    file.write_text(file.read_text("utf-8").replace('"selected": "cpu"', '"selected": "mps"'), "utf-8")
    with pytest.raises(ValidationFailed, match="from another device"):
        _together(tmp_path, dataset, [VARIANTS[0]])
    for label in "base", "Base":
        with pytest.raises(ValidationFailed, match="label of its own"):
            _together(tmp_path, dataset, [VARIANTS[0], Variant(label, recognizer="b")])


def test_the_memory_knows_equal_input_for_one_page_and_gives_out_copies(models):
    pipe = models().load("none", recognizer_ref=None, partner_ref=None, config=None, beside=None)
    memory = PageMemory()
    memory.join(pipe)
    memory.join(pipe)  # a second pipeline with the same models
    page = np.full((400, 300), 200, np.uint8)
    first = pipe.detector.detect(page, max_side=100)
    first[0].polygon[:] = 0  # what a caller does with its result stays its own business
    again = pipe.detector.detect(page.copy(), max_side=100)
    assert again[0].polygon[2].tolist() == [50, 44] and memory.run["detector"] == 1 and memory.needed["detector"] == 2
    pipe.detector.detect(page, max_side=101)
    pipe.detector.detect(page.reshape(300, 400), max_side=100)  # the same bytes in another shape
    assert memory.run["detector"] == 3
    batch, widths = torch.full((8, 1, 48, 64), 0.5), torch.full((8,), 64)
    a, b = pipe.recognizer.model(batch, widths), pipe.recognizer.model(batch.clone(), widths.clone())
    assert torch.equal(a, b) and pipe.recognizer.model.calls == 1
    other = pipe.partners[0].model(batch, widths)
    assert not torch.equal(a, other) and pipe.partners[0].model.calls == 1  # another model, the same batch
    memory.clear()
    pipe.recognizer.model(batch, widths)
    assert pipe.recognizer.model.calls == 2


def test_the_memory_knows_the_word_search_of_every_row(models):
    pipe = models().load("none", recognizer_ref=None, partner_ref=None, config=None, beside=None)
    lm = WordLanguageModel(0.5, SimpleNamespace())  # type: ignore[arg-type]  # digits need no counts
    pipe._lm = lambda: lm  # type: ignore[method-assign]
    memory = PageMemory()
    memory.join(pipe)
    rows = [torch.full((4, len(TOK.tokens)), -9.0) for _ in range(3)]
    for row, digit, p in zip(rows, "499", (-0.1, -0.2, -0.3), strict=True):
        row[0, TOK.tokens.index(digit)], row[1:, TOK.blank_index] = p, 0.0

    def choose(*use: int) -> str:
        return lm.choose("4", [rows[i].clone() for i in use], list(TOK.tokens), _token_scripts(TOK), TOK.blank_index)

    assert (choose(0, 1), choose(0, 2, 1), choose(1, 0)) == ("4", "9", "4")
    assert memory.run["word search"] == 3 and memory.needed["word search"] == 7


def test_variants_from_a_file(tmp_path, dataset, models, capsys):
    from strataocr.cli.main import main

    file = tmp_path / "variants.yaml"
    file.write_text("- label: base\n"
                    "- {label: other, recognizer: b, set: {second_look_pad: 0.3, crop_pad: null}}\n"
                    "- {label: three, partners: [p, b], detector: d, layout: y}\n")
    base = Variant(None, "a", partners=["p"], options={"word_counts": "", "crop_pad": 0.2})
    assert read_variants(file, base) == [
        Variant("base", "a", partners=["p"], options=base.options),
        Variant("other", "b", partners=["p"], options={"word_counts": "", "crop_pad": None, "second_look_pad": 0.3}),
        Variant("three", "a", "d", "y", ["p", "b"], base.options)]
    for text, message in (("label: x", "list of variants"), ("[]", "list of variants"), ("- a", "list of variants"),
                          ("- {recognizer: b}", "variant 1: a label is needed"), ("- {label: 5}", "are texts"),
                          ("- {label: x, partners: p}", "partners a list"), ("- {label: x, set: [a]}", "a mapping"),
                          ("- {label: x, partners: []}", "variant 1: name a partner"),
                          ("- {label: x}\n- {label: y, partner: p}", r"variant 2: unknown keys \['partner'\]"),
                          ("- {label: x", "cannot be read")):
        file.write_text(text)
        with pytest.raises(ValidationFailed, match=message):
            read_variants(file)

    models()
    file.write_text("- {label: base}\n- {label: other, recognizer: b}\n")
    out = str(tmp_path / "x")
    command = ["evaluate-pages", "--artifacts", out, "--manifest", str(dataset), "--split", "validation", "--device",
               "cpu", "--out-dir", out, "--set", 'word_counts=""', "--variants", str(file)]
    assert main(command) == 0
    seen = capsys.readouterr()
    assert "== base\nstrata-real-unit:validation  pages=3" in seen.out and "== other\n" in seen.out
    assert "page 3/3; calculations run/needed: detector 12/24, recognizer batch" in seen.err
    assert main(["--json", *command]) == 0
    assert [r["model_refs"]["recognizer"] for r in json.loads(capsys.readouterr().out)] == [None, "b"]
    with pytest.raises(SystemExit, match="labels are in the file"):
        main([*command, "--label", "x"])


def test_a_variant_that_only_changes_the_running_text_needs_no_reading_of_its_own(tmp_path, dataset, models,
                                                                                 monkeypatch):
    monkeypatch.setattr(ocr, "line_end_words", lambda words, *_: {0: words[0][-1] + words[1][0]})  # join_line_ends
    variants = [Variant("printed", options={"word_counts": ""}),
                Variant("joined", options={"word_counts": "", "join_line_ends": 4.0})]
    for v in variants:
        own = models()
        _alone(tmp_path, dataset, v)
    both = models()
    reports = _together(tmp_path, dataset, variants)
    files = _files(tmp_path / "together")
    assert files == _files(tmp_path / "alone") and both.calls <= own.calls
    assert [a["hyp_words"] - b["hyp_words"] for a, b in zip(*(r["per_page"] for r in reports), strict=True)] == [1] * 3
    printed, joined = ([json.loads(x) for x in files[f"strata-real-unit-0.1.0-validation-{v.label}.jsonl.gz"][1]]
                       for v in variants)
    for a, b in zip(printed, joined, strict=True):
        assert b["text"] != a["text"] and "".join(b["text"].split()) == "".join(a["text"].split())
        assert b["text"].split() == [w["text"] for x in b["lines"] for w in x["words"]]


def test_two_evaluations_with_one_label_do_not_mix_their_readings(tmp_path, dataset, models, monkeypatch):
    """A second start with another model, while the first still runs."""
    one, other = VARIANTS[0], Variant("base", recognizer="b", options=VARIANTS[0].options)
    models()
    want = [_alone(tmp_path, dataset, v)["per_page"] for v in (one, other)]
    models()
    add, second = pagetext_eval._VariantRun.add, []

    def then_the_other_starts(run, reading):
        add(run, reading)
        if not second:
            second.append(None)
            second[0] = _together(tmp_path, dataset, [other])[0]

    monkeypatch.setattr(pagetext_eval._VariantRun, "add", then_the_other_starts)
    with pytest.raises(ValidationFailed, match="other models"):  # the other one was first to write its report
        _together(tmp_path, dataset, [one])
    assert second[0]["per_page"] == want[1] != want[0]
    file = tmp_path / "together/strata-real-unit-0.1.0-validation-base.json"
    assert json.loads(file.read_text("utf-8"))["per_page"] == json.loads(json.dumps(want[1]))


def test_a_report_on_changed_word_counts_of_the_same_name_is_not_reused(tmp_path, dataset, models, monkeypatch):
    def counts(sha256: str) -> None:
        monkeypatch.setattr(OCRPipeline, "word_counts_ref", WordCountsRef(name="old", sha256=sha256))

    models()
    counts("one")
    _together(tmp_path, dataset, VARIANTS[:1])
    _together(tmp_path, dataset, VARIANTS[:1])
    counts("two")
    with pytest.raises(ValidationFailed, match="other models"):
        _together(tmp_path, dataset, VARIANTS[:1])
    file = tmp_path / "together/strata-real-unit-0.1.0-validation-base.json"
    report = json.loads(file.read_text("utf-8"))
    del report["word_counts_sha256"]  # a report from before
    file.write_text(json.dumps(report), "utf-8")
    _together(tmp_path, dataset, VARIANTS[:1])
