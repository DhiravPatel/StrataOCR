"""Detector training set from real pages (data/detector_pages.py) and how the detector trains on it."""

from __future__ import annotations

import json
import os
import pickle
from types import SimpleNamespace
from typing import ClassVar

import cv2
import numpy as np
import pytest

from strataocr.cli.main import build_parser
from strataocr.core.errors import IntegrityError, ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.data import detector_pages
from strataocr.data.detector_pages import (
    build_detector_pages,
    clean_region,
    labelled_pages,
    pick_pages,
    reader_config,
)
from strataocr.data.manifest import DatasetManifest, Region, dump_manifest, load_manifest
from strataocr.data.validate import validate_dataset
from strataocr.pipeline.ocr import PipelineConfig
from strataocr.training.detection import DetectionTrainConfig, DetectionTrainer, DetPageDataset, detection_loss

LINES = ["the quick brown fox jumps", "over the lazy dogs near", "river banks while seven geese"]


def _page_image(path, lines, seed):
    img = np.full((400, 900), 255, np.uint8)
    img[5 + seed, 5:60] = 0  # every page image is different
    boxes = []
    for r, line in enumerate(lines):
        x, y, row = 30, 80 * r + 80, []
        for w in line.split():
            (tw, th), base = cv2.getTextSize(w, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
            cv2.putText(img, w, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
            row.append(SimpleNamespace(text=w, polygon=[(x, y - th - 2), (x + tw, y - th - 2), (x + tw, y + base),
                                                        (x, y + base)]))
            x += tw + 24
        boxes.append(SimpleNamespace(words=row, rotation=0))
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), img)
    return SimpleNamespace(error=None, rotation_applied=0.0, blocks=[SimpleNamespace(lines=boxes)])


def _row(root, pid, split, book, seed, lines=LINES, **meta):
    rel = f"images/{pid}.png"
    page = _page_image(root / rel, lines, seed)
    row = {"id": pid, "image": rel, "sha256": sha256_file(root / rel), "width": 900, "height": 400, "language": "en",
           "lines": lines, "meta": {"cluster": f"en:{book}", "scan_file": book, "scan_license": "public domain",
                                    "page_url": f"https://example.org/{pid}", "revision_id": seed} | meta}
    return row, page


def _write(root, rows_by_split, purpose_training=True):
    splits = {}
    for split, rows in rows_by_split.items():
        ann = root / f"{split}.jsonl"
        ann.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
        splits[split] = {"annotations": ann.name, "sha256": sha256_file(ann), "count": len(rows)}
    ok = "allowed"
    m = {"dataset": {"id": "pages-test", "name": "n", "version": "0.1.0", "description": "d", "maintainer": "m"},
         "origin": {"type": "public", "source_description": "test pages"},
         "license": {"spdx": "CC-BY-SA-4.0", "verified": True, "verified_by": "t", "evidence": "test",
                     "verified_on": "2026-12-25", "commercial_use": ok, "redistribution": ok, "derivatives": ok,
                     "model_weights_redistribution": ok, "attribution_required": True, "attribution_text": "a",
                     "license_url": "https://creativecommons.org/licenses/by-sa/4.0/"},
         "privacy": {"contains_personal_data": False, "consent_status": "not_applicable"},
         "tasks": ["recognition"], "languages": ["en"], "scripts": ["Latin"],
         "annotation": {"format": "strata-pagetext-jsonl"},
         "split_policy": {"description": "d", "isolate_by": ["source_document"]}, "splits": splits}
    path = root / "manifest.yaml"
    path.write_text(dump_manifest(DatasetManifest.model_validate(m)), "utf-8")
    return path


class _Reader:
    """Stands in for the pipeline: returns the boxes the page was printed with."""

    rec_ref = det_ref = SimpleNamespace(version="1", checkpoint_sha256="1")
    partner_refs: ClassVar[dict] = {}
    layout_sha256 = word_counts_ref = None
    cfg = PipelineConfig()

    def __init__(self, pages, stop_after=None):
        self.pages, self.read, self.stop_after = pages, [], stop_after

    def process_bytes(self, data):
        if self.stop_after is not None and len(self.read) >= self.stop_after:
            raise KeyboardInterrupt
        key = sha256_of(data)
        self.read.append(key)
        return SimpleNamespace(pages=[self.pages[key]])


def sha256_of(data):
    from strataocr.core.hashing import sha256_bytes

    return sha256_bytes(data)


@pytest.fixture
def source(tmp_path):
    """Three training pages of two books, one validation page of a third, and an evaluation set of a fourth."""
    root, pages, rows = tmp_path / "src", {}, {"train": [], "validation": []}
    for n, (pid, split, book) in enumerate([("a1", "train", "Alpha.pdf"), ("a2", "train", "Alpha.pdf"),
                                            ("b1", "train", "Beta.pdf"), ("c1", "validation", "Gamma.pdf")]):
        row, page = _row(root, pid, split, book, n)
        rows[split].append(row)
        pages[row["sha256"]] = page
    ev = tmp_path / "eval"
    row, _ = _row(ev, "e1", "test", "Delta.pdf", 9, ["completely different words are printed on this one page"])
    return SimpleNamespace(manifest=_write(root, rows), root=root, rows=rows, pages=pages,
                           evaluation=_write(ev, {"test": [row]}), tmp=tmp_path)


def _build(source, reader, out="out", **kw):
    return build_detector_pages(source.manifest, source.tmp / out, reader, "det-test", "0.1.0",
                                evaluation_manifest=source.evaluation, **kw)


def test_the_set_validates_and_keeps_credits_books_and_images(source):
    manifest = _build(source, _Reader(source.pages))
    report = validate_dataset(manifest, purpose="training-commercial")
    assert report.passed, report.errors
    assert not [i for i in report.issues if i.code == "isolation_unchecked"]
    m = load_manifest(manifest)
    assert m.annotation.format == "strata-pages-jsonl" and m.license.evidence == "test"
    assert {k: v.count for k, v in m.splits.items()} == {"train": 3, "validation": 1}
    records = [json.loads(x) for x in (manifest.parent / "train.jsonl").read_text("utf-8").splitlines()]
    a1 = next(r for r in records if r["id"] == "a1")
    assert a1["meta"]["cluster"] == "en:Alpha.pdf" and a1["meta"]["page_url"] == "https://example.org/a1"
    assert a1["meta"]["scan_license"] == "public domain"
    assert [r["text"] for r in a1["regions"] if not r.get("ignore")] == " ".join(LINES).split()
    # no second copy of the image on disk
    assert os.stat(manifest.parent / a1["image"]).st_ino == os.stat(source.root / "images/a1.png").st_ino
    assert not list(source.tmp.glob(".*.partial"))


def test_a_stopped_run_continues_without_reading_pages_twice(source):
    with pytest.raises(KeyboardInterrupt):
        _build(source, _Reader(source.pages, stop_after=2))
    log = source.tmp / ".out.partial/pages.jsonl"
    log.write_bytes(log.read_bytes() + b'{"id": "cut o')  # killed while writing a line
    again = _Reader(source.pages)
    manifest = _build(source, again)
    assert len(again.read) == 2 and validate_dataset(manifest).passed
    assert load_manifest(manifest).splits["train"].count == 3


def test_other_settings_do_not_continue_a_stopped_run(source):
    with pytest.raises(KeyboardInterrupt):
        _build(source, _Reader(source.pages, stop_after=1))
    with pytest.raises(ValidationFailed, match="other settings"):
        _build(source, _Reader(source.pages), pages_per_language=1)


def test_a_run_from_before_a_new_optional_stage_continues_while_the_stage_is_off(source):
    """A long labelling run must survive an update that adds stages it does not use, and only that."""
    with pytest.raises(KeyboardInterrupt):
        _build(source, _Reader(source.pages, stop_after=1))
    path = source.tmp / ".out.partial/settings.json"
    stored = json.loads(path.read_text("utf-8"))
    for name in ("second_look_pad", "second_look_max_score", "vertical_min_aspect", "lm_letters", "join_line_ends",
                 "word_spaces"):
        del stored["pipeline"][name]  # the version that started the run did not know them; word counts are off
    del stored["checksums"]  # nor these
    without = {k: v for k, v in stored["pipeline"].items() if k != "gutter_short_side"}  # this one is on now
    cut = PipelineConfig(second_look_pad=0.3)
    for old, cfg in ((stored["pipeline"] | {"second_look_pad": 0.3}, PipelineConfig()), (without, PipelineConfig()),
                     (stored["pipeline"] | {"crop_pad": 0.25}, PipelineConfig()), (stored["pipeline"], cut)):
        path.write_text(json.dumps(stored | {"pipeline": old}), "utf-8")
        reader = _Reader(source.pages)
        reader.cfg = cfg
        with pytest.raises(ValidationFailed, match="other settings"):
            _build(source, reader)
        assert not reader.read
    path.write_text(json.dumps(stored), "utf-8")
    again = _Reader(source.pages)
    assert validate_dataset(_build(source, again)).passed and len(again.read) == 3


@pytest.mark.parametrize("changed", [
    {"rec_ref": SimpleNamespace(version="1", checkpoint_sha256="2")}, {"layout_sha256": "2"},
    {"word_counts_ref": SimpleNamespace(name="old", sha256="2")}])
def test_a_run_does_not_go_on_with_other_model_files(source, changed):
    """The labels of one set come from one set of models: versions alone do not tell files apart."""
    with pytest.raises(KeyboardInterrupt):
        _build(source, _Reader(source.pages, stop_after=1))
    reader = _Reader(source.pages)
    vars(reader).update(changed)
    with pytest.raises(ValidationFailed, match="other settings or models"):
        _build(source, reader)


def test_a_book_of_the_evaluation_set_is_refused(source):
    row, page = _row(source.root, "d1", "train", "Delta (2).pdf", 20)
    source.manifest = _write(source.root, {**source.rows, "train": [*source.rows["train"], row]})
    with pytest.raises(ValidationFailed, match="evaluation set"):
        _build(source, _Reader(source.pages))


def test_a_damaged_evaluation_set_is_refused(source):
    """Without the lost row the book of page d1 would look harmless."""
    row, page = _row(source.root, "d1", "train", "Delta (2).pdf", 20)
    source.pages[row["sha256"]] = page
    source.manifest = _write(source.root, {**source.rows, "train": [*source.rows["train"], row]})
    ev = source.evaluation.parent
    rows = [_row(ev, "e0", "test", "Other.pdf", 8, ["another page of the evaluation set"])[0],
            json.loads((ev / "test.jsonl").read_text("utf-8"))]
    source.evaluation = _write(ev, {"test": rows})
    (ev / "test.jsonl").write_text(json.dumps(rows[0]) + "\n", "utf-8")
    with pytest.raises(IntegrityError, match="test annotations"):
        _build(source, _Reader(source.pages))
    assert not (source.tmp / "out").exists()


def test_a_scan_that_is_not_public_domain_is_refused(source):
    source.rows["train"][0]["meta"]["scan_license"] = "CC-BY-4.0"
    source.manifest = _write(source.root, source.rows)
    with pytest.raises(ValidationFailed, match="public domain"):
        _build(source, _Reader(source.pages))


def test_pages_with_evaluation_text_are_left_out(source):
    text = ["completely different words are printed on this one page"]
    row, page = _row(source.root, "x1", "train", "Epsilon.pdf", 21, text)
    source.pages[row["sha256"]] = page
    source.manifest = _write(source.root, {**source.rows, "train": [*source.rows["train"], row]})
    manifest = _build(source, _Reader(source.pages))
    ids = {json.loads(x)["id"] for x in (manifest.parent / "train.jsonl").read_text("utf-8").splitlines()}
    assert ids == {"a1", "a2", "b1"}
    assert json.loads(load_manifest(manifest).notes)["labels"]["en"]["left_out"] == {"evaluation_text": 1}


def test_only_pages_an_earlier_set_kept_are_skipped(source):
    """A page the earlier round rejected is tried again: the reader or the rules may be better now."""
    b1 = source.rows["train"][2]["sha256"]
    unread = SimpleNamespace(error="unreadable", rotation_applied=0.0, blocks=[])
    first = _build(source, _Reader({**source.pages, b1: unread}), out="first")
    assert labelled_pages(first) == {"a1", "a2", "c1"}
    again = _Reader(source.pages)
    second = _build(source, again, out="second", skip_manifests=[first])
    assert again.read == [b1] and labelled_pages(second) == {"b1"}
    with pytest.raises(ValidationFailed, match="not a set of labelled pages"):  # it also names the rejected pages
        _build(source, _Reader(source.pages), out="third", skip_manifests=[source.manifest])


def test_pages_are_picked_from_every_book_and_language_in_turn():
    rows = [{"id": f"{lang}{book}{n}", "language": lang, "meta": {"cluster": f"{lang}:{book}"}}
            for lang, books in (("hi", {"a": 9, "b": 2}), ("ta", {"c": 1})) for book, k in books.items()
            for n in range(k)]
    got = pick_pages(rows, 4)
    assert [r["language"] for r in got] == ["hi", "ta", "hi", "hi", "hi"]
    assert sorted(r["meta"]["cluster"] for r in got) == ["hi:a", "hi:a", "hi:b", "hi:b", "ta:c"]
    assert got == pick_pages(rows[::-1], 4) and len(pick_pages(rows, None)) == len(rows)


def test_a_text_the_validator_refuses_costs_only_the_text():
    box = [(0, 0), (9, 0), (9, 9), (0, 9)]

    def region(text, poly=box, **kw):
        return Region(polygon=poly, level="word", text=text, language="hi", **kw)

    odd = clean_region(region("\u200bक"), "hi")
    assert odd is not None and odd.text is None and odd.language is None
    assert clean_region(region("word"), "hi").language == "en" and clean_region(region("कख"), "hi").language == "hi"
    assert clean_region(region("१२"), "hi").text == "१२"
    assert clean_region(region("क", [(3, 0), (3, 0), (3, 9), (3, 9)]), "hi") is None


def _config(manifest, **data):
    return DetectionTrainConfig.model_validate({
        "experiment": {"name": "det-test"},
        "data": {"train_manifest": str(manifest), "validation_manifest": str(manifest), "crop_size": 256,
                 "scale_range": [1.0, 1.0], **data}})


def test_ignore_regions_are_left_out_of_the_training_loss(source):
    """The detector misses a word: whatever the network says there must not change the loss."""
    import torch

    page = source.pages[source.rows["train"][0]["sha256"]]
    missed = page.blocks[0].lines[1].words.pop(2)
    manifest = _build(source, _Reader(source.pages))
    ds = DetPageDataset(manifest, "train", _config(manifest, crop_size=896), 0)
    i = next(k for k, (_, r) in enumerate(ds.items) if r.id == "a1")
    _, target, mask = ds[i]
    (x0, y0), _, (x1, y1), _ = missed.polygon
    d = 0.2 * (y1 - y0)  # the detector marks the middle of a word (shrink_ratio)
    spot = np.s_[0, int((y0 + d) / 2):int((y1 - d) / 2), int((x0 + d) / 2):int((x1 - d) / 2)]
    assert target[spot].max() == 0 and mask[spot].max() == 0
    logits = torch.zeros_like(target)[None]
    other = logits.clone()
    other[0][spot] = 9.0
    a, b = (detection_loss(x, target[None], mask[None]).item() for x in (logits, other))
    assert a == b
    other[0, 0, -20:, -20:] = 9.0  # plain background still counts
    assert detection_loss(other, target[None], mask[None]).item() > a


def test_loader_workers_get_arrays_not_record_objects(source):
    ds = DetPageDataset(_build(source, _Reader(source.pages)), "train", _config("m"), 0)
    assert all(p.polys.shape == (len(p.ignore), 4, 2) for _, p in ds.items)
    assert len(pickle.dumps(ds.items)) < 200 * sum(len(p.ignore) for _, p in ds.items)


def test_crops_are_centred_on_words_not_on_ignored_areas(tmp_path, source, monkeypatch):
    """A page with a drawing has far more ignore regions than words."""
    word = Region(polygon=[(700, 300), (760, 300), (760, 330), (700, 330)], level="word")
    dirt = [Region(polygon=[(x, 0), (x + 4, 0), (x + 4, 4), (x, 4)], level="word", ignore=True) for x in range(500)]
    monkeypatch.setattr(detector_pages, "page_regions",
                        lambda *a, **k: detector_pages.PageBoxes([word, *dirt], None))
    manifest = _build(source, _Reader(source.pages))
    ds = DetPageDataset(manifest, "train", _config(manifest), 0)
    hits = 0
    for epoch in range(30):
        ds.epoch = epoch
        hits += bool(ds[0][1].max() > 0)
    assert hits >= 20  # 80 % of the crops are centred on a word


def test_large_scans_are_trained_at_the_size_the_detector_sees(source):
    manifest = _build(source, _Reader(source.pages))

    def word_height(**data):  # rows of the target that hold text, in all lines together
        ds = DetPageDataset(manifest, "train", _config(manifest, crop_size=896, **data), 0)
        return ds[0][1][0].numpy().max(axis=1).sum()

    assert word_height(page_max_side=450) == pytest.approx(word_height() / 2, abs=4)
    assert word_height(page_max_side=2000) == word_height()


def test_unset_options_keep_the_config_hash(source, tmp_path):
    plain = DetectionTrainer(_config("m"), repo_root=tmp_path).config_dict["data"]
    assert not {"page_max_side", "extra_validation_manifests"} & set(plain)
    assert DetectionTrainer(_config("m", page_max_side=1280), repo_root=tmp_path).config_dict["data"][
        "page_max_side"] == 1280


def test_the_checkpoint_is_chosen_by_all_validation_sets(source, tmp_path, monkeypatch):
    """Generated pages come first, real ones second: a later step that is only better on the first set loses."""
    manifest = _build(source, _Reader(source.pages))
    cfg = _config(manifest, crop_size=128, batch_size=1, extra_validation_manifests=[str(manifest)])
    cfg.experiment.output_dir = cfg.experiment.artifact_root = str(tmp_path / "exp")
    cfg.experiment.smoke_test = True
    cfg.model.channels, cfg.model.fpn_channels = [8, 8, 8, 8, 8], 8
    t = cfg.training
    t.device, t.max_steps, t.eval_interval_steps, t.checkpoint_interval_steps, t.warmup_steps = "cpu", 2, 1, 1, 1
    real, seen = DetectionTrainer._validate_pages, []
    scores = iter([0.6, 0.8, 0.9, 0.2])

    def pages(self, root, records):
        seen.append(real(self, root, records)["pages"])
        return {**real(self, root, records), "f_score": next(scores)}

    monkeypatch.setattr(DetectionTrainer, "_validate_pages", pages)
    result = DetectionTrainer(cfg, repo_root=tmp_path).train()
    assert seen == [1, 1, 1, 1] and result.best_metric == pytest.approx(0.7) and result.validation["step"] == 1
    assert [r["f_score"] for r in result.validation["by_set"]] == [0.6, 0.8]
    assert "true_positives" not in result.validation  # the counts of one set beside the mean of all would mislead


@pytest.mark.parametrize("extra", [False, True])
def test_only_recipes_with_several_validation_sets_pad_their_pages(source, tmp_path, extra):
    """Older recipes must choose the same checkpoint as before, so they see their pages as they are."""
    manifest = str(_build(source, _Reader(source.pages)))
    cfg = _config(manifest, extra_validation_manifests=[manifest] if extra else [])
    cfg.model.channels, cfg.model.fpn_channels, cfg.training.device = [8, 8, 8, 8, 8], 8, "cpu"
    trainer = DetectionTrainer(cfg, repo_root=tmp_path)
    trainer.build()
    sizes = []
    trainer.model.register_forward_pre_hook(lambda _, x: sizes.append(tuple(x[0].shape[-2:])))
    trainer.validate()
    assert sizes == ([(1280, 1280)] * 2 if extra else [(416, 928)])


def test_other_readers_and_options_for_labelling():
    cfg = reader_config(word_counts="old-books-v2")
    assert cfg.word_counts == "old-books-v2" and cfg.attach_dandas is False
    with pytest.raises(ValidationFailed, match="no_such_option"):
        reader_config(no_such_option=1)
    args = build_parser().parse_args(["dataset", "label-pages", "--manifest", "m", "--out", "o", "--id", "i",
                                      "--recognizer", "9", "--partner", "a", "--partner", "b", "--set", "lm_scale=2"])
    assert (args.recognizer, args.partner, args.set) == ("9", ["a", "b"], ["lm_scale=2"])
