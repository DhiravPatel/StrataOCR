"""Training start-up: one validation per manifest and parallel record checks change the speed, not the result."""

import io
import json
import math
import pickle
import random
import shutil
from multiprocessing.reduction import ForkingPickler

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

import strataocr.data.validate as validate_module
import strataocr.data.validation_memory as validation_memory
from strataocr.core.errors import InputRejected, ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.core.io import safe_join
from strataocr.data.dedup import near_duplicate_pairs
from strataocr.data.manifest import LineRecord
from strataocr.data.validate import validate_dataset
from strataocr.recognition.tokenizer import build_standard_vocab
from strataocr.training.config import RecognitionTrainConfig
from strataocr.training.data import ConcatLineDataset, LineDataset
from strataocr.training.recognition import RecognitionTrainer


@pytest.fixture()
def parallel(monkeypatch):
    """Make the tiny fixtures large enough for worker processes and count how many pools are started."""
    monkeypatch.setattr(validate_module, "PARALLEL_MIN_RECORDS", 1)
    monkeypatch.setattr(validate_module, "CHUNK_RECORDS", 7)
    pools = []
    real = validate_module.ProcessPoolExecutor

    def start(*args, **kwargs):
        pools.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(validate_module, "ProcessPoolExecutor", start)
    return pools


def _trainer(tmp_path, manifest, workers: int, **kwargs) -> RecognitionTrainer:
    vocab = tmp_path / "vocab.json"
    build_standard_vocab().save(vocab)
    source = {"manifest": str(manifest), "split": "test"}
    cfg = RecognitionTrainConfig.model_validate({
        "task": "recognition",
        "experiment": {"name": "startup", "seed": 5, "output_dir": str(tmp_path / "exp"),
                       "artifact_root": str(tmp_path / "artifacts"), "smoke_test": True},
        "model": {"family": "strataocr-recognition-ctc", "version": "0.0.1", "track": "strataocr-scratch",
                  "initialization": "random", "pretrained_weights": False, "input_height": 32, "max_width": 256,
                  "channels": [8, 8, 8, 8], "hidden_size": 16, "sequence_layers": 1},
        "tokenizer": {"type": "unicode_codepoint", "vocabulary": str(vocab)},
        "data": {"train_manifest": str(manifest), "train_split": "train", "validation_manifest": str(manifest),
                 "validation_split": "validation", "extra_train": [source], "workers": workers, "batch_size": 4,
                 "license_purpose": "training-commercial"},
        "training": {"epochs": 2, "device": "cpu"},
    })
    return RecognitionTrainer(cfg, repo_root=tmp_path, **kwargs)


def _reference_batches(widths: list[int], batch_size: int, seed: int, epoch: int) -> list[list[int]]:
    """The published batch order, written out independently of BucketBatchSampler."""
    g = torch.Generator().manual_seed(seed * 1000 + epoch)
    perm = torch.randperm(len(widths), generator=g).tolist()
    batches = []
    for start in range(0, len(perm), batch_size * 50):
        chunk = sorted(perm[start:start + batch_size * 50], key=lambda i: widths[i])
        batches += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    return [batches[j] for j in torch.randperm(len(batches), generator=g).tolist()]


def test_records_order_and_batches_are_identical(tmp_path, tiny_lines_dataset, parallel):
    tok = build_standard_vocab()
    lines = [json.loads(line) for split in ("train", "test")
             for line in (tiny_lines_dataset.parent / f"{split}.jsonl").read_text("utf-8").splitlines()]
    widths = [min(256, max(4, round(r["width"] * 32 / r["height"]))) for r in lines]
    states = []
    for workers in (0, 2):
        t = _trainer(tmp_path, tiny_lines_dataset, workers, full_validation=True)
        t.build()
        assert {r.pop("check")["mode"] for r in t.validation_reports.values()} == {"full"}
        ds = t.train_ds
        assert [r for p in ds.parts for r in p.records] == [LineRecord.model_validate(r) for r in lines]
        assert ds.targets == [tok.encode(r["text"]) for r in lines]
        assert [ds.scaled_width(i) for i in range(len(ds))] == widths
        for epoch in (0, 1, 3):
            assert t._epoch_order(epoch) == _reference_batches(widths, 4, 5, epoch)
        assert t.total_steps == 2 * math.ceil(len(lines) / 4)
        states.append((random.getstate(), repr(np.random.get_state()), torch.get_rng_state().tolist(),  # noqa: NPY002
                       {k: v.tolist() for k, v in t.model.state_dict().items()}, t.validation_reports,
                       [r.model_dump() for r in t.dataset_refs]))
    assert states[0] == states[1]
    assert len(parallel) == 1  # only the second trainer used worker processes, for its single manifest


def test_each_manifest_is_validated_once_and_reported_for_every_split(tmp_path, tiny_lines_dataset, monkeypatch):
    calls = []

    def counted(path, **kwargs):
        calls.append(path)
        return validate_dataset(path, **kwargs)

    monkeypatch.setattr(validation_memory, "validate_dataset", counted)
    refs, reports = _trainer(tmp_path, tiny_lines_dataset, 0)._validate_data()
    assert len(calls) == 1
    assert [next(iter(r.splits_used)) for r in refs] == ["train", "validation", "test"]
    assert list(reports) == [f"{tiny_lines_dataset}:{s}" for s in ("train", "validation", "test")]


def _with_books(tmp_path, manifest, name: str, **books):
    """A copy of ``manifest`` where record i of a split has the book ``books[split][i]``; None: no book."""
    root = tmp_path / name
    shutil.copytree(manifest.parent, root)
    doc = yaml.safe_load(manifest.read_text("utf-8"))
    for split, names in books.items():
        ann = root / f"{split}.jsonl"
        rows = [json.loads(x) for x in ann.read_text("utf-8").split("\n") if x]
        for row, book in zip(rows, names, strict=True):
            row["meta"] = {**row["meta"], **({"cluster": book} if book else {})}
        ann.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")
        doc["splits"][split]["sha256"] = sha256_file(ann)
    (root / "manifest.yaml").write_text(yaml.safe_dump(doc, allow_unicode=True), "utf-8")
    return root / "manifest.yaml"


def test_validation_leaves_out_books_that_are_also_trained_on(tmp_path, tiny_lines_dataset):
    """Two rounds of an import may put one book on different sides (te:Grandhalaya Sarvasvamu Vol.9 No.8)."""
    one = _with_books(tmp_path, tiny_lines_dataset, "one", train=["A", "B", None, "D"] * 12,
                      validation=["X", "Y", "Z", None] * 3)
    two = _with_books(tmp_path, tiny_lines_dataset, "two", train=["Y", "Z", "Z", None] * 12)

    def trainer(train_manifest) -> RecognitionTrainer:
        t = _trainer(tmp_path, one, 0)
        t.cfg.data.extra_train[0].manifest, t.cfg.data.extra_train[0].split = str(train_manifest), "train"
        return t

    clean, shared = trainer(one), trainer(two)
    clean.build()
    shared.build()
    assert clean.left_out == [] and len(clean.val_ds) == 12
    left = [r.meta.get("cluster") for p in shared.val_ds.parts for r in p.records]
    assert left == ["X", None] * 3 and sorted(shared.left_out) == ["Y"] * 3 + ["Z"] * 3
    texts = [r.text for p in shared.val_ds.parts for r in p.records]
    assert shared.val_ds.targets == [shared.tok.encode(t) for t in texts] and len(shared.val_ds) == 6
    # the training records and their order stay: older runs must still resume
    assert shared.train_ds.targets == clean.train_ds.targets and shared.total_steps == clean.total_steps
    assert shared._epoch_order(1) == clean._epoch_order(1)

    result = trainer(two).train(dry_run=True)
    events = [json.loads(x) for x in (result.run_dir / "events.jsonl").read_text("utf-8").split("\n") if x]
    found = [e for e in events if e["event"] == "validation_books_left_out"]
    assert len(found) == 1 and (found[0]["records"], found[0]["books"]) == (6, 2)


def test_validation_with_only_trained_books_is_refused(tmp_path, tiny_lines_dataset):
    same = _with_books(tmp_path, tiny_lines_dataset, "same", train=["A"] * 48, validation=["B"] * 12)
    other = _with_books(tmp_path, tiny_lines_dataset, "other", train=["B"] * 48)
    t = _trainer(tmp_path, same, 0)
    t.cfg.data.extra_train[0].manifest, t.cfg.data.extra_train[0].split = str(other), "train"
    with pytest.raises(ValidationFailed, match="no validation data is left: all 12 records"):
        t.build()


def _tamper_image(manifest) -> str:
    """Valid PNG of the declared size, so only the checksum can reveal the change."""
    rec = json.loads((manifest.parent / "train.jsonl").read_text("utf-8").splitlines()[30])
    Image.new("L", (rec["width"], rec["height"]), 255).save(manifest.parent / rec["image"])
    return "checksum_mismatch"


def _tamper_annotation(manifest) -> str:
    ann = manifest.parent / "train.jsonl"
    lines = ann.read_text("utf-8").splitlines(keepends=True)
    ann.write_text("".join([lines[1], lines[0], *lines[2:]]), "utf-8")
    return "checksum_mismatch"


def _tamper_license(manifest) -> str:
    m = yaml.safe_load(manifest.read_text("utf-8"))
    m["license"]["verified"] = False
    m["license"]["spdx"] = "UNVERIFIED"
    manifest.write_text(yaml.safe_dump(m, allow_unicode=True), "utf-8")
    return "license_rejected"


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("tamper", [_tamper_image, _tamper_annotation, _tamper_license])
def test_tampering_after_a_successful_start_is_rejected(tmp_path, copy_dataset, parallel, tamper, workers, monkeypatch):
    monkeypatch.setattr(validation_memory, "SETTLED_NS", -(10**13))  # remember files that are only seconds old
    for mode in ("full", "reused"):
        _, reports = _trainer(tmp_path, copy_dataset, workers)._validate_data()
        assert {r["check"]["mode"] for r in reports.values()} == {mode}
    code = tamper(copy_dataset)
    with pytest.raises(ValidationFailed, match=code):
        _trainer(tmp_path, copy_dataset, workers).build()


def test_parallel_report_equals_serial_report_on_a_broken_dataset(copy_dataset, parallel):
    root = copy_dataset.parent
    ann = root / "train.jsonl"
    recs = [json.loads(line) for line in ann.read_text("utf-8").splitlines()]
    leaked = json.loads((root / "test.jsonl").read_text("utf-8").splitlines()[0])
    recs[1]["text"] = "e\u0301  "  # decomposed, so not NFC
    recs[2]["language"] = "ml"
    recs[3]["image"] = "../../etc/passwd"
    recs[4]["image"] = "images/none.png"
    recs[5]["width"] += 1
    recs[6]["id"] = recs[7]["id"]
    recs[8]["height"] = 0
    recs[9]["text"] = "bad \x07 \ue000"
    (root / recs[10]["image"]).write_bytes(b"\x89PNG\r\n\x1a\nnot a png")
    recs[11]["sha256"] = "0" * 64
    recs += [{**leaked, "id": "leak"}, {**recs[12], "id": "again"}]
    ann.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs) + "\n{broken\n", "utf-8")
    m = yaml.safe_load(copy_dataset.read_text("utf-8"))
    m["splits"]["train"]["sha256"] = sha256_file(ann)
    copy_dataset.write_text(yaml.safe_dump(m, allow_unicode=True), "utf-8")

    serial = validate_dataset(copy_dataset)
    assert not parallel
    in_workers = validate_dataset(copy_dataset, workers=2)
    assert len(parallel) == 1
    assert json.dumps(in_workers.to_dict()) == json.dumps(serial.to_dict())
    assert {i.code for i in serial.issues} >= {
        "label_not_nfc", "label_edge_whitespace", "label_double_space", "label_control", "label_private_use",
        "language_undeclared", "script_language_mismatch", "path_traversal", "image_missing", "dimension_mismatch",
        "duplicate_id", "record_invalid", "image_invalid", "checksum_mismatch", "leakage_image", "leakage_text",
        "duplicate_image", "count_mismatch"}


def test_image_paths_resolve_exactly_like_safe_join(tmp_path):
    root = (tmp_path / "root").resolve()
    outside = tmp_path / "outside"
    for d in (root / "images", outside):
        d.mkdir(parents=True)
        (d / "a.png").write_bytes(b"x")
    (root / "images" / "in.png").symlink_to(root / "images" / "a.png")
    (root / "images" / "out.png").symlink_to(outside / "a.png")
    (root / "linked").symlink_to(outside)

    def result(join, rel):
        try:
            return join(root, rel)
        except InputRejected as exc:
            return exc.message

    validate_module._resolved_dir.cache_clear()
    for rel in ("images/a.png", "images/./a.png", "images/in.png", "images/out.png", "linked/a.png", "none/a.png",
                "images/none.png", "../outside/a.png", "images/../images/a.png", str(outside / "a.png"), "", "."):
        assert result(validate_module._join_image, rel) == result(safe_join, rel), rel
    assert isinstance(result(validate_module._join_image, "images/out.png"), str)
    assert isinstance(result(validate_module._join_image, "linked/a.png"), str)


def test_array_near_duplicate_search_equals_the_reference():
    rng = random.Random(3)
    base = [rng.getrandbits(64) for _ in range(300)]
    hashes = base + [h ^ sum(1 << b for b in rng.sample(range(64), rng.randrange(6))) for h in base for _ in range(3)]
    hashes += [0xFFFF << 48 | rng.getrandbits(48) for _ in range(64)]  # a bucket at the size limit
    hashes += [rng.getrandbits(48) << 16 | 0xABCD for _ in range(65)]  # and one just over it
    hashes += [(1 << 64) - 1, 0, 0]
    rng.shuffle(hashes)
    items = [(f"{rng.choice(('train', 'test'))}/{i if i % 50 else 'same'}", h) for i, h in enumerate(hashes)]
    for part in (items, items[:1], []):
        assert validate_module._near_duplicate_pairs(part) == near_duplicate_pairs(part)
    pairs, skipped = near_duplicate_pairs(items)
    assert len(pairs) > 300 and skipped >= 1


def _same(a, b) -> bool:
    return (torch.equal(a.images, b.images) and torch.equal(a.widths, b.widths) and torch.equal(a.targets, b.targets)
            and torch.equal(a.target_lengths, b.target_lengths)
            and (a.texts, a.languages, a.ids) == (b.texts, b.languages, b.ids))


def test_loader_workers_give_the_batches_of_the_records(tmp_path, tiny_lines_dataset):
    """Workers get arrays instead of record objects; every batch of every epoch stays the same, bit for bit."""
    plain, loaded = _trainer(tmp_path, tiny_lines_dataset, 0), _trainer(tmp_path, tiny_lines_dataset, 2)
    for t in (plain, loaded):
        t.cfg.data.augment_probability = 1.0
        t.build()
    batches = [[(i, epoch) for i in batch] for epoch in (0, 1, 3) for batch in plain._epoch_order(epoch)]
    expected = list(plain._loader(plain.train_ds, batches))
    got = list(loaded._loader(loaded.train_ds, batches))
    assert len(expected) == len(got) == len(batches) and all(map(_same, expected, got))
    assert not _same(expected[0], expected[len(batches) // 3])
    val = [[0, 5], [11]]  # keys without an epoch, as in the validation during training
    assert all(map(_same, plain._loader(plain.val_ds, val), loaded._loader(loaded.val_ds, val)))
    assert plain._loader(plain.train_ds, batches).dataset is plain.train_ds  # no copy without workers


def test_the_form_for_workers_keeps_every_field(tmp_path, tiny_lines_dataset):
    tok = build_standard_vocab()
    part = LineDataset(tiny_lines_dataset, "train", tok, 32, 256)
    odd = ["", "a\u200d", "\U0001f600 x", "\ud800", "\u0c15\u0c4d\u0c37" * 50]
    part.records = [r.model_copy(update={"text": odd[i % 5], "id": f"{odd[i % 5]}{i}"}) for i, r in
                    enumerate(part.records)]
    part.targets = [[], [0], [5, 5, 2**31 - 1], list(range(300))] * 12
    empty = LineDataset(tiny_lines_dataset, "train", tok, 32, 256)
    empty.records, empty.targets = [], []
    whole = ConcatLineDataset([part, empty, part])
    payload = io.BytesIO()
    ForkingPickler(payload).dump(whole.for_workers())
    assert len(payload.getbuffer()) < 60_000  # no worker has to be waited for: a pipe holds 64 KB
    sent = pickle.loads(payload.getbuffer())
    where = [(k, i) for k in (0, 2) for i in range(48)]
    assert len(sent) == len(whole) == 96 and [sent._locate(i) for i in range(96)] == where
    for i in (-1, 96):
        with pytest.raises(IndexError):
            sent._locate(i)
    for i, (r, t) in enumerate(zip(part.records, part.targets, strict=True)):
        assert tuple(sent.parts[2].records[i]) == (r.image, r.text, r.language, r.id)
        assert sent.parts[2].targets[i] == t and all(type(x) is int for x in sent.parts[2].targets[i])
    assert part.records[0].text == "" and isinstance(part.targets, list)  # the original is left alone
    again = whole.for_workers().for_workers()  # the trainer keeps only the compact form and loads from it
    assert [tuple(p.records[i]) for p in again.parts for i in range(len(p))] == [
        tuple(p.records[i]) for p in sent.parts for i in range(len(p))]
    assert [p.targets[i] for p in again.parts for i in range(len(p))] == [t for _ in range(2) for t in part.targets]
