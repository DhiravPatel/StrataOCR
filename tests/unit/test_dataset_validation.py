import json

import yaml

from strataocr.core.hashing import sha256_file
from strataocr.data.validate import validate_dataset


def codes(report):
    return {i.code for i in report.errors}


def rewrite_split(manifest_path, split, mutate):
    root = manifest_path.parent
    ann = root / f"{split}.jsonl"
    recs = [json.loads(l) for l in ann.read_text("utf-8").splitlines()]
    recs = mutate(recs)
    ann.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), "utf-8")
    m = yaml.safe_load(manifest_path.read_text("utf-8"))
    m["splits"][split]["sha256"] = sha256_file(ann)
    m["splits"][split]["count"] = len(recs)
    manifest_path.write_text(yaml.safe_dump(m, allow_unicode=True), "utf-8")


def test_generated_dataset_passes(tiny_lines_dataset):
    rep = validate_dataset(tiny_lines_dataset)
    assert rep.passed, [i.to_dict() for i in rep.errors]
    assert rep.stats["splits"]["train"]["records"] == 48


def test_annotation_checksum_mismatch(copy_dataset):
    ann = copy_dataset.parent / "train.jsonl"
    ann.write_text(ann.read_text("utf-8") + "\n", "utf-8")
    assert "checksum_mismatch" in codes(validate_dataset(copy_dataset))


def test_image_tamper_detected(copy_dataset):
    rec = json.loads((copy_dataset.parent / "train.jsonl").read_text("utf-8").splitlines()[0])
    img = copy_dataset.parent / rec["image"]
    data = bytearray(img.read_bytes())
    data[-20] ^= 0xFF
    img.write_bytes(bytes(data))
    assert codes(validate_dataset(copy_dataset)) & {"checksum_mismatch", "image_invalid"}


def test_corrupt_image_detected(copy_dataset):
    def mutate(recs):
        img = copy_dataset.parent / recs[0]["image"]
        img.write_bytes(b"\x89PNG\r\n\x1a\nnot really a png")
        recs[0]["sha256"] = sha256_file(img)
        return recs

    rewrite_split(copy_dataset, "train", mutate)
    assert "image_invalid" in codes(validate_dataset(copy_dataset))


def test_leakage_between_splits(copy_dataset):
    test_rec = json.loads((copy_dataset.parent / "test.jsonl").read_text("utf-8").splitlines()[0])

    def mutate(recs):
        leaked = dict(test_rec)
        leaked["id"] = "train-leak"
        return recs + [leaked]

    rewrite_split(copy_dataset, "train", mutate)
    c = codes(validate_dataset(copy_dataset))
    assert "leakage_image" in c and "leakage_text" in c


def test_path_traversal_in_record(copy_dataset):
    def mutate(recs):
        recs[0]["image"] = "../../etc/passwd"
        return recs

    rewrite_split(copy_dataset, "train", mutate)
    assert "path_traversal" in codes(validate_dataset(copy_dataset))


def test_bad_label_and_language(copy_dataset):
    def mutate(recs):
        recs[0]["text"] = "é "
        recs[1]["language"] = "ml"
        return recs

    rewrite_split(copy_dataset, "train", mutate)
    c = codes(validate_dataset(copy_dataset))
    assert {"label_not_nfc", "label_edge_whitespace", "language_undeclared"} <= c


def test_count_and_dimension_mismatch(copy_dataset):
    m = yaml.safe_load(copy_dataset.read_text("utf-8"))
    m["splits"]["validation"]["count"] = 999
    copy_dataset.write_text(yaml.safe_dump(m, allow_unicode=True), "utf-8")

    def mutate(recs):
        recs[0]["width"] += 1
        return recs

    rewrite_split(copy_dataset, "train", mutate)
    c = codes(validate_dataset(copy_dataset))
    assert {"count_mismatch", "dimension_mismatch"} <= c


def test_unverified_license_fails_closed(copy_dataset):
    m = yaml.safe_load(copy_dataset.read_text("utf-8"))
    m["license"]["spdx"] = "UNVERIFIED"
    copy_dataset.write_text(yaml.safe_dump(m, allow_unicode=True), "utf-8")
    rep = validate_dataset(copy_dataset)
    assert not rep.passed and "license_rejected" in codes(rep)


def test_malformed_manifest(tmp_path):
    p = tmp_path / "m.yaml"
    for content in ["- just a list", "dataset: {id: 'x'}", ":::: not yaml ::::", ""]:
        p.write_text(content)
        rep = validate_dataset(p)
        assert not rep.passed and "manifest_invalid" in codes(rep)
