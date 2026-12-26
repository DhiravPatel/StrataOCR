"""Deployment model bundles (T-026): active models only, relocatable, verifiable, servable read-only."""

from __future__ import annotations

import os
import shutil
import stat

import pytest

from strataocr.core.errors import IntegrityError, ValidationFailed
from strataocr.registry.bundle import MANIFEST, create_bundle, verify_bundle
from strataocr.registry.registry import ModelRegistry


def _make_read_only(root):
    for p in [root, *root.rglob("*")]:
        mode = stat.S_IMODE(p.stat().st_mode)
        os.chmod(p, mode & ~0o222)


def _make_writable(root):
    for p in [root, *root.rglob("*")]:
        os.chmod(p, stat.S_IMODE(p.stat().st_mode) | 0o200)


def test_bundle_is_relocatable_read_only_and_tamper_evident(tiny_models, tmp_path):
    src = ModelRegistry(tiny_models["artifacts"])
    active = {r["family"]: r["version"] for r in src.list() if r["active"]}
    m = create_bundle(tiny_models["artifacts"], tmp_path / "b1")
    assert {x["family"]: x["version"] for x in m["models"]} == active
    assert verify_bundle(tmp_path / "b1")["ok"]

    # relocate: paths in the bundle registry are relative, so a copy elsewhere still resolves
    moved = tmp_path / "elsewhere" / "artifacts"
    shutil.copytree(tmp_path / "b1", moved)
    reg = ModelRegistry(moved)
    for fam, ver in active.items():
        assert reg.active(fam)["artifact_dir"].startswith(str(moved.resolve()))
    # verification never rewrites the registry (no WAL conversion): still OK after the registry was opened
    assert verify_bundle(moved)["ok"]

    # read-only mount: served without writing
    _make_read_only(moved)
    try:
        ro = ModelRegistry(moved)
        assert ro.read_only
        assert {r["family"] for r in ro.list() if r["active"]} == set(active)
        assert verify_bundle(moved)["ok"]
    finally:
        _make_writable(moved)

    # tampering, extra files and missing files are detected
    victim = next(p for p in (moved / "models").rglob("*") if p.is_file() and p.suffix == ".json")
    victim.write_text(victim.read_text() + " ")
    with pytest.raises(IntegrityError, match="changed"):
        verify_bundle(moved)
    (tmp_path / "b1" / "models" / "stray.txt").write_text("x")
    with pytest.raises(IntegrityError, match="unexpected"):
        verify_bundle(tmp_path / "b1")
    (tmp_path / "b1" / MANIFEST).unlink()
    with pytest.raises(IntegrityError):
        verify_bundle(tmp_path / "b1")


def test_bundle_refuses_non_empty_target_and_unknown_family(tiny_models, tmp_path):
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "x").write_text("x")
    with pytest.raises(ValidationFailed, match="not empty"):
        create_bundle(tiny_models["artifacts"], tmp_path / "t")
    with pytest.raises(ValidationFailed, match="no active model"):
        create_bundle(tiny_models["artifacts"], tmp_path / "u", ["strataocr-nonexistent"])


def test_registry_content_changes_are_detected(tiny_models, tmp_path):
    import sqlite3

    create_bundle(tiny_models["artifacts"], tmp_path / "b")
    with sqlite3.connect(tmp_path / "b" / "registry.sqlite") as c:
        c.execute("UPDATE model_versions SET status='stable'")  # an unaudited promotion inside the bundle
    with pytest.raises(IntegrityError, match="registry content"):
        verify_bundle(tmp_path / "b")


def test_corrupt_registry_or_manifest_is_an_integrity_error(tiny_models, tmp_path):
    create_bundle(tiny_models["artifacts"], tmp_path / "b")
    (tmp_path / "b" / "registry.sqlite").write_bytes(b"not a database" * 100)
    with pytest.raises(IntegrityError, match="unreadable"):
        verify_bundle(tmp_path / "b")
    for bad in ("null", "[]", "{", '{"format": 1, "files": [], "models": {}, "registry": 3}'):
        (tmp_path / "b" / MANIFEST).write_text(bad)
        with pytest.raises(IntegrityError):
            verify_bundle(tmp_path / "b")


def test_the_active_word_counts_are_shipped_and_checked(tiny_models, tmp_path):
    import json

    from strataocr.core.hashing import sha256_file
    from strataocr.pipeline.ocr import OCRPipeline
    from strataocr.recognition.word_counts import FORMAT, activate_counts, active_counts, counts_dir

    src = tmp_path / "artifacts"
    shutil.copytree(tiny_models["artifacts"], src)
    counts = counts_dir(src, "tiny-v1")
    counts.mkdir(parents=True)
    (counts / "en.tsv").write_text("the\t5\ncat\t1\n", encoding="utf-8")
    (counts / "counts.json").write_text(json.dumps(
        {"format": FORMAT, "files": {"en": {"sha256": sha256_file(counts / "en.tsv")}}}), encoding="utf-8")
    assert create_bundle(src, tmp_path / "without")["word_counts"] is None  # not active: not shipped
    assert not (tmp_path / "without/word-counts").exists()

    activate_counts(src, "tiny-v1")
    out = tmp_path / "with"
    assert create_bundle(src, out)["word_counts"] == "tiny-v1" == active_counts(out)
    assert verify_bundle(out)["ok"]
    assert OCRPipeline.from_registry(out, device="cpu").cfg.word_counts == "tiny-v1"

    (out / "word-counts/active.json").unlink()
    with pytest.raises(IntegrityError, match="missing"):
        verify_bundle(out)
