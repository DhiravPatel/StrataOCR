"""A training start may reuse a passed full validation, but only while nothing it depends on has changed (ADR-0048)."""

import json
import os
import shutil
import subprocess
import sys

import pytest
import yaml

import strataocr.data.validation_memory as memory
from strataocr.cli.main import main
from strataocr.core import dirstat
from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_file, sha256_json
from strataocr.data import validate as validator
from strataocr.data.validate import ValidationReport, validate_dataset
from strataocr.data.validation_memory import StartChecks
from tests.conftest import REPO

COMMERCIAL = "training-commercial"


@pytest.fixture()
def full_checks(monkeypatch):
    """The full validations that ran. The files of the fixtures are seconds old, so the waiting time is lifted."""
    calls = []

    def counted(path, **kwargs):
        calls.append(kwargs)
        return validate_dataset(path, **kwargs)

    monkeypatch.setattr(memory, "validate_dataset", counted)
    monkeypatch.setattr(memory, "SETTLED_NS", -(10**13))
    return calls


@pytest.fixture()
def dataset(copy_dataset):
    """A dataset whose report has warnings: one image occurs twice."""
    ann = copy_dataset.parent / "train.jsonl"
    rows = ann.read_text("utf-8").splitlines(keepends=True)
    ann.write_text("".join([*rows, json.dumps({**json.loads(rows[0]), "id": "again"}) + "\n"]), "utf-8")
    _edit_manifest(copy_dataset, lambda m: m["splits"]["train"].update(sha256=sha256_file(ann), count=len(rows) + 1))
    return copy_dataset


def _edit_manifest(manifest, change) -> None:
    doc = yaml.safe_load(manifest.read_text("utf-8"))
    change(doc)
    manifest.write_text(yaml.safe_dump(doc, allow_unicode=True), "utf-8")


def _start(manifest, art, purpose=COMMERCIAL, **kw):
    kw = {"verify_images": True, **kw}
    return StartChecks([manifest], purpose=purpose, artifacts=art, **kw).check(manifest)


def _files(art):
    return sorted((art / memory.FOLDER).glob("*")) if (art / memory.FOLDER).is_dir() else []


def _image(manifest):
    row = json.loads((manifest.parent / "train.jsonl").read_text("utf-8").splitlines()[5])
    return manifest.parent / row["image"]


def test_an_unchanged_dataset_is_not_read_again(tmp_path, dataset, full_checks, capsys):
    art = tmp_path / "art"
    first, how = _start(dataset, art)
    assert how["mode"] == "full" and how["remembered"] and how["why"] == "no full check is remembered"
    assert first.passed and "duplicate_image" in {i.code for i in first.warnings}
    again, reused = _start(dataset, art)
    assert reused["mode"] == "reused" and reused["last_full_check"] == how["last_full_check"]
    assert len(full_checks) == 1
    # the same report, warnings included
    assert again.to_dict() == json.loads(json.dumps(first.to_dict()))
    assert again.to_dict() == json.loads(json.dumps(validate_dataset(dataset).to_dict()))
    lines = capsys.readouterr().out.splitlines()
    assert "validated in full" in lines[0] and "unchanged since the full validation of" in lines[1]
    assert all(f"passed, {first.to_dict()['warning_count']} warnings" in line for line in lines)
    file, = _files(art)
    assert file.stat().st_size < 20_000
    assert not [p for p in dataset.parent.rglob("*") if memory.FOLDER in str(p)]  # nothing is written to the dataset


# ------------------------------------------------------------------------------------------- what makes it void
def _manifest_bytes(m, mp):
    m.write_text(m.read_text("utf-8") + "# a comment\n", "utf-8")


def _annotations(m, mp):
    ann = m.parent / "test.jsonl"
    rows = ann.read_text("utf-8").splitlines(keepends=True)
    ann.write_text("".join([rows[1], rows[0], *rows[2:]]), "utf-8")
    _edit_manifest(m, lambda d: d["splits"]["test"].update(sha256=sha256_file(ann)))


def _annotations_only(m, mp):
    ann = m.parent / "validation.jsonl"
    ann.write_bytes(ann.read_bytes() + b"\n")


def _annotations_linked(m, mp):
    ann = m.parent / "test.jsonl"
    ann.rename(m.parent / "real.jsonl")
    ann.symlink_to("real.jsonl")


def _size(m, mp):
    s = os.stat(_image(m))
    _image(m).write_bytes(_image(m).read_bytes() + b"\0")
    os.utime(_image(m), ns=(s.st_atime_ns, s.st_mtime_ns))


def _content_with_old_mtime(m, mp):
    s = os.stat(_image(m))
    data = bytearray(_image(m).read_bytes())
    data[-20] ^= 1
    _image(m).write_bytes(data)
    os.utime(_image(m), ns=(s.st_atime_ns, s.st_mtime_ns))
    now = os.stat(_image(m))
    assert (now.st_size, now.st_mtime_ns, now.st_ino) == (s.st_size, s.st_mtime_ns, s.st_ino)


def _mtime(m, mp):
    s = os.stat(_image(m))
    os.utime(_image(m), ns=(s.st_atime_ns, s.st_mtime_ns + 1))


def _ctime(m, mp):
    before = os.stat(_image(m))
    os.chmod(_image(m), 0o600)
    now = os.stat(_image(m))
    assert before.st_ctime_ns != now.st_ctime_ns and before.st_mtime_ns == now.st_mtime_ns


def _inode(m, mp):
    copy = _image(m).with_name("copy.tmp")
    shutil.copy2(_image(m), copy)
    os.replace(copy, _image(m))


def _missing(m, mp):
    _image(m).unlink()


def _renamed(m, mp):
    _image(m).rename(_image(m).with_name("other.png"))


def _swapped(m, mp):
    """Two images change places: every inode, size and time is still there, under another name."""
    a, b = _image(m), _image(m).with_name(json.loads((m.parent / "train.jsonl").read_text("utf-8").splitlines()[6])[
        "image"].rpartition("/")[2])
    a.rename(a.with_name("x"))
    b.rename(a)
    a.with_name("x").rename(b)


def _image_linked(m, mp):
    target = m.parent / "elsewhere.png"
    _image(m).rename(target)
    _image(m).symlink_to(target)


def _folder_linked(m, mp):
    (m.parent / "images" / "train").rename(m.parent / "images" / "moved")
    (m.parent / "images" / "train").symlink_to("moved")


def _outer_folder_linked(m, mp):
    (m.parent / "images").rename(m.parent / "moved")
    (m.parent / "images").symlink_to("moved")


def _limits(m, mp):
    mp.setattr(validator, "MAX_SIDE", validator.MAX_SIDE - 1)


def _pillow_limit(m, mp):
    from PIL import ImageFile

    mp.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)


def _validator_source(m, mp):
    mp.setattr(memory, "_LOADED_SOURCE", "0" * 64)


def _unreadable_source(m, mp):
    mp.setattr(memory, "_LOADED_SOURCE", None)


def _library(m, mp):
    libraries = {**memory._libraries(), "pillow": "0.1"}
    mp.setattr(memory, "_libraries", lambda: libraries)


@pytest.mark.parametrize(("change", "why", "passes", "remembered"), [
    (_manifest_bytes, "the manifest changed", True, True),
    (_annotations, "the manifest changed", True, True),
    (_annotations_only, "validation.jsonl changed", False, False),
    (_annotations_linked, "symbolic links", True, False),
    (_size, "files in images/train changed", False, False),
    (_content_with_old_mtime, "files in images/train changed", False, False),
    (_mtime, "files in images/train changed", True, True),
    (_ctime, "files in images/train changed", True, True),
    (_inode, "files in images/train changed", True, True),
    (_missing, "files in images/train changed", False, False),
    (_renamed, "files in images/train changed", False, False),
    (_swapped, "files in images/train changed", False, False),
    (_image_linked, "files in images/train changed", True, False),
    (_folder_linked, "Error", True, False),
    (_outer_folder_linked, "Error", True, False),
    (_limits, "no full check is remembered", True, True),
    (_pillow_limit, "no full check is remembered", True, True),
    (_validator_source, "the validator changed", True, False),  # the files on disk are not the code that ran
    (_unreadable_source, "the validator changed", True, False),
    (_library, "the libraries changed", True, True),
])
def test_every_change_leads_to_a_full_validation(tmp_path, dataset, full_checks, monkeypatch, change, why, passes,
                                                 remembered):
    art = tmp_path / "art"
    assert _start(dataset, art)[1]["remembered"] and _start(dataset, art)[1]["mode"] == "reused"
    change(dataset, monkeypatch)
    report, how = _start(dataset, art)
    assert how["mode"] == "full" and len(full_checks) == 2, how
    assert why in how["why"], how
    assert report.passed is passes and how.get("remembered", False) is remembered, how
    assert report.to_dict() == validate_dataset(dataset).to_dict()
    # A start uses the new result only if that one was remembered; a stale one is never used.
    assert _start(dataset, art)[1]["mode"] == ("reused" if remembered else "full")


def test_other_purposes_and_unchecked_images_do_not_share_a_result(tmp_path, dataset, full_checks):
    art = tmp_path / "art"
    _start(dataset, art)
    assert _start(dataset, art, purpose="training-research")[1]["mode"] == "full"
    assert len(_files(art)) == 2
    report, how = _start(dataset, art, verify_images=False)
    assert report.passed and how == {"mode": "without images", "last_full_check": None}
    assert full_checks[-1]["verify_images"] is False and len(_files(art)) == 2
    assert _start(dataset, tmp_path / "other")[1]["mode"] == "full"


def test_checks_without_images_are_not_remembered(tmp_path, dataset, full_checks):
    _start(dataset, tmp_path / "art", verify_images=False)
    assert not _files(tmp_path / "art") and _start(dataset, tmp_path / "art")[1]["mode"] == "full"


def test_moved_data_is_checked_again(tmp_path, dataset, full_checks):
    art = tmp_path / "art"
    _edit_manifest(dataset, lambda d: d.update(root="link"))
    (dataset.parent / "link").symlink_to(".")
    assert _start(dataset, art)[1]["remembered"]
    copy = tmp_path / "copy"
    shutil.copytree(dataset.parent, copy, symlinks=True)
    (dataset.parent / "link").unlink()
    (dataset.parent / "link").symlink_to(copy)
    assert _start(dataset, art)[1]["why"] == "the data moved"
    assert _start(copy / "manifest.yaml", art)[1]["why"] == "no full check is remembered"


def test_files_written_by_finder_do_not_matter_but_other_new_files_do(tmp_path, dataset, full_checks):
    art = tmp_path / "art"
    _start(dataset, art)
    _image(dataset).with_name(".DS_Store").write_bytes(b"x")
    assert _start(dataset, art)[1]["mode"] == "reused"
    _image(dataset).with_name("new.png").write_bytes(b"x")
    assert _start(dataset, art)[1]["mode"] == "full"


@pytest.mark.parametrize("name", [".hidden.png", "a/../b.png", "./b.png"])
def test_images_with_unusual_names_are_never_remembered(tmp_path, dataset, full_checks, name):
    root, ann = dataset.parent, dataset.parent / "test.jsonl"
    rows = [json.loads(x) for x in ann.read_text("utf-8").splitlines()]
    (root / "a").mkdir()
    shutil.copy(root / rows[0]["image"], root / name)
    rows[0]["image"] = name
    ann.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    _edit_manifest(dataset, lambda d: d["splits"]["test"].update(sha256=sha256_file(ann)))
    for _ in range(2):
        report, how = _start(dataset, tmp_path / "art")
        assert report.passed and how["mode"] == "full" and not how["remembered"], how


# ------------------------------------------------------------------------------------------- licence and failures
def _unverified(doc):
    doc["license"]["verified"] = False


def _with_checksum(content):
    content.pop("sha256", None)
    return {**content, "sha256": sha256_json(content)}


@pytest.mark.parametrize("forged", [False, True])
def test_a_licence_that_is_no_longer_verified_blocks_remembered_images(tmp_path, dataset, full_checks, forged):
    """Even a memory file rewritten to fit the new manifest does not help: the licence is not taken from it."""
    art = tmp_path / "art"
    _start(dataset, art)
    _edit_manifest(dataset, _unverified)
    if forged:
        file, = _files(art)
        content = json.loads(file.read_text("utf-8"))
        content["manifest_sha256"] = sha256_file(dataset)
        file.write_text(json.dumps(_with_checksum(content)), "utf-8")
    report, how = _start(dataset, art)
    assert not report.passed and {i.code for i in report.errors} == {"license_rejected"}
    assert report.license["allowed"] is False and how["mode"] == "license only"
    assert len(full_checks) == 1  # refused at once
    assert not _start(dataset, art, full=True)[0].passed


def test_the_licence_policy_is_asked_at_every_start(tmp_path, dataset, full_checks, monkeypatch):
    art = tmp_path / "art"
    _start(dataset, art)
    monkeypatch.setattr("strataocr.data.license_policy.KNOWN_PERMISSIVE", set())
    assert not _start(dataset, art)[0].passed


def test_a_failed_validation_is_not_remembered(tmp_path, dataset, full_checks):
    _image(dataset).write_bytes(b"no image")
    for _ in range(2):
        report, how = _start(dataset, tmp_path / "art")
        assert not report.passed and how["mode"] == "full"
    assert not _files(tmp_path / "art")


def test_a_full_validation_can_be_forced_and_its_failure_ends_the_reuse(tmp_path, dataset, full_checks, monkeypatch):
    art = tmp_path / "art"
    _start(dataset, art)
    report, how = _start(dataset, art, full=True)
    assert how["mode"] == "full" and how["why"] == "a full validation was asked for" and how["remembered"]
    assert len(full_checks) == 2 and _start(dataset, art)[1]["mode"] == "reused"

    def bad_disk(path, **kwargs):  # bytes went bad without a write: no size, time or inode shows it
        report = ValidationReport(str(path))
        report.add("error", "checksum_mismatch", "x")
        return report

    with monkeypatch.context() as m:
        m.setattr(memory, "validate_dataset", bad_disk)
        assert not _start(dataset, art, full=True)[0].passed
    assert _start(dataset, art)[1]["mode"] == "full"


@pytest.mark.parametrize("command_line", [False, True])
def test_a_full_validation_that_breaks_off_ends_the_reuse(tmp_path, dataset, full_checks, monkeypatch, command_line):
    """A bad sector raises an error and changes no time stamp. The next start must not call the dataset unchanged."""
    art = tmp_path / "art"
    _start(dataset, art)

    def bad_sector(path, **kwargs):
        raise OSError(5, "Input/output error")

    with monkeypatch.context() as m:
        m.setattr(memory, "validate_dataset", bad_sector)
        assert _start(dataset, art)[1]["mode"] == "reused"
        with pytest.raises(OSError, match="Input/output error"):
            if command_line:
                main(["--artifacts", str(art), "dataset", "validate", str(dataset)])
            else:
                _start(dataset, art, full=True)
    assert not _files(art) and _start(dataset, art)[1]["mode"] == "full"


def test_a_forced_full_validation_looks_at_the_images_whatever_the_config_says(tmp_path, dataset, full_checks):
    _image(dataset).write_bytes(b"no image")
    assert _start(dataset, tmp_path / "art", verify_images=False)[0].passed
    report, how = _start(dataset, tmp_path / "art", verify_images=False, full=True)
    assert not report.passed and how["mode"] == "full"


def test_a_folder_in_place_of_the_memory_file_does_not_hide_a_failure(tmp_path, dataset, full_checks):
    art = tmp_path / "art"
    _start(dataset, art)
    file, = _files(art)
    file.unlink()
    file.mkdir()
    _image(dataset).write_bytes(b"no image")
    assert not _start(dataset, art)[0].passed
    assert main(["--artifacts", str(art), "dataset", "validate", str(dataset)]) == 3


def test_a_verdict_on_another_manifest_is_not_remembered(tmp_path, dataset, full_checks, monkeypatch):
    """The manifest was replaced while it was read and then put back, with a clock that was set back meanwhile."""
    counted = memory.validate_dataset

    def busy(path, **kwargs):
        report = counted(path, **kwargs)
        report.manifest_sha256 = "0" * 64
        return report

    monkeypatch.setattr(memory, "validate_dataset", busy)
    how = _start(dataset, tmp_path / "art")[1]
    assert how["not_remembered_because"] == "the manifest changed during the check" and not _files(tmp_path / "art")


def test_dataset_validate_never_reuses_and_its_failure_ends_the_reuse(tmp_path, dataset, full_checks, capsys):
    art = tmp_path / "art"
    _start(dataset, art)
    _start(dataset, art, purpose="training-research")
    argv = ["--artifacts", str(art), "dataset", "validate", str(dataset)]
    before = [f.read_bytes() for f in _files(art)]
    assert main(argv) == 0 and [f.read_bytes() for f in _files(art)] == before
    s = os.stat(_image(dataset))
    _content_with_old_mtime(dataset, None)
    assert main(argv) == 3 and not _files(art)
    assert "checksum_mismatch" in capsys.readouterr().out and s.st_size == os.stat(_image(dataset)).st_size


def test_only_trainings_know_the_memory():
    users = {str(p.relative_to(REPO / "strataocr")) for p in (REPO / "strataocr").rglob("*.py")
             if "validation_memory" in p.read_text("utf-8")}
    assert users == {"data/validation_memory.py", "training/recognition.py", "training/detection.py",
                     "cli/main.py"}  # the CLI only forgets


# ------------------------------------------------------------------------------------------- the memory file
def _edit(file, change, checksum):
    content = json.loads(file.read_text("utf-8"))
    change(content)
    file.write_text(json.dumps(_with_checksum(content) if checksum else content), "utf-8")


def _set(key, value):
    return lambda content: content.update({key: value})


def _other_digest(content):
    content["folders"]["images/train"]["sha256"] = "0" * 64


def _replace_by(make):
    def tamper(file):
        file.unlink()
        make(file)
    return tamper


TAMPERED = {
    "truncated": lambda f: f.write_bytes(f.read_bytes()[:-40]),
    "empty": lambda f: f.write_bytes(b""),
    "one byte": lambda f: f.write_bytes(f.read_bytes().replace(b'"duplicate_image"', b'"duplicate_imagf"', 1)),
    "not text": lambda f: f.write_bytes(b"\xff\xfe\x00\x01" * 50),
    "a list": lambda f: f.write_text("[1, 2]"),
    "deeply nested": lambda f: f.write_text("[" * 200_000),
    "too large": lambda f: f.write_bytes(b" " * (memory.MAX_FILE_BYTES + 5)),
    "edited": lambda f: _edit(f, _other_digest, False),
    "warnings removed": lambda f: _edit(f, _set("warnings", []), False),
    "no checksum": lambda f: _edit(f, lambda c: c.pop("sha256"), False),
    "other format": lambda f: _edit(f, _set("format", 2), True),
    "older format": lambda f: _edit(f, _set("format", 0), True),
    "unknown field": lambda f: _edit(f, _set("extra", 1), True),
    "missing field": lambda f: _edit(f, lambda c: c.pop("folders"), True),
    "wrong type": lambda f: _edit(f, _set("folders", {"images/train": 5}), True),
    "no folders": lambda f: _edit(f, _set("folders", {}), True),
    "other digest": lambda f: _edit(f, _other_digest, True),
    "outside the data": lambda f: _edit(f, _set("folders", {"../x": {"files": 1, "sha256": "0" * 64}}), True),
    "a folder": _replace_by(lambda f: f.mkdir()),
    "a pipe": _replace_by(os.mkfifo),
    "a link": lambda f: (f.rename(f.with_name("real")), f.symlink_to("real")),
}


@pytest.mark.parametrize("name", TAMPERED)
def test_a_damaged_or_foreign_memory_file_leads_to_a_full_validation(tmp_path, dataset, full_checks, name):
    art = tmp_path / "art"
    _start(dataset, art)
    file, = _files(art)
    TAMPERED[name](file)
    report, how = _start(dataset, art)
    assert how["mode"] == "full" and report.passed and len(full_checks) == 2, how
    assert "duplicate_image" in {i.code for i in report.warnings}
    # The file is written again, except where a folder is in its place.
    assert how["remembered"] is (name != "a folder")
    assert _start(dataset, art)[1]["mode"] == ("full" if name == "a folder" else "reused")


def test_a_memory_that_cannot_be_written_does_not_stop_a_start(tmp_path, dataset, full_checks):
    (tmp_path / "art").write_text("a file where the folder should be")
    report, how = _start(dataset, tmp_path / "art")
    assert report.passed and how["mode"] == "full" and not how["remembered"] and how["not_remembered_because"]


# ------------------------------------------------------------------------------------------- changes around a check
def test_files_changed_just_before_the_check_are_not_remembered(tmp_path, dataset, full_checks, monkeypatch):
    """Their time stamps might be too coarse to show a second change."""
    monkeypatch.setattr(memory, "SETTLED_NS", 2_000_000_000)
    os.utime(_image(dataset))
    report, how = _start(dataset, tmp_path / "art")
    assert report.passed and not how["remembered"] and "changed during the check or just before" in how[
        "not_remembered_because"]
    assert not _files(tmp_path / "art")


def test_a_file_with_an_old_mtime_but_a_new_ctime_is_not_remembered(tmp_path, dataset, full_checks, monkeypatch):
    monkeypatch.setattr(memory, "SETTLED_NS", 2_000_000_000)
    for p in dataset.parent.rglob("*"):
        os.utime(p, ns=(10**18, 10**18))
    how = _start(dataset, tmp_path / "art")[1]
    assert not how["remembered"] and "changed during the check or just before" in how["not_remembered_because"]


def _touch(m):
    os.utime(_image(m))


def _change_annotations(m):
    _annotations_only(m, None)


@pytest.mark.parametrize("change", [_touch, _change_annotations, lambda m: _manifest_bytes(m, None),
                                    lambda m: _inode(m, None)])
def test_a_change_while_the_check_runs_is_not_remembered(tmp_path, dataset, full_checks, monkeypatch, change):
    counted = memory.validate_dataset

    def busy(path, **kwargs):
        report = counted(path, **kwargs)
        change(dataset)  # after the file was read
        return report

    monkeypatch.setattr(memory, "validate_dataset", busy)
    report, how = _start(dataset, tmp_path / "art")
    assert report.passed and how["mode"] == "full" and not how["remembered"] and not _files(tmp_path / "art")


def _rewrite(m, name):
    data = (m.parent / name).read_bytes()
    (m.parent / name).write_bytes(b"something else")
    (m.parent / name).write_bytes(data)


@pytest.mark.parametrize("name", ["train.jsonl", "manifest.yaml"])
def test_a_file_changed_and_changed_back_during_the_check_is_not_remembered(tmp_path, dataset, full_checks,
                                                                           monkeypatch, name):
    counted = memory.validate_dataset
    monkeypatch.setattr(memory, "SETTLED_NS", 0)  # everything the fixtures wrote is older than the start
    assert _start(dataset, tmp_path / "other")[1]["remembered"]

    def busy(path, **kwargs):
        report = counted(path, **kwargs)
        _rewrite(dataset, name)
        return report

    monkeypatch.setattr(memory, "validate_dataset", busy)
    report, how = _start(dataset, tmp_path / "art")
    assert report.passed and not how["remembered"] and f"{name} changed during the check" in how[
        "not_remembered_because"]


def test_a_validator_edited_while_it_runs_is_not_remembered(tmp_path, dataset, full_checks, monkeypatch):
    monkeypatch.setattr(memory, "_source_sha256", lambda: "1" * 64)
    how = _start(dataset, tmp_path / "art")[1]
    assert how["not_remembered_because"] == "the validator's source files changed" and not _files(tmp_path / "art")


def test_every_module_behind_a_verdict_is_part_of_the_validators_hash(dataset):
    code = ("import sys; from strataocr.data.validate import validate_dataset; "
            "r = validate_dataset(sys.argv[1]); assert r.passed; "
            "print(*(m.__file__ for n, m in sys.modules.items() if n.split('.')[0] == 'strataocr'), sep='\\n')")
    out = subprocess.run([sys.executable, "-c", code, str(dataset)], capture_output=True, text=True, check=True,
                         env={**os.environ, "PYTHONPATH": str(REPO)}).stdout
    loaded = {line.split("/strataocr/")[-1] for line in out.split()}
    assert "data/license_policy.py" in loaded and "data/dedup.py" in loaded
    assert loaded | {"core/dirstat.py", "data/validation_memory.py"} == set(memory.SOURCES)


# ------------------------------------------------------------------------------------------- reading a folder
@pytest.fixture()
def folder(tmp_path):
    d = tmp_path / "many"
    d.mkdir()
    for i in range(300):
        (d / ("n" * (i % 40) + f"{i}.png")).write_bytes(b"x" * (i % 7))
    for name in ("কখ.png", "é", "a b", "x" * 200):
        (d / name).write_bytes(b"12345")
    (d / ".DS_Store").write_bytes(b"1")
    (d / ".a").mkdir()
    (d / "sub").mkdir()
    (d / "link").symlink_to("a b")
    (d / "gone").symlink_to("nowhere")
    os.utime(d / "a b", ns=(10**18 + 7, 10**18 + 123456789))
    return d


def _entries(folder):
    fd = os.open(folder, os.O_RDONLY)
    try:
        return [e for records in dirstat.read_directory(fd) for e in dirstat.decode(records)]
    finally:
        os.close(fd)


@pytest.mark.parametrize("bulk", [True, False])
def test_reading_a_folder_agrees_with_lstat(folder, monkeypatch, bulk):
    if bulk:
        if sys.platform != "darwin":
            pytest.skip("getattrlistbulk is a macOS system call")
        assert dirstat._getattrlistbulk is not None
        monkeypatch.setattr(dirstat, "_BUFFER", 4096)  # many calls
    else:
        monkeypatch.setattr(dirstat, "_getattrlistbulk", None)
    found = {os.fsdecode(e.name): e for e in _entries(folder)}
    assert set(found) == {n for n in os.listdir(folder) if not n.startswith(".")} and len(found) == 307
    for name, e in found.items():
        s = os.lstat(folder / name)
        regular = name not in ("sub", "link", "gone")
        assert (e.regular, e.mtime_ns, e.ctime_ns, e.inode) == (regular, s.st_mtime_ns, s.st_ctime_ns, s.st_ino), name
        assert e.size == (s.st_size if regular else 0)
    assert found["a b"].mtime_ns == 10**18 + 123456789
    state = memory._folder_state(folder.parent, "many")
    assert state == memory._folder_state(folder.parent, "many")


def test_a_portable_listing_gives_the_same_protection(tmp_path, dataset, full_checks, monkeypatch):
    monkeypatch.setattr(dirstat, "_getattrlistbulk", None)
    assert _start(dataset, tmp_path / "art")[1]["remembered"]
    assert _start(dataset, tmp_path / "art")[1]["mode"] == "reused"
    _ctime(dataset, None)
    assert _start(dataset, tmp_path / "art")[1]["mode"] == "full"


def test_a_failed_system_call_leads_to_a_full_validation(tmp_path, dataset, full_checks, monkeypatch):
    _start(dataset, tmp_path / "art")
    monkeypatch.setattr(dirstat, "_getattrlistbulk", lambda *a: -1)
    report, how = _start(dataset, tmp_path / "art")
    assert report.passed and how["mode"] == "full" and not how["remembered"] and "OSError" in how["why"]


# ------------------------------------------------------------------------------------------- trainings
def _stop_at(trainer, step):
    class Stop:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        @property
        def stop(self):
            return trainer.step >= step

    return Stop


def _recognizer(tmp_path, manifest):
    from strataocr.training.config import RecognitionTrainConfig
    from strataocr.training.recognition import RecognitionTrainer

    return RecognitionTrainer, RecognitionTrainConfig.model_validate({
        "experiment": {"name": "rec-memory", "seed": 3, "output_dir": str(tmp_path / "exp"),
                       "artifact_root": str(tmp_path / "art"), "smoke_test": True},
        "model": {"channels": [8, 8, 8, 8], "hidden_size": 16, "sequence_layers": 1, "dropout": 0.0},
        "tokenizer": {"vocabulary": str(REPO / "configs/recognition/vocab-v1.json")},
        "data": {"train_manifest": str(manifest), "validation_manifest": str(manifest), "batch_size": 8},
        "training": {"epochs": 2, "max_steps": 4, "warmup_steps": 1, "log_interval_steps": 100,
                     "eval_interval_steps": 100, "checkpoint_interval_steps": 100, "device": "cpu"}})


def _detector(tmp_path, manifest):
    from strataocr.training.detection import DetectionTrainConfig, DetectionTrainer

    return DetectionTrainer, DetectionTrainConfig.model_validate({
        "experiment": {"name": "det-memory", "seed": 3, "output_dir": str(tmp_path / "exp"),
                       "artifact_root": str(tmp_path / "art"), "smoke_test": True},
        "model": {"channels": [8, 8, 8, 8, 8], "fpn_channels": 8},
        "data": {"train_manifest": str(manifest), "validation_manifest": str(manifest), "crop_size": 128,
                 "batch_size": 2, "max_validation_pages": 1},
        "training": {"epochs": 2, "max_steps": 4, "warmup_steps": 1, "log_interval_steps": 100,
                     "eval_interval_steps": 100, "checkpoint_interval_steps": 100, "device": "cpu"},
        "evaluation": {"max_side": 320}})


@pytest.mark.parametrize("kind", ["recognition", "detection"])
def test_a_resumed_run_reuses_the_check_and_says_so(tmp_path, tiny_lines_dataset, tiny_pages_dataset, full_checks,
                                                   monkeypatch, kind):
    source = tiny_lines_dataset if kind == "recognition" else tiny_pages_dataset
    shutil.copytree(source.parent, tmp_path / "data")
    manifest = tmp_path / "data" / "manifest.yaml"
    trainer_class, cfg = (_recognizer if kind == "recognition" else _detector)(tmp_path, manifest)

    def checks(run_dir):
        reports = json.loads((run_dir / "dataset_validation.json").read_text("utf-8"))
        assert len(reports) == 2 and all(r["passed"] and r["stats"]["splits"] for r in reports.values())
        return [r["check"] for r in reports.values()]

    trainer = trainer_class(cfg, repo_root=REPO)
    with monkeypatch.context() as m:
        m.setattr(f"strataocr.training.{kind}._StopFlag", _stop_at(trainer, 2))
        first = trainer.train()
    assert first.status == "interrupted" and len(full_checks) == 1
    before = checks(first.run_dir)
    assert {c["mode"] for c in before} == {"full"}
    refs = trainer.dataset_refs

    again = trainer_class(cfg, repo_root=REPO, run_dir=first.run_dir)
    result = again.train(resume=True)
    assert result.status == "completed" and result.steps == 4 and len(full_checks) == 1
    after = checks(first.run_dir)
    assert {c["mode"] for c in after} == {"reused"}
    assert {c["last_full_check"] for c in after} == {c["last_full_check"] for c in before}
    assert again.dataset_refs == refs

    forced = trainer_class(cfg, repo_root=REPO, full_validation=True)
    assert forced.config_sha == trainer.config_sha  # the option must not stop a run from resuming
    forced.build()
    assert len(full_checks) == 2

    _edit_manifest(manifest, _unverified)
    with pytest.raises(ValidationFailed, match="license.verified is false|failed validation"):
        trainer_class(cfg, repo_root=REPO, run_dir=first.run_dir).train(resume=True)
    assert len(full_checks) == 2


def test_the_command_line_can_force_a_full_validation(tmp_path, copy_dataset, full_checks, capsys):
    _, cfg = _recognizer(tmp_path, copy_dataset)
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), "utf-8")
    argv = ["train", "--config", str(path), "--dry-run"]
    for extra, total in (([], 1), ([], 1), (["--full-validation"], 2)):
        assert main([*argv, *extra]) == 0 and len(full_checks) == total
    assert capsys.readouterr().out.count("validated in full") == 2
