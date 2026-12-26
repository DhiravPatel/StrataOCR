"""A new version of the evaluation set with repaired and reviewed references (ADR-0049)."""

from __future__ import annotations

import hashlib
import json
import urllib.parse
from pathlib import Path

import pytest
import yaml
from PIL import Image

from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.data.manifest import annotation_rows, load_manifest
from strataocr.data.reference_repair import lines_sha256, load_reference_review, repair_references
from strataocr.data.validate import validate_dataset
from strataocr.data.wikisource import ImportReport, write_dataset

ROOT = Path(__file__).resolve().parents[2]
NOTE = ('<ol class="references"><li><span class="mw-cite-backlink">↑</span> <span class="reference-text">'
        'A printed footnote.</span></li></ol>')
PAGES = {  # id: (split, imported lines, rendered page)
    "a": ("validation", ["Not on the scan", "The first page"], f"<p>Not on the scan</p><p>The first page</p>{NOTE}"),
    "b": ("validation", ["The second page"], "<p>The second page</p>"),
    "c": ("test", ["The third page"], f"<p>The third page</p>{NOTE}"),
}


def _cache(root: Path, answer: dict, **params: str) -> None:
    """An answer of the site where the importer looks for it."""
    q = {"format": "json", "formatversion": "2", "maxlag": "5", **params}
    key = hashlib.sha256(("https://en.wikisource.org/w/api.php?" + urllib.parse.urlencode(q)).encode()).hexdigest()
    path = root / "en.wikisource.org" / key[:2] / key
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(answer), encoding="utf-8")


def _cache_page(root: Path, page: str, body: str, revision: int = 7) -> None:
    _cache(root, {"parse": {"revid": revision, "text": f'<div class="pagetext">{body}</div>'}}, action="parse",
           page=f"Page:{page}", prop="text|revid", disablelimitreport="1")


@pytest.fixture
def world(tmp_path):
    source, records = tmp_path / "set", {"validation": [], "test": []}
    for n, (page, (split, lines, body)) in enumerate(PAGES.items()):
        image = source / f"images/en/{page}.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.effect_noise((300, 400), 40 + 30 * n).save(image)
        records[split].append({
            "id": page, "image": f"images/en/{page}.png", "sha256": sha256_file(image), "width": 300, "height": 400,
            "language": "en", "lines": lines,
            "meta": {"cluster": f"en:{page}", "scan_file": page, "page_title": f"Page:{page}", "revision_id": 7,
                     "scan_license": "public domain", "history_url": f"https://en.wikisource.org/{page}"}})
        _cache_page(tmp_path / "cache", page, body)
    _cache(tmp_path / "cache", {"query": {"namespaces": {}}}, action="query", meta="siteinfo|proofreadinfo",
           siprop="namespaces")
    write_dataset(source, records, [ImportReport("en")], "strata-real-unit", "0.2.0")
    return tmp_path


REVIEWED = ["Not on the scan", "The first page", "A printed footnote."]


def _review(**page) -> dict:
    return {"pages": {"a": {"lines_sha256": lines_sha256(REVIEWED), **page}}}


def _repair(world: Path, review: dict) -> Path:
    (world / "review.yaml").write_text(yaml.safe_dump(review), encoding="utf-8")
    return repair_references(world / "set/manifest.yaml", world / "new", "0.3.0", cache=world / "cache",
                             review=world / "review.yaml")


def test_new_version_has_the_footnotes_and_the_review(world):
    before = {p: p.read_bytes() for p in (world / "set").rglob("*") if p.is_file()}
    stamp = {"box": [10, 20, 90, 60], "kind": "stamp", "reason": "stamp of the library"}
    path = _repair(world, _review(ignore=[stamp], remove_lines=[1]))
    assert {p: p.read_bytes() for p in (world / "set").rglob("*") if p.is_file()} == before

    old, new = list(annotation_rows(world / "set/manifest.yaml")), list(annotation_rows(path))
    assert [(r["id"], r["image"], r["sha256"]) for r in new] == [(r["id"], r["image"], r["sha256"]) for r in old]
    a, b, c = new
    assert a["lines"] == ["The first page", "A printed footnote."] and a["ignore"] == [stamp]
    assert a["meta"]["reference_changes"] == {"added": ["A printed footnote."], "removed": ["Not on the scan"]}
    assert b == old[1]
    assert c["lines"] == ["The third page", "A printed footnote."] and "ignore" not in c

    assert validate_dataset(path, purpose="evaluation").passed
    assert not validate_dataset(path, purpose="training-commercial").passed
    was, now = load_manifest(world / "set/manifest.yaml"), load_manifest(path)
    assert (now.dataset.id, now.dataset.version) == ("strata-real-unit", "0.3.0")
    assert now.license.attribution_text.startswith(was.license.attribution_text)
    assert "Changed by StrataOCR" in now.license.attribution_text
    assert now.license.model_copy(update={"attribution_text": was.license.attribution_text}) == was.license
    assert now.scoring is not None and now.scoring.drop_drawn_rules and was.scoring is None
    repaired = json.loads(now.notes)["repaired"]
    assert repaired["from_version"] == "0.2.0" and repaired["review_sha256"] == sha256_file(world / "review.yaml")
    assert repaired["splits"] == {
        "validation": {"pages": 2, "lines_added": 1, "pages_reviewed": 1, "lines_removed": 1,
                       "ignore_regions": {"stamp": 1}},
        "test": {"pages": 1, "lines_added": 1, "pages_reviewed": 0, "lines_removed": 0, "ignore_regions": {}}}
    unreviewed = [x for x in now.known_limitations if "no reviewed pages" in x]
    assert len(unreviewed) == 1 and "test split" in unreviewed[0]


@pytest.mark.parametrize("review, why", [
    ({"pages": {"a": {"lines_sha256": lines_sha256(REVIEWED[:2])}}}, "review the page again"),  # before the footnote
    (_review(remove_lines=[4]), "removes line 4 of 3"),
    (_review(remove_lines=[0]), "start at 1"),
    (_review(remove_lines=[1, 1]), "given once"),
    (_review(remove_lines=[1, 2, 3]), "at least 1 item"),
    (_review(ignore=[{"box": [10, 20, 301, 60], "kind": "stamp", "reason": "stamp"}]), "not on the 300x400 page"),
    (_review(ignore=[{"box": [90, 20, 10, 60], "kind": "stamp", "reason": "stamp"}]), "not a box"),
    (_review(ignore=[{"box": [1, 2, 3, 4], "kind": "stamp"}]), "reason"),
    ({"pages": {"z": {"lines_sha256": "0" * 64}}}, "not in the dataset: z"),
    ({"page": {}}, "cannot use the reference review"),
])
def test_a_review_that_does_not_fit_stops_the_build(world, review, why):
    with pytest.raises(ValidationFailed, match=why):
        _repair(world, review)
    assert not (world / "new").exists()


@pytest.mark.parametrize("body, revision, why", [
    ("<p>The second page</p>", 8, "revision 8, not 7"),
    ("<p>The 2nd page</p>", 7, "lacks or changes a line"),
])
def test_another_text_in_the_cache_stops_the_build(world, body, revision, why):
    _cache_page(world / "cache", "b", body, revision)
    with pytest.raises(ValidationFailed, match=why):
        _repair(world, {"pages": {}})
    assert not (world / "new").exists()


def test_the_source_must_be_an_import_and_the_folder_new(world):
    path = _repair(world, {"pages": {}})
    with pytest.raises(ValidationFailed, match="not empty"):
        _repair(world, {"pages": {}})
    for source, version in ((path, "0.4.0"), (world / "set/manifest.yaml", "0.2.0")):
        with pytest.raises(ValidationFailed, match="must be an imported"):
            repair_references(source, world / "third", version, cache=world / "cache", review=world / "review.yaml")


def test_command_builds_beside_the_imported_version(world, capsys):
    from strataocr.cli.main import main

    (world / "review.yaml").write_text("pages: {}\n", encoding="utf-8")
    assert main(["dataset", "repair-references", "--manifest", str(world / "set/manifest.yaml"), "--version", "0.3.0",
                 "--cache", str(world / "cache"), "--review", str(world / "review.yaml")]) == 0
    assert load_manifest(world / "set-0.3.0/manifest.yaml").dataset.version == "0.3.0"
    assert '"lines_added": 1' in capsys.readouterr().out


def test_validator_refuses_a_region_outside_the_page(world):
    path = world / "set/manifest.yaml"
    row = json.loads((world / "set/test.jsonl").read_text("utf-8"))
    row["ignore"] = [{"box": [0, 0, 10, 401], "kind": "stamp", "reason": "stamp of the library"}]
    (world / "set/test.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    doc = yaml.safe_load(path.read_text("utf-8"))
    assert "scoring" not in doc  # manifests that do not use the field do not get it
    doc["splits"]["test"]["sha256"] = sha256_file(world / "set/test.jsonl")
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    assert [i.code for i in validate_dataset(path, purpose="evaluation").errors] == ["record_invalid"]


def test_the_review_of_the_project_is_well_formed():
    load_reference_review(ROOT / "configs/datasets/wikisource-reference-review.yaml")
