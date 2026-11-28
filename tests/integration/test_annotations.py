"""T-035 / ADR-0022: annotation workflow, history, four-eyes review, explicit fail-closed export.

Uses really trained tiny models (prefill comes from a real OCR result) and the real dataset validator.
"""

from __future__ import annotations

import io
import json
import tarfile
import time

import pytest
from fastapi.testclient import TestClient

from strataocr.api.app import create_app
from strataocr.api.storage import Store
from strataocr.data.manifest import PageRecord, load_manifest
from strataocr.data.validate import validate_dataset
from tests.integration.test_api import make_key, make_settings, page_png, upload, wait_job

API = "/api/v1"


@pytest.fixture(scope="module")
def env(tiny_models, tiny_pages_dataset, tmp_path_factory):
    s = make_settings(tmp_path_factory.mktemp("ann") / "var", tiny_models["artifacts"])
    keys = {r: make_key(s, r) for r in ("admin", "operator", "reviewer", "readonly")}
    keys["reviewer2"] = make_key(s, "reviewer")
    keys["other_ws"] = make_key(s, "admin", workspace="ws-other")
    with TestClient(create_app(s)) as c:
        yield c, s, keys


def ocr_document(c, keys, data: bytes, seed_page: bool = False) -> str:
    """Upload + a real OCR job. ``seed_page``: the tiny test detector finds no text on these pages, so the stored
    result's first page is replaced by a small, clearly synthetic FIXTURE page (words + a spanning table) to
    exercise annotation prefill/export. No OCR quality is asserted from it."""
    doc = upload(c, keys["operator"], data).json()["data"]
    job = c.post(f"{API}/ocr/jobs", headers=keys["operator"], json={"document_id": doc["id"]}).json()["data"]
    assert wait_job(c, keys["operator"], job["id"])["status"] == "succeeded"
    if seed_page:
        from tests.unit.test_annotation_schema import page_result

        store = c.app.state.store
        ws_id = next(k["workspace_id"] for k in store.list_keys() if k["role"] == "operator")
        j = store.get_job(ws_id, job["id"])
        result = store.read_result(ws_id, j)
        fixture = page_result()
        result["pages"][0]["blocks"] = fixture["blocks"]
        store.write_result(ws_id, job["id"], result)
    return doc["id"]


def put(c, h, aid, base, content, comment=None):
    return c.put(
        f"{API}/annotations/{aid}",
        headers=h,
        json={"base_revision": base, "content": content, **({"comment": comment} if comment else {})},
    )


def wait_export(c, h, eid, timeout=120):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        e = c.get(f"{API}/annotations/exports/{eid}", headers=h).json()["data"]
        if e["status"] in ("succeeded", "failed", "deleted"):
            return e
        time.sleep(0.1)
    raise AssertionError("export did not finish")


def test_workflow_history_review_and_fail_closed_export(env, tiny_pages_dataset, tmp_path):
    c, s, k = env
    doc = ocr_document(c, k, page_png(tiny_pages_dataset), seed_page=True)
    # readonly may read but never write
    assert (
        c.post(f"{API}/annotations", headers=k["readonly"], json={"document_id": doc, "page_index": 0}).status_code
        == 403
    )
    r = c.post(f"{API}/annotations", headers=k["operator"], json={"document_id": doc, "page_index": 0})
    assert r.status_code == 201, r.text
    a = r.json()["data"]
    aid, content = a["id"], a["content"]
    assert a["status"] == "draft" and a["revision"] == 1 and a["source_job_id"]
    words = [x for x in content["regions"] if x["level"] == "word"]
    assert words, "prefill must come from the real OCR result"
    # one annotation per page
    assert (
        c.post(f"{API}/annotations", headers=k["operator"], json={"document_id": doc, "page_index": 0}).status_code
        == 409
    )
    # correct a word (revision 2); a stale save is refused; an identical save makes no revision
    words[0]["text"] = "Corrected"
    r = put(c, k["operator"], aid, 1, content, "fix first word")
    assert r.status_code == 200 and r.json()["data"]["revision"] == 2
    assert put(c, k["operator"], aid, 1, content).status_code == 409
    assert put(c, k["operator"], aid, 2, content).json()["data"]["revision"] == 2
    bad = json.loads(json.dumps(content))
    bad["regions"][0]["polygon"] = [[0, 0], [1e9, 0], [0, 1]]
    assert put(c, k["operator"], aid, 2, bad).status_code == 422
    bad = dict(content, width=content["width"] + 1)
    assert put(c, k["operator"], aid, 2, bad).status_code == 422
    huge = c.put(
        f"{API}/annotations/{aid}",
        headers={**k["operator"], "Content-Type": "application/json"},
        content=b"{" + b" " * (9 * 1024 * 1024) + b"}",
    )
    assert huge.status_code == 413
    revs = c.get(f"{API}/annotations/{aid}/revisions", headers=k["readonly"]).json()["data"]
    assert [x["revision"] for x in revs] == [2, 1] and revs[0]["changes"]["text_changed"] == 1
    assert revs[0]["comment"] == "fix first word" and "Corrected" not in json.dumps(revs)  # history has no text
    # review workflow: submit -> operator cannot approve -> reviewer edits -> cannot approve own revision
    assert c.post(f"{API}/annotations/{aid}/approve", headers=k["reviewer"], json={"revision": 2}).status_code == 409
    assert c.post(f"{API}/annotations/{aid}/submit", headers=k["operator"], json={"revision": 2}).status_code == 200
    assert c.post(f"{API}/annotations/{aid}/approve", headers=k["operator"], json={"revision": 2}).status_code == 403
    assert c.post(f"{API}/annotations/{aid}/reject", headers=k["reviewer"], json={"revision": 2}).status_code == 422
    assert (
        c.post(
            f"{API}/annotations/{aid}/reject",
            headers=k["reviewer"],
            json={"revision": 2, "comment": "check the second line"},
        ).json()["data"]["status"]
        == "rejected"
    )
    words[0]["text"] = "Corrected!"
    r = put(c, k["reviewer"], aid, 2, content)
    assert r.json()["data"]["status"] == "draft" and r.json()["data"]["revision"] == 3
    c.post(f"{API}/annotations/{aid}/submit", headers=k["reviewer"], json={"revision": 3})
    r = c.post(f"{API}/annotations/{aid}/approve", headers=k["reviewer"], json={"revision": 3})
    assert r.status_code == 403 and "four-eyes" in r.json()["error"]["message"]
    r = c.post(f"{API}/annotations/{aid}/approve", headers=k["reviewer2"], json={"revision": 3, "comment": "ok"})
    assert r.status_code == 200 and r.json()["data"]["status"] == "approved"
    # revert creates a new revision and needs a new review
    r = c.post(
        f"{API}/annotations/{aid}/revert", headers=k["operator"], json={"base_revision": 3, "restore_revision": 1}
    )
    assert r.json()["data"]["revision"] == 4 and r.json()["data"]["status"] == "draft"
    assert (
        r.json()["data"]["content"]["regions"]
        == c.get(f"{API}/annotations/{aid}?revision=1", headers=k["readonly"]).json()["data"]["content"]["regions"]
    )
    c.post(f"{API}/annotations/{aid}/submit", headers=k["operator"], json={"revision": 4})
    c.post(f"{API}/annotations/{aid}/approve", headers=k["reviewer"], json={"revision": 4})
    # workspace isolation
    assert c.get(f"{API}/annotations/{aid}", headers=k["other_ws"]).status_code == 404
    assert c.get(f"{API}/annotations", headers=k["other_ws"]).json()["data"] == []
    # export: admin only, approved annotations only, archive validates structurally but the license blocks use
    body = {"dataset_id": "ws-corrections", "version": "0.1.0", "split": "test"}
    assert c.post(f"{API}/annotations/exports", headers=k["operator"], json=body).status_code == 403
    r = c.post(f"{API}/annotations/exports", headers=k["admin"], json=body)
    assert r.status_code == 202, r.text
    e = wait_export(c, k["admin"], r.json()["data"]["id"])
    assert e["status"] == "succeeded", e
    assert e["pages"] == 1 and e["validation"]["structure_ok"] and e["validation"]["license_blocked"]
    dl = c.get(f"{API}/annotations/exports/{e['id']}/download", headers=k["admin"])
    assert dl.status_code == 200 and dl.headers["x-content-sha256"] == e["archive_sha256"]
    out = tmp_path / "x"
    with tarfile.open(fileobj=io.BytesIO(dl.content)) as tar:
        names = tar.getnames()
        assert all(n.startswith("ws-corrections/") and ".." not in n for n in names)
        tar.extractall(out, filter="data")
    root = out / "ws-corrections"
    m = load_manifest(root / "manifest.yaml")
    assert m.license.spdx == "UNVERIFIED" and m.origin.type.value == "user_provided"
    rep = validate_dataset(root / "manifest.yaml", purpose="evaluation")
    assert not rep.passed and {i.code for i in rep.errors} == {"license_rejected"}  # fails closed, structure fine
    recs = [PageRecord.model_validate_json(line) for line in (root / "test.jsonl").read_text().splitlines()]
    assert recs[0].meta["annotation_id"] == aid and recs[0].meta["revision"] == 4
    prov = json.loads((root / "PROVENANCE.json").read_text())
    assert [x["revision"] for x in prov["annotations"][0]["revisions"]] == [4, 3, 2, 1]
    assert "page.png" not in dl.content.decode("latin-1")  # original filenames are not exported
    actions = {
        x["action"] for x in c.get(f"{API}/audit", headers=k["admin"], params={"action": "annotation"}).json()["data"]
    }
    assert {
        "annotation.create",
        "annotation.update",
        "annotation.submit",
        "annotation.reject",
        "annotation.approve",
        "annotation.revert",
        "annotation.export",
        "annotation.export_download",
    } <= actions
    # deleting the document removes its annotations and every export that contains it
    assert c.delete(f"{API}/documents/{doc}", headers=k["operator"]).status_code == 200
    assert c.get(f"{API}/annotations/{aid}", headers=k["admin"]).status_code == 404
    assert c.get(f"{API}/annotations/exports/{e['id']}", headers=k["admin"]).json()["data"]["status"] == "deleted"
    assert c.get(f"{API}/annotations/exports/{e['id']}/download", headers=k["admin"]).status_code == 409
    ws = next(x["workspace_id"] for x in Store(s.data_dir).list_keys() if x["role"] == "admin")
    assert not Store(s.data_dir).export_path(ws, e["id"]).exists()
    assert not list((s.data_dir / "annotations").rglob(f"{aid}*"))


def test_empty_prefill_tamper_detection_and_no_export_without_approval(env, tiny_pages_dataset):
    c, s, k = env
    data = sorted((tiny_pages_dataset.parent / "images" / "test").glob("*.png"))[1].read_bytes()
    doc = upload(c, k["operator"], data).json()["data"]["id"]  # no OCR job: only an empty annotation is possible
    r = c.post(f"{API}/annotations", headers=k["operator"], json={"document_id": doc, "page_index": 0})
    assert r.status_code == 409 and r.json()["error"]["code"] == "result_not_ready"
    r = c.post(
        f"{API}/annotations", headers=k["operator"], json={"document_id": doc, "page_index": 0, "prefill": "empty"}
    )
    assert r.status_code == 201
    a = r.json()["data"]
    from PIL import Image

    w, h = Image.open(io.BytesIO(data)).size
    assert (a["content"]["width"], a["content"]["height"]) == (w, h) and a["content"]["regions"] == []
    approved = c.get(f"{API}/annotations", headers=k["admin"], params={"status": "approved"}).json()
    assert approved["meta"]["pagination"]["total"] == 0  # drafts are never exportable
    r = c.post(f"{API}/annotations/exports", headers=k["admin"], json={"dataset_id": "nothing-approved"})
    assert r.status_code == 422 and "no approved annotations" in r.json()["error"]["message"]
    # tampering with stored content is detected, never served
    ws = next(x["workspace_id"] for x in Store(s.data_dir).list_keys() if x["role"] == "operator")
    path = Store(s.data_dir).annotation_path(ws, a["id"], 1)
    path.write_bytes(path.read_bytes().replace(b'"regions":[]', b'"regions":[] '))
    r = c.get(f"{API}/annotations/{a['id']}", headers=k["operator"])
    assert r.status_code == 422 and r.json()["error"]["code"] == "integrity_check_failed"
