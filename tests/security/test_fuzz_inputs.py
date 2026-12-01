"""Fuzzing of every parser that sees untrusted bytes (threat model: malicious images/PDFs, malformed metadata).

Contract under test: each entry point returns a well-formed result or raises a ``StrataError`` subclass (which the
API maps to a stable 4xx code). Any other exception would surface as a 500 with an unhandled stack, so it is a bug.
Inputs are valid seeds with random byte mutations and truncations, plus pure noise. ``derandomize=True`` makes every
run (and CI) reproducible; raise ``STRATAOCR_FUZZ_EXAMPLES`` locally for a longer campaign.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import random
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image

from strataocr.core.errors import StrataError
from strataocr.preprocessing.input import InputLimits, decode_image, sniff_mime

N = int(os.environ.get("STRATAOCR_FUZZ_EXAMPLES", "300"))
FUZZ = settings(max_examples=N, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow])
LIMITS = InputLimits(max_bytes=2_000_000, max_pixels=4_000_000, max_side=4000, min_side=8, max_pdf_pages=3,
                     pdf_dpi=72, pdf_timeout_s=20.0)


def _image_seed(fmt: str, mode: str = "L") -> bytes:
    rng = np.random.default_rng(7)
    arr = (rng.random((48, 64)) * 255).astype(np.uint8)
    im = Image.fromarray(arr, "L").convert(mode)
    buf = io.BytesIO()
    kw = {"exif": b"Exif\x00\x00MM\x00*\x00\x00\x00\x08\x00\x01\x01\x12\x00\x03\x00\x00\x00\x01\x00\x06\x00\x00"} \
        if fmt == "JPEG" else {}
    im.save(buf, fmt, **kw)
    return buf.getvalue()


IMAGE_SEEDS = {f: _image_seed(f, m) for f, m in (("PNG", "L"), ("JPEG", "L"), ("TIFF", "L"), ("BMP", "L"),
                                                   ("GIF", "L"), ("WEBP", "RGB"))}


def mutate(seed: bytes, edits: list[tuple[int, int]], truncate: int | None, protect_header: int) -> bytes:
    """Byte edits after the magic number (so the sniffed type stays the same and the decoder itself is fuzzed)."""
    data = bytearray(seed)
    for pos, val in edits:
        i = protect_header + pos % max(1, len(data) - protect_header)
        if i < len(data):
            data[i] = val
    if truncate is not None:
        data = data[: max(protect_header + 1, truncate % (len(data) + 1))]
    return bytes(data)


EDITS = st.lists(st.tuples(st.integers(0, 1 << 16), st.integers(0, 255)), max_size=16)


@FUZZ
@given(fmt=st.sampled_from(sorted(IMAGE_SEEDS)), edits=EDITS, truncate=st.one_of(st.none(), st.integers(0, 1 << 16)))
def test_decode_image_mutated_seeds(fmt, edits, truncate):
    data = mutate(IMAGE_SEEDS[fmt], edits, truncate, protect_header=12)
    try:
        arr = decode_image(data, LIMITS)
    except StrataError:
        return
    assert arr.dtype == np.uint8 and arr.ndim == 2
    assert arr.size <= LIMITS.max_pixels and max(arr.shape) <= LIMITS.max_side


@pytest.mark.parametrize("fmt", sorted(IMAGE_SEEDS))
def test_decode_image_uniform_random_campaign(fmt, tmp_path):
    """Seeded, uniformly random mutations across the WHOLE file. Hypothesis shrinks towards small values (edits near
    the header) and missed a TypeError in Pillow's TIFF n_frames that this campaign found in < 300 tries."""
    from strataocr.data.validate import _check_image

    rng = random.Random(20261201)
    seed = IMAGE_SEEDS[fmt]
    outcomes: dict[str, int] = {}
    for i in range(N * 2):
        edits = [(rng.randrange(len(seed)), rng.randrange(256)) for _ in range(rng.randrange(1, 12))]
        data = mutate(seed, edits, rng.randrange(len(seed) + 1) if rng.random() < 0.2 else None, protect_header=12)
        try:
            decode_image(data, LIMITS)
            outcomes["decoded"] = outcomes.get("decoded", 0) + 1
        except StrataError as exc:
            outcomes[exc.code] = outcomes.get(exc.code, 0) + 1
        if i % 10 == 0:  # the dataset validator must fail closed on the same bytes (returns an issue string)
            f = tmp_path / f"x.{fmt.lower()}"
            f.write_bytes(data)
            assert isinstance(_check_image(f), (tuple, str))
    assert sum(outcomes.values()) == N * 2


@FUZZ
@given(data=st.binary(max_size=4096))
def test_sniff_and_decode_random_bytes(data):
    try:
        sniff_mime(data)
        decode_image(data, LIMITS)
    except StrataError:
        pass


def test_header_claims_huge_dimensions_are_rejected_before_decoding():
    """A PNG header announcing 100000 x 100000 pixels must be refused from the header alone (decompression bomb)."""
    seed = bytearray(IMAGE_SEEDS["PNG"])
    seed[16:24] = (100_000).to_bytes(4, "big") * 2  # IHDR width/height (CRC now wrong as well)
    with pytest.raises(StrataError):
        decode_image(bytes(seed), LIMITS)


# ------------------------------------------------------------------ PDF (isolated rasterizer process)
def _pdf_seed() -> bytes:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument.new()
    pdf.new_page(200, 120)
    buf = io.BytesIO()
    pdf.save(buf)
    return buf.getvalue()


PDF_SEED = _pdf_seed()


@settings(max_examples=max(8, N // 12), deadline=None, derandomize=True,
          suppress_health_check=[HealthCheck.too_slow])
@given(edits=st.lists(st.tuples(st.integers(0, 1 << 14), st.integers(0, 255)), max_size=24),
       truncate=st.one_of(st.none(), st.integers(0, 1 << 14)))
def test_rasterize_mutated_pdfs(edits, truncate):
    from strataocr.preprocessing.pdf import rasterize_pdf

    data = mutate(PDF_SEED, edits, truncate, protect_header=8)
    try:
        pages = rasterize_pdf(data, LIMITS)
    except StrataError:
        return
    assert 1 <= len(pages) <= LIMITS.max_pdf_pages
    for p in pages:
        assert p.dtype == np.uint8 and p.ndim == 2 and p.size <= LIMITS.max_pixels


# ------------------------------------------------------------------ structured untrusted documents
JSON = st.recursive(
    st.none() | st.booleans() | st.integers(-(10**12), 10**12) | st.floats(allow_nan=True) | st.text(max_size=40),
    lambda inner: st.lists(inner, max_size=6) | st.dictionaries(st.text(max_size=12), inner, max_size=6),
    max_leaves=40,
)


def _valid_annotation() -> dict:
    from strataocr.api.annotations import prefill_from_result

    page = {"width": 200, "height": 100, "rotation": 0, "blocks": [{"type": "paragraph", "polygon": [[10, 10], [190, 10], [190, 40], [10, 40]], "lines": [{"text": "नमस्ते world", "polygon": [[10, 10], [190, 10], [190, 40], [10, 40]], "words": []}]}]}  # noqa: E501
    try:
        return prefill_from_result(page).model_dump(mode="json")
    except Exception:  # noqa: BLE001 - shape drift in the prefill helper must not hide the random-JSON fuzzing below
        return {}


VALID_ANN = _valid_annotation()


def _set_path(doc: object, rng: random.Random, value: object) -> object:
    """Replace one random node of a JSON document with ``value``."""
    if not isinstance(doc, (dict, list)) or not doc or rng.random() < 0.3:
        return value
    if isinstance(doc, dict):
        k = rng.choice(sorted(doc, key=str))
        return doc | {k: _set_path(doc[k], rng, value)}
    i = rng.randrange(len(doc))
    return [*doc[:i], _set_path(doc[i], rng, value), *doc[i + 1:]]


@FUZZ
@given(value=JSON, seed=st.integers(0, 1 << 30), whole=st.booleans())
def test_parse_annotation_never_crashes(value, seed, whole):
    from strataocr.api.annotations import parse_annotation

    doc = value if whole or not VALID_ANN else _set_path(VALID_ANN, random.Random(seed), value)
    with contextlib.suppress(StrataError):
        parse_annotation(doc)


@FUZZ
@given(value=JSON, seed=st.integers(0, 1 << 30), raw=st.one_of(st.none(), st.text(max_size=300)))
def test_load_manifest_never_crashes(tmp_path_factory, value, seed, raw):
    import yaml

    from strataocr.data.manifest import load_manifest

    src = Path("datasets/synthetic/strata-synth-pages-r2/manifest.yaml")
    base = yaml.safe_load(src.read_text(encoding="utf-8")) if src.is_file() else {}
    text = raw if raw is not None else yaml.safe_dump(_set_path(base, random.Random(seed), value), allow_unicode=True)
    path = tmp_path_factory.mktemp("m") / "manifest.yaml"
    path.write_text(text, encoding="utf-8")
    with contextlib.suppress(StrataError):
        load_manifest(path)


@FUZZ
@given(value=JSON)
def test_verify_bundle_rejects_arbitrary_manifests(tmp_path_factory, value):
    from strataocr.registry.bundle import MANIFEST, verify_bundle

    root = tmp_path_factory.mktemp("b")
    (root / MANIFEST).write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(StrataError):
        verify_bundle(root)


@FUZZ
@given(code=st.text(max_size=40))
def test_second_factor_parsers_never_crash(code):
    from strataocr.api import mfa, totp

    assert totp.verify(b"k" * 20, code, now=1.9e9) in (None, *range(63_333_330, 63_333_336))
    mfa.recovery_hash(b"x" * 32, "user", code)
    mfa.looks_like_totp(code)


# ------------------------------------------------------------------ upload endpoint
@pytest.fixture(scope="module")
def api(tmp_path_factory):
    from fastapi.testclient import TestClient

    from strataocr.api.app import create_app
    from strataocr.api.settings import Settings
    from strataocr.api.storage import Store

    tmp = tmp_path_factory.mktemp("fuzzapi")
    s = Settings(data_dir=tmp / "var", artifacts=tmp / "art", device="cpu", rate_limit_per_minute=1_000_000,
                 cookie_secure=False, limits=LIMITS)
    st_ = Store(s.data_dir)
    raw, _ = st_.create_key(st_.ensure_workspace("fuzz")["id"], "op", "operator")
    with TestClient(create_app(s)) as c:
        yield c, {"Authorization": f"Bearer {raw}"}, s


@settings(max_examples=max(20, N // 4), deadline=None, derandomize=True,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(name=st.text(max_size=80), fmt=st.sampled_from(sorted(IMAGE_SEEDS)), edits=EDITS,
       ctype=st.sampled_from(["image/png", "application/octet-stream", "text/html", "application/pdf", ""]))
def test_upload_endpoint_never_500s_and_never_stores_client_paths(api, name, fmt, edits, ctype):
    c, auth, s = api
    data = mutate(IMAGE_SEEDS[fmt], edits, None, protect_header=12)
    upload = (name or "x", data, ctype or "application/octet-stream")
    r = c.post("/api/v1/documents", headers=auth, files={"file": upload})
    assert r.status_code in (201, 400, 413, 415, 422), r.text
    if r.status_code == 201:
        doc = r.json()["data"]
        stored = doc.get("filename") or ""
        assert "/" not in stored and "\\" not in stored and stored not in (".", "..")
    for p in s.data_dir.rglob("*"):
        assert p.resolve().is_relative_to(s.data_dir.resolve())
