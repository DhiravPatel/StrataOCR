"""Layout classes v2 (spec v2 REQ-LAY-001, T-085): footer, footnote, signature and stamp in synthetic pages."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from strataocr.synthetic.pages import LAYOUT_CLASSES, LAYOUT_CLASSES_V2, PagesConfig, config_dict, render_page
from tests.conftest import REPO

BASE = {"seed": 515, "dataset": {"id": "lc-test", "name": "t", "description": "t"}, "output_dir": "unused",
        "languages": {"en": 1, "hi": 1}, "splits": {"train": 1},
        "layouts": {"letter": 1, "invoice": 1, "book": 1, "paragraphs": 1, "form": 1, "receipt": 1},
        "emit_blocks": True, "degradation_probability": 0.0, "geometric_probability": 0.0}


def _pages(n: int, **kw):
    d = config_dict(PagesConfig.model_validate({**BASE, **kw}))
    return [render_page(d, 2, i) for i in range(n)]


@pytest.fixture(scope="module")
def plain():
    return _pages(24)


@pytest.fixture(scope="module")
def v2():
    return _pages(24, layout_classes="v2")


def _box(poly):
    a = np.array(poly)
    return a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()


def _overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def test_v2_off_is_recorded_nowhere_and_changes_nothing(plain):
    assert "layout_classes" not in config_dict(PagesConfig.model_validate(BASE))  # dataset config hashes unchanged
    for img, regions, meta in plain:
        assert "layout_classes_v2" not in meta
        assert {r["category"] for r in regions if r["level"] == "block"} <= set(LAYOUT_CLASSES) | {"table_cell"}


def test_v2_classes_appear_without_disturbing_the_page_or_other_words(plain, v2):
    seen = set()
    for (img0, reg0, meta0), (img1, reg1, meta1) in zip(plain, v2, strict=True):
        assert meta0["layout"] == meta1["layout"]
        cats0 = {r["category"] for r in reg0 if r["level"] == "block"}
        new = {r["category"] for r in reg1 if r["level"] == "block"} - cats0
        seen |= new
        assert new <= {"footer", "footnote", "signature", "stamp"}
        # every word of the plain page is still there, at the same place (v2 only adds)
        words0 = [(r["text"], tuple(map(tuple, r["polygon"]))) for r in reg0 if r["level"] == "word"]
        words1 = [(r["text"], tuple(map(tuple, r["polygon"]))) for r in reg1 if r["level"] == "word"]
        assert words1[: len(words0)] == words0
        added = [r for r in reg1 if r["level"] == "word" and r["category"] in ("footer", "footnote", "stamp")]
        for a in added:  # added words never sit on earlier words
            assert not any(_overlap(_box(a["polygon"]), _box(p)) for _, p in words0)
        orders = [r["order"] for r in reg1 if r["level"] == "block" and "order" in r]
        assert orders == sorted(orders) and len(set(orders)) == len(orders)
    assert seen == {"footer", "footnote", "signature", "stamp"}
    assert set(LAYOUT_CLASSES_V2) - set(LAYOUT_CLASSES) == seen


def test_signature_block_covers_scribble_and_name(v2):
    for img, regions, meta in v2:
        if "signature" not in meta.get("layout_classes_v2", []):
            continue
        sig = [r for r in regions if r["level"] == "block" and r["category"] == "signature"]
        names = [r for r in regions if r["level"] == "word" and r["category"] == "signature"]
        assert len(sig) == 1
        b = _box(sig[0]["polygon"])
        for n in names:
            if n["group"].endswith("-l1"):
                nb = _box(n["polygon"])
                assert b[0] <= nb[0] and b[2] >= nb[2] and b[3] >= nb[3]
        return
    pytest.fail("no signature in 24 pages")


V2_SCRIPT = textwrap.dedent("""
    import hashlib, sys
    from strataocr.synthetic.pages import PagesConfig, generate_pages
    cfg = PagesConfig.model_validate({"seed": 616, "dataset": {"id": "hs-lc", "name": "h", "description": "h"},
        "output_dir": sys.argv[1], "languages": {"hi": 1, "en": 1}, "mix_prob": 0.2, "splits": {"train": 4},
        "layouts": {"letter": 1, "invoice": 1, "book": 1}, "emit_blocks": True, "layout_classes": "v2",
        "workers": 1})
    m = generate_pages(cfg, overwrite=True)
    print(hashlib.sha256((m.parent / "train.jsonl").read_bytes()).hexdigest())
""")


def test_v2_identical_across_hash_seeds(tmp_path):
    def run(seed: str, out) -> str:
        env = {**os.environ, "PYTHONHASHSEED": seed}
        p = subprocess.run([sys.executable, "-c", V2_SCRIPT, str(out)], cwd=REPO, env=env, capture_output=True,
                           text=True, check=True)
        return p.stdout.strip().splitlines()[-1]

    assert run("0", tmp_path / "a") == run("3", tmp_path / "b")


def test_v2_render_is_deterministic(v2):
    a, b = v2[:3], _pages(3, layout_classes="v2")
    digest = [hashlib.sha256(x[0].tobytes() + json.dumps(x[1], sort_keys=True).encode()).hexdigest() for x in a]
    assert digest == [hashlib.sha256(x[0].tobytes() + json.dumps(x[1], sort_keys=True).encode()).hexdigest() for x in b]


def test_signature_blocks_of_older_data_are_relabelled_only_for_14_class_models():
    """layout-r2 labels letter signatures `paragraph`; a model whose classes include `signature` sees them as such."""
    from strataocr.data.manifest import PageRecord, Region
    from strataocr.training.layout import block_regions

    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    rec = PageRecord(id="p", image="x.png", sha256="0" * 64, width=100, height=100, regions=[
        Region(polygon=sq, level="word", text="Yours", category="signature", group="b7-l0"),
        Region(polygon=sq, level="word", text="Asha", category="signature", group="b7-l1"),
        Region(polygon=sq, level="word", text="Hello", category="paragraph", group="b3-l0"),
        Region(polygon=sq, level="block", category="paragraph", group="b7", order=1),
        Region(polygon=sq, level="block", category="paragraph", group="b3", order=0),
    ])
    assert [c for c, _, _ in block_regions(rec, list(LAYOUT_CLASSES))] == ["paragraph", "paragraph"]
    assert [c for c, _, _ in block_regions(rec, list(LAYOUT_CLASSES_V2))] == ["signature", "paragraph"]
