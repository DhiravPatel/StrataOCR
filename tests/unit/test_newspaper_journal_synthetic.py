"""Newspaper and journal synthetic pages (T-092, ADR-0030)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import yaml

from strataocr.synthetic.pages import LAYOUT_CLASSES_V2, LAYOUTS, PagesConfig, config_dict, render_page
from tests.conftest import REPO

BASE = {"seed": 8642, "dataset": {"id": "nj-test", "name": "t", "description": "t"}, "output_dir": "unused",
        "languages": {"en": 1, "ml": 1}, "splits": {"train": 1}, "layouts": {"newspaper": 1, "journal": 1},
        "emit_blocks": True, "layout_classes": "v2", "page_width": [900, 1100]}


@pytest.fixture(scope="module")
def pages():
    d = config_dict(PagesConfig.model_validate(BASE))
    return [render_page(d, 2, i) for i in range(6)]


def test_new_layouts_are_not_in_the_default_mix():
    assert "newspaper" not in LAYOUTS and "journal" not in LAYOUTS
    default = PagesConfig.model_validate({k: v for k, v in BASE.items() if k != "layouts"})
    assert set(default.layouts) == set(LAYOUTS)


def test_unknown_layout_is_refused():
    with pytest.raises(ValueError, match="unknown layouts"):
        PagesConfig.model_validate({**BASE, "layouts": {"tabloid": 1}})


def test_pages_render_with_blocks_in_known_classes(pages):
    layouts = {m["layout"] for _, _, m in pages}
    assert layouts == {"newspaper", "journal"}
    for img, regions, _ in pages:
        blocks = [r for r in regions if r["level"] == "block"]
        words = [r for r in regions if r["level"] == "word"]
        assert len(words) > 100 and len(blocks) > 5
        assert {b["category"] for b in blocks} <= set(LAYOUT_CLASSES_V2)
        assert [b["order"] for b in blocks] == list(range(len(blocks)))
        h, w = img.shape
        for r in regions:
            p = np.array(r["polygon"])
            assert (p[:, 0] >= 0).all() and (p[:, 0] <= w).all() and (p[:, 1] >= 0).all() and (p[:, 1] <= h).all()


def test_newspaper_has_many_narrow_columns(pages):
    for _, regions, meta in pages:
        if meta["layout"] != "newspaper":
            continue
        paras = [r for r in regions if r["level"] == "block" and r["category"] == "paragraph"]
        lefts = sorted({round(r["polygon"][0][0]) for r in paras})
        assert len(lefts) >= 3  # paragraph blocks start in several columns


def test_words_inside_figures_belong_to_the_figure_block(pages):
    seen = 0
    for _, regions, _ in pages:
        blocks = {r["group"]: r for r in regions if r["level"] == "block"}
        for r in regions:
            if r["level"] == "word" and r["category"] in ("ad", "diagram_label"):
                block = blocks[r["group"].split("-")[0]]
                assert block["category"] == "figure"
                bx = np.array(block["polygon"])
                wx = np.array(r["polygon"])
                assert wx[:, 0].min() >= bx[:, 0].min() - 1 and wx[:, 0].max() <= bx[:, 0].max() + 1
                seen += 1
    assert seen > 0


def test_journal_columns_are_justified_with_narrow_gutters(pages):
    for _, regions, meta in pages:
        if meta["layout"] != "journal":
            continue
        body = [r for r in regions if r["level"] == "word" and r["category"] == "paragraph"]
        rights = np.array([max(p[0] for p in r["polygon"]) for r in body])
        # many lines end at the same x (the column edge): justified text
        _, counts = np.unique(np.round(rights), return_counts=True)
        assert counts.max() >= 8


SCRIPT = textwrap.dedent("""
    import hashlib, sys
    from strataocr.synthetic.pages import PagesConfig, generate_pages
    cfg = PagesConfig.model_validate({"seed": 1357, "dataset": {"id": "hs-nj", "name": "h", "description": "h"},
        "output_dir": sys.argv[1], "languages": {"hi": 1, "en": 1}, "mix_prob": 0.2, "splits": {"train": 3},
        "layouts": {"newspaper": 1, "journal": 1}, "emit_blocks": True, "layout_classes": "v2", "workers": 1})
    m = generate_pages(cfg, overwrite=True)
    h = hashlib.sha256((m.parent / "train.jsonl").read_bytes())
    for p in sorted((m.parent / "images" / "train").glob("*.png")):
        h.update(p.read_bytes())
    print(h.hexdigest())
""")


def _run(seed: str, out) -> str:
    env = {**os.environ, "PYTHONHASHSEED": seed}
    proc = subprocess.run([sys.executable, "-c", SCRIPT, str(out)], cwd=REPO, env=env, capture_output=True,
                          text=True, check=True)
    return proc.stdout.strip().splitlines()[-1]


def test_new_layouts_identical_across_hash_seeds(tmp_path):
    assert _run("0", tmp_path / "a") == _run("3", tmp_path / "b")


@pytest.mark.parametrize("dataset", ["strata-synth-layout-v2", "strata-synth-layout-r2"])
def test_published_layout_datasets_regenerate_byte_identical(dataset):
    """The generator additions must not change any earlier dataset (ADR-0008): re-render a few validation pages."""
    root = REPO / "datasets" / "synthetic" / dataset
    if not (root / "validation.jsonl").exists():
        pytest.skip(f"{dataset} not generated on this machine")
    cfg = yaml.safe_load((root / "generator_config.yaml").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (root / "validation.jsonl").read_text(encoding="utf-8").splitlines()[:4]]
    import cv2

    for i, row in enumerate(rows):
        img, regions, _ = render_page(cfg, 1, i)  # SPLIT_ORDER: test=0, validation=1, train=2
        stored = cv2.imread(str(root / Path(row["image"])), cv2.IMREAD_GRAYSCALE)
        assert hashlib.sha256(img.tobytes()).hexdigest() == hashlib.sha256(stored.tobytes()).hexdigest()
        assert regions == row["regions"]
