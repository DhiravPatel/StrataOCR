"""Perceptual near-duplicate detection (spec v2 Phase 1 dedup, §10.8 leakage control)."""

import io
import json
import random

import numpy as np
import pytest
from PIL import Image

from strataocr.core.hashing import sha256_file
from strataocr.data.dedup import MAX_BUCKET, hamming, near_duplicate_pairs, phash
from strataocr.data.validate import validate_dataset
from tests.unit.test_dataset_validation import rewrite_split


def _page(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((240, 180), 255, np.uint8)
    for _ in range(14):  # dark word-like bars at random places
        y, x = int(rng.integers(10, 220)), int(rng.integers(5, 120))
        img[y:y + 8, x:x + int(rng.integers(20, 55))] = 30
    return img


def test_phash_matches_reencoded_and_rescaled_copies_but_not_other_pages():
    a = _page(1)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=70)
    jpeg = np.asarray(Image.open(buf).convert("L"))
    scaled = np.asarray(Image.fromarray(a).resize((150, 200), Image.Resampling.BILINEAR))
    ha = phash(a)
    assert hamming(ha, phash(jpeg)) <= 3 and hamming(ha, phash(scaled)) <= 3
    assert min(hamming(ha, phash(_page(s))) for s in range(2, 12)) > 3


def test_band_index_finds_every_pair_within_three_bits():
    rng = random.Random(7)
    base = [rng.getrandbits(64) for _ in range(300)]
    items = [(f"a{i}", h) for i, h in enumerate(base)]
    expected = set()
    for i, h in enumerate(base[:100]):
        flips = rng.sample(range(64), rng.randint(0, 3))
        h2 = h
        for f in flips:
            h2 ^= 1 << f
        items.append((f"b{i}", h2))
        expected.add((f"a{i}", f"b{i}", len(flips)))
    pairs, skipped = near_duplicate_pairs(items)
    assert expected <= set(pairs) and skipped == 0
    assert all(d <= 3 for _, _, d in pairs)
    with pytest.raises(ValueError):
        near_duplicate_pairs(items, max_hamming=4)


def test_degenerate_buckets_are_skipped_not_expanded():
    items = [(f"k{i}", 0) for i in range(MAX_BUCKET + 1)]  # identical hashes: every band bucket is oversized
    pairs, skipped = near_duplicate_pairs(items)
    assert pairs == [] and skipped == 4


def test_validator_warns_on_cross_split_near_duplicates(copy_dataset):
    root = copy_dataset.parent
    test_rec = json.loads((root / "test.jsonl").read_text("utf-8").splitlines()[0])
    src = root / test_rec["image"]

    def mutate(recs):  # train gets a re-encoded (not byte-identical) copy of a test image
        img = root / recs[0]["image"]
        with Image.open(src) as im:
            g = np.asarray(im.convert("L")).astype(np.int16)
        Image.fromarray(np.clip(g + 3, 0, 255).astype(np.uint8)).save(img)
        recs[0].update(sha256=sha256_file(img), width=test_rec["width"], height=test_rec["height"])
        return recs

    before = validate_dataset(copy_dataset)
    assert before.stats["near_duplicates"]["cross_split_pairs"] == 0
    rewrite_split(copy_dataset, "train", mutate)
    rep = validate_dataset(copy_dataset)
    near = [i for i in rep.warnings if i.code == "near_duplicate_image"]
    assert near and "look alike across splits" in near[0].message
    assert rep.stats["near_duplicates"]["cross_split_pairs"] >= 1
    assert "leakage_image" not in {i.code for i in rep.errors}  # not byte-identical: a warning for review
