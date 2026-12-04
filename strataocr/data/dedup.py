"""Perceptual near-duplicate detection for dataset validation (spec v2 Phase 1 "dedup", §10.8 leakage control).

Exact duplicates are caught by SHA-256 (``leakage_image``). This module catches the same picture saved differently
(re-encoded, rescaled, slightly re-cropped, contrast-shifted): the same page scanned twice, or one book page in two
splits.

- **Hash.** 64-bit DCT perceptual hash (pHash): grayscale, 32x32 area resize, 2-D DCT, the 8x8 lowest frequencies,
  then one bit per coefficient above their median (DC excluded from the median).
- **Index.** Four 16-bit bands. Two hashes within Hamming distance ``MAX_HAMMING`` (3) share at least one band
  (pigeonhole), so every such pair is found without comparing all pairs.
- **Degenerate buckets.** A band bucket with more than ``MAX_BUCKET`` members (near-blank images hash alike) is not
  expanded pairwise; it is counted in the stats instead, keeping the cost linear.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

import numpy as np

MAX_HAMMING = 3
BANDS = 4
MAX_BUCKET = 64


def phash(gray: np.ndarray) -> int:
    """64-bit perceptual hash of a grayscale (or RGB, converted) uint8 image."""
    import cv2

    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].flatten()
    med = float(np.median(low[1:]))
    bits = low > med
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def near_duplicate_pairs(items: Iterable[tuple[str, int]], max_hamming: int = MAX_HAMMING
                         ) -> tuple[list[tuple[str, str, int]], int]:
    """(pairs (key_a, key_b, distance) with distance <= max_hamming, number of oversized buckets skipped).

    ``items`` are (key, hash). Exact-hash pairs are included (distance 0); pairs are reported once, sorted."""
    if max_hamming > BANDS - 1:
        raise ValueError(f"band index guarantees recall only up to Hamming distance {BANDS - 1}")
    entries = list(items)
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, (_, h) in enumerate(entries):
        for band in range(BANDS):
            buckets[(band, (h >> (16 * band)) & 0xFFFF)].append(idx)
    seen: set[tuple[int, int]] = set()
    pairs: list[tuple[str, str, int]] = []
    skipped = 0
    for members in buckets.values():
        if len(members) < 2:
            continue
        if len(members) > MAX_BUCKET:
            skipped += 1
            continue
        for i, a in enumerate(members):
            for b in members[i + 1:]:
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                d = hamming(entries[a][1], entries[b][1])
                if d <= max_hamming:
                    ka, kb = sorted((entries[a][0], entries[b][0]))
                    pairs.append((ka, kb, d))
    return sorted(set(pairs)), skipped
