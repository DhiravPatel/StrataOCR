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

import functools
import hashlib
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


# --------------------------------------------------------------------------- near-duplicate text (MinHash)
# Spec v2 Phase 1 "dedup", T-087. Exact duplicates across splits are ``leakage_text``; this finds lines or pages that
# differ by a few characters (an OCR'd and a retyped copy, a corrected re-issue). Single words and short labels repeat
# legitimately across splits, so only texts of at least ``TEXT_MIN_CHARS`` code points are checked.
TEXT_MIN_CHARS = 40
TEXT_SHINGLE = 5  # character n-grams
TEXT_PERMS = 64  # MinHash functions: 16 bands x 4 rows
TEXT_BANDS = 16
TEXT_JACCARD = 0.8  # a candidate pair is reported only if its exact shingle-set Jaccard is at least this
_MASK64 = (1 << 64) - 1


def _shingles(text: str, k: int = TEXT_SHINGLE) -> set[str]:
    t = " ".join(text.split())
    return {t[i:i + k] for i in range(max(1, len(t) - k + 1))}


@functools.lru_cache(maxsize=1 << 20)
def _shingle_hash(s: str) -> int:
    # BLAKE2b, not hash(): Python's string hash changes with PYTHONHASHSEED and would make results irreproducible.
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def _shingle_hashes(sh: set[str]) -> np.ndarray:
    return np.array(sorted(_shingle_hash(s) for s in sh), dtype=np.uint64)


def _perm_params() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261204)
    a = rng.integers(1, 2**63, size=TEXT_PERMS, dtype=np.uint64) | np.uint64(1)  # odd multipliers
    b = rng.integers(0, 2**63, size=TEXT_PERMS, dtype=np.uint64)
    return a, b


_A, _B = _perm_params()


def minhash(text: str, shingles: set[str] | None = None) -> np.ndarray:
    """MinHash signature (TEXT_PERMS uint32 values) of the text's character shingles; multiply-shift hashing with
    wrapping 64-bit arithmetic."""
    h = _shingle_hashes(_shingles(text) if shingles is None else shingles)
    with np.errstate(over="ignore"):
        v = (h[None, :] * _A[:, None] + _B[:, None]) >> np.uint64(32)
    return v.min(axis=1).astype(np.uint32)


def text_jaccard(a: str, b: str) -> float:
    sa, sb = _shingles(a), _shingles(b)
    return len(sa & sb) / len(sa | sb) if sa or sb else 1.0


def near_duplicate_texts(items: Iterable[tuple[str, str]], threshold: float = TEXT_JACCARD
                         ) -> tuple[list[tuple[str, str, float]], int]:
    """(pairs (key_a, key_b, jaccard) of texts with shingle Jaccard >= threshold, oversized buckets skipped).

    ``items`` are (key, text); texts shorter than TEXT_MIN_CHARS are ignored. LSH with 16 bands of 4 rows finds a pair
    with Jaccard 0.8 with probability > 0.999; every candidate is then checked exactly. Identical texts are included
    (Jaccard 1.0); the caller decides what to do with them."""
    entries = [(k, t) for k, t in items if len(t) >= TEXT_MIN_CHARS]
    sets = [_shingles(t) for _, t in entries]
    rows = TEXT_PERMS // TEXT_BANDS
    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    for idx, (_, t) in enumerate(entries):
        sig = minhash(t, sets[idx])
        for band in range(TEXT_BANDS):
            buckets[(band, sig[band * rows:(band + 1) * rows].tobytes())].append(idx)
    seen: set[tuple[int, int]] = set()
    pairs: list[tuple[str, str, float]] = []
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
                sa, sb = sets[a], sets[b]
                j = len(sa & sb) / len(sa | sb)
                if j >= threshold:
                    ka, kb = sorted((entries[a][0], entries[b][0]))
                    pairs.append((ka, kb, round(j, 4)))
    return sorted(set(pairs)), skipped
