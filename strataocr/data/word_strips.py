"""Strips of neighbouring real words with one label, for training the recognizer on what it reads as strips (ADR-0051).

The word crops of ``align-pages`` carry a label but not their place, and the pages they were cut from are still there.
So every crop is looked up on its page (``find_crops``): it was cut from these very pixels, so the right place matches
almost perfectly and no model is needed. Then words that stand side by side are cut from the page once more as one
image, with the pipeline's own strip code. Nothing is pasted together: gaps, dirt and slope are the print's.

The word sets hold about half of a page's words, so most neighbours have no crop. But the transcription is running
text: what it has between two located words of a line is what is printed between them. A strip starts and ends with a
located word. The words inside are taken from the transcription, when exactly one reading of it is as long as the print
there, and white space or print where the transcription has the opposite ends a strip.

Book rules: a book of an evaluation set gives nothing, neither for training nor for validation, and a book that one
word set trains on and another one holds out gives nothing either.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import shutil
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from strataocr.core.errors import IntegrityError, ValidationFailed
from strataocr.core.hashing import sha256_bytes, sha256_file
from strataocr.core.io import atomic_write_text, safe_join
from strataocr.core.unicode import LANGUAGE_SCRIPTS, normalize, script_histogram, validate_label
from strataocr.data.page_alignment import MAX_LABEL, evaluation_grams, shares_text
from strataocr.pipeline.strips import WIDEST_GAP, Strip, _strips_of, crop_strip
from strataocr.preprocessing.input import InputLimits, decode_image
from strataocr.recognition.model import TIME_STRIDE
from strataocr.recognition.tokenizer import Tokenizer, load_tokenizer

CROP_PAD = 0.25  # margin of the word crops above and below, x word height; none at the sides (``build_crops``)
MIN_WORDS, MAX_WORDS = 2, 6  # words in a strip; ADR-0051 was measured with 6
HEIGHT, MAX_WIDTH = 48, 1024  # what the recognizer is trained on; a wider strip would be squeezed
SMALL_CROP = 64  # pixels: the page is searched 4 times smaller, for lower crops 2 times
CANDIDATES, LAID_OVER = 12, 6  # places looked at in full size, and the best of them exactly
MARGIN = 8  # pixels
SAME_PIXELS = 0.95  # correlation of a crop with its place, after both are laid over each other
CLEARLY_BETTER = 0.005  # by how much the place must fit better than any other one
SAME_LINE = 0.5  # share of the lower word's height in which two neighbours overlap
OVERLAP = 0.4  # x word height: jittered boxes of neighbours overlap at most this much
PRINT_BETWEEN = 0.3  # x word height: a gap with more ink than this in one column has print in it
SPACE_WIDTH = 0.35  # x word height
SAME_LENGTH = (0.6, 1.25)  # estimated / printed length of the words between two located words; the median is 0.9
UNSURE_MARKS = frozenset("*\"'")
_QUOTES = str.maketrans("“”‘’", "\"\"''")  # labels have the printed quotation marks, transcriptions often straight ones


def find_crops(page: np.ndarray, crops: Sequence[np.ndarray]) -> list[np.ndarray | None]:
    """The word box (clockwise from the top left, without the crop's margin) of every crop on its page, or None: when
    it is not there, and when a second place looks the same (a short word in even print)."""
    small = {s: cv2.resize(page, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA)
             for s in {_shrink(c) for c in crops}}
    return [_find(page, small[_shrink(c)], _shrink(c), c) for c in crops]


def _shrink(crop: np.ndarray) -> int:
    return 4 if crop.shape[0] >= SMALL_CROP else 2


def _find(page: np.ndarray, small: np.ndarray, shrink: int, crop: np.ndarray) -> np.ndarray | None:
    h, w = crop.shape
    size = max(2, round(w / shrink)), max(2, round(h / shrink))
    if size[0] > small.shape[1] or size[1] > small.shape[0]:
        return None
    match = cv2.matchTemplate(small, cv2.resize(crop, size, interpolation=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED)
    places, margin = set(), 2 * shrink
    for _ in range(CANDIDATES):
        _, _, _, (x, y) = cv2.minMaxLoc(match)
        x0, y0 = max(0, x * shrink - margin), max(0, y * shrink - margin)
        window = page[y0:y0 + h + 2 * margin, x0:x0 + w + 2 * margin]
        if window.shape[0] >= h and window.shape[1] >= w:
            _, score, _, at = cv2.minMaxLoc(cv2.matchTemplate(window, crop, cv2.TM_CCOEFF_NORMED))
            places.add((score, x0 + at[0], y0 + at[1]))
        near = 8 // shrink
        match[max(0, y - near):y + near + 1, max(0, x - near):x + near + 1] = -1.0
    # the same word printed elsewhere can fit better than the right place, until the crop is laid over both exactly
    fits = [f for _, x, y in sorted(places, reverse=True)[:LAID_OVER] if (f := _lay_over(page, crop, x, y))]
    if not fits or sum(score >= SAME_PIXELS for score, _ in fits) == LAID_OVER:  # the right place may not be among them
        return None
    score, box = max(fits, key=lambda f: f[0])
    far = [s for s, b in fits if np.abs(b.mean(axis=0) - box.mean(axis=0)).max() > MARGIN / 2]
    return None if score < SAME_PIXELS or any(score - s < CLEARLY_BETTER for s in far) else box


def _lay_over(page: np.ndarray, crop: np.ndarray, x: int, y: int) -> tuple[float, np.ndarray] | None:
    """(correlation, word box) of a crop near a place: it was turned a little with its box, and cut between pixels."""
    h, w = crop.shape
    x0, y0 = max(0, x - MARGIN), max(0, y - MARGIN)
    window = page[y0:y0 + h + 2 * MARGIN, x0:x0 + w + 2 * MARGIN]
    move = np.array([[1, 0, x - x0], [0, 1, y - y0]], np.float32)
    stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
    try:
        score, found = cv2.findTransformECC(crop, window, move, cv2.MOTION_EUCLIDEAN, stop)
    except cv2.error:  # an even crop, or the two do not fit
        return None
    inset = CROP_PAD * h / (1 + 2 * CROP_PAD)
    corners = np.array([[0, inset], [w, inset], [w, h - inset], [0, h - inset]])
    turn = np.asarray(found, float)
    return float(score), corners @ turn[:, :2].T + turn[:, 2] + (x0, y0)


def text_places(labels: Sequence[str], text: Sequence[str]) -> list[list[int]] | None:
    """The places in the transcription each label can have. ``labels``: some words of ``text`` in their order. None when
    they are not."""
    want, have = [x.translate(_QUOTES) for x in labels], [x.translate(_QUOTES) for x in text]
    first, last, i = [], [0] * len(want), 0
    for word in want:
        while i < len(have) and have[i] != word:
            i += 1
        if i == len(have):
            return None
        first.append(i)
        i += 1
    i = len(have) - 1
    for k in range(len(want) - 1, -1, -1):
        while have[i] != want[k]:
            i -= 1
        last[k] = i
        i -= 1
    return [[i for i in range(lo, hi + 1) if have[i] == word] for lo, hi, word in zip(first, last, want, strict=True)]


def letters(word: str) -> int:
    """Characters that take up width: signs above and below a letter do not count, vowel signs beside it do."""
    return sum(unicodedata.category(c) not in ("Mn", "Me") for c in word)


def print_between(page: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, bool, bool] | None:
    """(gap in word heights, whether there is print in it, whether a white space in it would end a strip) between the
    boxes ``a`` and ``b``. None when ``b`` does not stand to the right of ``a`` on the same line."""
    (ay0, ay1), (by0, by1) = _top_bottom(a, 1), _top_bottom(b, 0)  # at the sides that face each other
    low = min(ay1 - ay0, by1 - by0)
    if low < 4 or min(ay1, by1) - max(ay0, by0) < SAME_LINE * low or a[:, 0].mean() >= b[:, 0].mean():
        return None
    x0, x1 = float(a[1:3, 0].mean()), float(b[[0, 3], 0].mean())
    if x1 - x0 < -OVERLAP * low:
        return None
    y0, y1 = max(0, int(max(ay0, by0))), int(min(ay1, by1))
    line = page[y0:y1, max(0, int(a[:, 0].min())):int(b[:, 0].max())]
    between = page[y0:y1, max(0, int(x0 + 0.1 * low)):max(0, int(x1 - 0.1 * low))]
    if not between.size or not line.size:
        return (x1 - x0) / low, False, False
    ink, paper = np.percentile(line, (5, 80))
    dark = (between < (ink + paper) / 2).sum(axis=0)
    inked = np.flatnonzero(dark >= 0.1 * low)
    white = np.diff(np.concatenate(([-1], inked, [len(dark)]))).max()
    return (x1 - x0) / low, bool(dark.max() > PRINT_BETWEEN * low), bool(white > WIDEST_GAP * low)


def _top_bottom(box: np.ndarray, right: int) -> tuple[float, float]:
    return (float(box[1, 1]), float(box[2, 1])) if right else (float(box[0, 1]), float(box[3, 1]))


def words_between(page: np.ndarray, a: np.ndarray, b: np.ndarray, places: tuple[Sequence[int], Sequence[int]],
                  text: Sequence[str], letter: float) -> list[str] | None:
    """The transcribed words printed between two located words of one line, None when that is not certain.

    The transcription is running text, so what it has between the two words is what the line has between them. It must
    be as long as the print there. ``letter``: width of a letter on this page, x word height."""
    seen = print_between(page, a, b)
    if seen is None or seen[2]:
        return None
    gap, inked, _ = seen
    fits = {tuple(text[i + 1:j]) for i in places[0] for j in places[1] if 0 < j - i <= MAX_WORDS - 1}
    if not inked:
        return [] if () in fits and gap <= WIDEST_GAP else None
    fits = {t for t in fits if t and SAME_LENGTH[0] <= _width(t, letter) / gap <= SAME_LENGTH[1]}
    if len(fits) != 1:
        return None
    words = list(fits.pop())
    # a mark for a doubtful word, or a quotation mark the typist may have written otherwise
    return None if any(set(w) & UNSURE_MARKS for w in words) else words


def _width(words: Sequence[str], letter: float) -> float:
    return letter * sum(map(letters, words)) + SPACE_WIDTH * (len(words) + 1)


@dataclass(frozen=True)
class Piece:
    """A strip to cut: its words, and the boxes they stand in (a box can hold several words)."""

    words: tuple[str, ...]
    boxes: tuple[np.ndarray, ...]
    crops: tuple[int, ...]  # numbers of the word crops in it


def split_line(crops: Sequence[int], labels: Sequence[str], boxes: Sequence[np.ndarray],
               between: Sequence[Sequence[str]], rng: np.random.Generator) -> list[Piece]:
    """A stretch of one line cut into strips that share no word. ``between[k]``: the words after the k-th located word
    and before the next one. The pipeline fills its strips, so half of them get as many words as may be in one."""
    out, start = [], 0
    while start + 1 < len(crops):
        most = MAX_WORDS if rng.random() < 0.5 else int(rng.integers(MIN_WORDS, MAX_WORDS))
        words, places, end = [labels[start]], [boxes[start]], start + 1
        while end < len(crops) and len(words) + len(between[end - 1]) + 1 <= max(most, len(between[start]) + 2):
            if between[end - 1]:
                a, b = boxes[end - 1], boxes[end]
                words += between[end - 1]
                places.append(np.array([a[1], b[0], b[3], a[2]]))
            words.append(labels[end])
            places.append(boxes[end])
            end += 1
        out.append(Piece(tuple(words), tuple(places), tuple(crops[start:end])))
        start = end
    return out


def page_strips(page: np.ndarray, crops: Sequence[np.ndarray], labels: Sequence[str], text: Sequence[str],
                rng: np.random.Generator) -> tuple[list[tuple[np.ndarray, Piece]], Counter[str]]:
    """The strips of one page. ``crops`` and ``labels`` in the order of ``text``, the page's transcribed words."""
    stats: Counter[str] = Counter(word_crops=len(crops))
    places = text_places(labels, text)
    if places is None:
        stats["crops_of_other_text"] = len(crops)
        return [], stats
    boxes = find_crops(page, crops)
    stats["crops_not_found"] = sum(b is None for b in boxes)
    sizes = [np.ptp(b[:, 0]) / np.ptp(b[:, 1]) / letters(t) for b, t in zip(boxes, labels, strict=True)
             if b is not None and letters(t) >= 3]
    letter = float(np.median(sizes)) if sizes else 0.5
    lines: list[tuple[list[int], list[list[str]]]] = []
    for k, box in enumerate(boxes):
        before = boxes[k - 1] if k else None
        if box is None:
            continue
        between = None if before is None else words_between(page, before, box, (places[k - 1], places[k]), text, letter)
        if between is None:
            lines.append(([k], []))
        else:
            lines[-1][0].append(k)
            lines[-1][1].append(between)
    out = []
    for line, betweens in lines:
        found = [b for k in line if (b := boxes[k]) is not None]
        for piece in split_line(line, [labels[k] for k in line], found, betweens, rng):
            strip = _one_strip(piece.boxes)
            if strip is None:
                stats["strips_too_wide"] += 1
                continue
            image = crop_strip(page, strip)
            if not _readable(image, " ".join(piece.words)):
                stats["strips_too_dense"] += 1
                continue
            out.append((image, piece))
    return out, stats


def _one_strip(boxes: Sequence[np.ndarray]) -> Strip | None:
    """All of ``boxes`` as the pipeline would cut them, None when that is wider than the recognizer reads."""
    high = float(np.median([np.ptp(b[:, 1]) for b in boxes])) or 1.0
    found = _strips_of(list(range(len(boxes))), boxes, high, len(boxes), MAX_WIDTH / HEIGHT)
    return found[0] if found and len(found[0].words) == len(boxes) else None


def _readable(image: np.ndarray, text: str) -> bool:
    """Whether the recognizer has a time step for every character and between two equal ones."""
    steps = round(image.shape[1] * HEIGHT / image.shape[0]) // TIME_STRIDE
    return steps >= len(text) + sum(a == b for a, b in zip(text, text[1:], strict=False))


@dataclass(frozen=True)
class _Job:
    split: str
    page: dict[str, Any]
    page_root: str
    words: list[tuple[str, str, str, str]]  # id, image path, sha256, label


def _checked_image(path: Path, sha256: str) -> np.ndarray:
    data = path.read_bytes()
    if sha256_bytes(data) != sha256:
        raise IntegrityError(f"{path} does not match its record")
    return decode_image(data, InputLimits())


@lru_cache(maxsize=1)
def _tokenizer(vocabulary: str) -> Tokenizer:
    return load_tokenizer(vocabulary)


def _cut_page(job: _Job, out: str, seed: int, vocabulary: str) -> tuple[list[dict[str, Any]], Counter[str]]:
    row = job.page
    page = _checked_image(safe_join(Path(job.page_root), row["image"]), row["sha256"])
    crops = [_checked_image(Path(path), sha) for _, path, sha, _ in job.words]
    labels = [label for *_, label in job.words]
    # by the page's name, so that other pages, shards and workers change nothing
    key = int.from_bytes(hashlib.sha256(str(row["id"]).encode()).digest()[:8], "big")
    text = normalize(" ".join(row["lines"])).split()
    strips, stats = page_strips(page, crops, labels, text, np.random.default_rng([seed, key]))
    tok = _tokenizer(vocabulary)
    records: list[dict[str, Any]] = []
    for image, piece in strips:
        label = " ".join(piece.words)
        # training refuses characters it has no token for
        if (max(map(len, piece.words)) > MAX_LABEL or tok.unknown_chars(label)
                or validate_label(label, allowed_scripts={LANGUAGE_SCRIPTS[row["language"]], "Latin"})):
            stats["strips_with_odd_label"] += 1
            continue
        rid = f"{job.split}-{row['id']}-s{len(records):03d}"
        rel = f"images/{job.split}/{rid}.png"
        if not cv2.imwrite(str(Path(out) / rel), image):
            raise OSError(f"failed to write {rel}")
        records.append({
            "id": rid, "image": rel, "sha256": sha256_file(Path(out) / rel), "text": label,
            "language": "en" if set(script_histogram(label)) == {"Latin"} else row["language"],
            "width": int(image.shape[1]), "height": int(image.shape[0]),
            "meta": {"page": row["id"], "cluster": row["meta"]["cluster"], "words": len(piece.words),
                     "crops": [job.words[k][0] for k in piece.crops]}})
        stats[f"strips_of_{len(piece.words)}"] += 1
    return records, stats


def _one_thread() -> None:
    cv2.setNumThreads(1)


def _cut_all(jobs: Sequence[_Job], out: Path, seed: int, vocabulary: Path, workers: int
             ) -> Iterator[tuple[list[dict[str, Any]], Counter[str]]]:
    cut = partial(_cut_page, out=str(out), seed=seed, vocabulary=str(vocabulary))
    if workers < 2:
        yield from map(cut, jobs)
        return
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_one_thread) as pool:
        yield from pool.map(cut, jobs, chunksize=4)


def _words_by_page(manifests: Iterable[Path]) -> tuple[dict[tuple[str, str], list[tuple[str, str, str, str]]],
                                                       dict[str, set[str]], dict[str, dict[str, Any]]]:
    """{(split, page): its words in text order}, {book: splits it is in} and {page: its credits}."""
    from strataocr.data.manifest import annotation_rows, load_manifest, manifest_data_root

    words: dict[tuple[str, str], list[tuple[str, str, str, str]]] = defaultdict(list)
    sides: dict[str, set[str]] = defaultdict(set)
    credits: dict[str, dict[str, Any]] = {}
    source: dict[tuple[str, str], Path] = {}
    for path in manifests:
        manifest = load_manifest(path)
        credit_file = path.parent / "attribution.jsonl"
        if manifest.annotation.format != "strata-lines-jsonl" or not credit_file.is_file():
            raise ValidationFailed(f"{path} is not a word-crop dataset (align-pages)")
        root = manifest_data_root(path, manifest)
        for split in manifest.splits:
            for row in annotation_rows(path, split):
                key = split, str(row["meta"]["page"])
                if source.setdefault(key, path) != path:
                    raise ValidationFailed(f"page {key[1]} gave crops in {source[key]} and in {path}")
                sides[row["meta"]["cluster"]].add(split)
                words[key].append((row["id"], str(safe_join(root, row["image"])), row["sha256"], row["text"]))
        for line in credit_file.read_text("utf-8").split("\n"):
            if line.strip():
                credit = json.loads(line)
                credits[str(credit["page"])] = credit
    for page in words.values():
        page.sort()  # crops are numbered in the order of the text
    return words, sides, credits


def build_strips(pages_manifest: Path, word_manifests: Sequence[Path], out: Path, dataset_id: str, version: str, *,
                 evaluation_manifests: Sequence[Path], vocabulary: Path, seed: int = 42,
                 shard: tuple[int, int] = (0, 1), max_pages: int | None = None, workers: int = 0) -> Path:
    """Write a ``strata-lines-jsonl`` set of strips. The same files give the same bytes, with any number of workers.

    ``word_manifests``: sets that ``align-pages`` cut from pages of ``pages_manifest`` or an earlier round of it.
    ``max_pages``: pages per split, a fair sample. ``vocabulary``: of the recognizer to be trained."""
    from strataocr.data.detector_pages import PUBLIC_DOMAIN
    from strataocr.data.manifest import (
        DatasetManifest,
        annotation_rows,
        dump_manifest,
        load_manifest,
        manifest_data_root,
    )
    from strataocr.data.validate import validate_dataset
    from strataocr.data.wikisource import blocked_books, book_key

    if not evaluation_manifests:
        raise ValidationFailed("strips need the evaluation sets, to keep their books out")
    if out.exists():
        raise ValidationFailed(f"{out} exists; choose a new directory or version")
    src = load_manifest(pages_manifest)
    if src.annotation.format != "strata-pagetext-jsonl":
        raise ValidationFailed("strips need the strata-pagetext-jsonl dataset the words were cut from")
    doc = src.model_dump(mode="json")
    doc["dataset"] |= {"id": dataset_id, "version": version}
    DatasetManifest.model_validate(doc)  # a wrong id should fail now, not after hours
    for path in (pages_manifest, *word_manifests):  # every image is checked when it is read
        if "test" in load_manifest(path).splits or not validate_dataset(path, purpose="training-commercial",
                                                                        verify_images=False, workers=workers).passed:
            raise ValidationFailed(f"{path}: only datasets that validate for training can be turned into strips")
    blocked = {book for m in evaluation_manifests for book in blocked_books(m)}
    held_out = {gram for m in evaluation_manifests for gram in evaluation_grams(m)}
    words, sides, credits = _words_by_page(word_manifests)
    rows = {split: list(annotation_rows(pages_manifest, split)) for split in sorted(src.splits)}
    for split, pages in rows.items():
        for row in pages:
            sides.setdefault(row["meta"]["cluster"], set()).add(split)
    root = manifest_data_root(pages_manifest, src)
    skipped: Counter[str] = Counter()
    jobs: dict[str, list[_Job]] = {}
    for split, pages in rows.items():
        chosen = []
        for row in sorted(pages, key=lambda r: hashlib.sha256(str(r["id"]).encode()).hexdigest()):
            found = words.get((split, str(row["id"])))
            if len(sides[row["meta"]["cluster"]]) > 1:
                skipped["book_in_both_splits"] += 1
            elif book_key(row["meta"]["scan_file"]) in blocked:
                skipped["evaluation_book"] += 1
            elif row["meta"].get("scan_license") != PUBLIC_DOMAIN:
                raise ValidationFailed(f"page {row['id']}: the scan is not marked public domain")
            elif shares_text(row["lines"], held_out):
                skipped["evaluation_text"] += 1
            elif found is None:
                skipped["no_word_crops"] += 1
            else:
                chosen.append(_Job(split, row, str(root), found))
        jobs[split] = chosen[:max_pages][shard[0]::shard[1]]
    if missing := {job.page["id"] for todo in jobs.values() for job in todo} - set(credits):
        raise ValidationFailed(f"{len(missing)} pages have no credits, e.g. {min(missing)}")
    part = out.parent / f".{out.name}.partial"
    shutil.rmtree(part, ignore_errors=True)
    splits: dict[str, dict[str, Any]] = {}
    stats: Counter[str] = Counter()
    languages: set[str] = set()
    used: set[str] = set()
    for split, todo in jobs.items():
        (part / "images" / split).mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        for n, (made, counts) in enumerate(_cut_all(todo, part, seed, vocabulary, workers)):
            records += made
            stats.update(counts)
            if n % 200 == 0:
                print(f"{split} page {n}/{len(todo)}: {len(records)} strips", flush=True)
        if not records:
            shutil.rmtree(part / "images" / split)
            continue
        # fixed shuffled order: the first n records are then a fair sample of all languages and books
        records.sort(key=lambda r: hashlib.sha256(str(r["id"]).encode()).hexdigest())
        languages |= {r["language"] for r in records}
        used |= {r["meta"]["page"] for r in records}
        ann = part / f"{split}.jsonl"
        atomic_write_text(ann, "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records))
        splits[split] = {"annotations": ann.name, "sha256": sha256_file(ann), "count": len(records)}
    if not splits:
        raise ValidationFailed(f"no page gave a strip: {dict(skipped + stats)}")
    atomic_write_text(part / "attribution.jsonl",
                      "".join(json.dumps(credits[p], ensure_ascii=False) + "\n" for p in sorted(used)))
    doc["dataset"] |= {"collection_date": date.today().isoformat(),
                       "name": "Strips of neighbouring real words from public-domain books",
                       "description": f"Strips of {MIN_WORDS} to {MAX_WORDS} words cut from {src.dataset.id} "
                                      f"{src.dataset.version}; places and labels from its word crops (ADR-0051)."}
    doc["license"]["attribution_text"] = ("Transcriptions by Wikisource contributors (CC BY-SA 4.0); page, history and "
                                          "scan links per page in attribution.jsonl.")
    doc["annotation"] = {"format": "strata-lines-jsonl", "version": 1}
    doc["split_policy"] = {"description": "Book-disjoint (meta.cluster = scan file), also from both splits of the word "
                                          "sets; no book of an evaluation set in any split.",
                           "isolate_by": ["source_document"]}
    doc["root"] = "."
    doc["splits"] = splits
    doc["languages"] = sorted(languages)
    doc["scripts"] = sorted({LANGUAGE_SCRIPTS[x] for x in languages} | {"Latin"})
    doc["notes"] = json.dumps({"pages_skipped": dict(sorted(skipped.items())), "words": dict(sorted(stats.items())),
                               "seed": seed, "word_sets": [sha256_file(m) for m in word_manifests]})
    doc["known_limitations"] = ["Both end words of a strip have a labelled word crop: lines our reader read badly are "
                                "rare here.", "Old books only."]
    atomic_write_text(part / "manifest.yaml", dump_manifest(DatasetManifest.model_validate(doc)))
    part.rename(out)
    return out / "manifest.yaml"
