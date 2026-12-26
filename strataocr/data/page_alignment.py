"""Word crops with correct labels from real pages that have a transcription but no geometry (T-090, ADR-0042).

Our own pipeline reads the page and gives every word a place; the human transcription says what the words really are.
The two word sequences are aligned: words read exactly right are anchors, and between two anchors a word is paired with
the transcribed word it most resembles. The label is always the **transcribed** word, so the crops also teach the words
the reader got wrong. Anything doubtful is left out: words outside anchored stretches, words split or joined
differently, pairs that look too different, and turned pages. No geometry or text from other OCR software is used.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import unicodedata
from collections import Counter
from collections.abc import Sequence
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from strataocr.core.errors import StrataError, ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.core.io import atomic_write_text, safe_join
from strataocr.core.unicode import LANGUAGE_SCRIPTS, normalize, script_histogram, validate_label
from strataocr.evaluation.metrics import levenshtein

if TYPE_CHECKING:
    from strataocr.pipeline.ocr import OCRPipeline

MAX_GAP = 40  # longer unmatched stretches are different text (tables, notes), not misreadings
SAME_COUNT_DISTANCE = 0.6  # share of letters that may differ when both sides of a gap have the same number of words
OTHER_DISTANCE = 0.34
GAP_COST = 0.55
MIN_EXACT_SHARE = 0.25  # a page read worse than this gives no reliable anchors
MAX_LABEL = 40
GRAM = 4  # words in a row that identify a text
MAX_SHARED_TEXT = 0.05  # share of a page's word sequences that may also occur in the evaluation set
CREDIT_FIELDS = ("page_url", "history_url", "revision_id", "text_license", "scan_file_url", "scan_license",
                 "scan_author")


def distance(a: str, b: str) -> float:
    return levenshtein(a, b) / max(len(a), len(b), 1)


def _pair_gap(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[int, int]]:
    """Cheapest monotone pairing of two short word lists: (ref index, hyp index)."""
    n, m = len(ref), len(hyp)
    d = np.array([[distance(r, h) for h in hyp] for r in ref])
    cost = np.zeros((n + 1, m + 1))
    cost[:, 0], cost[0, :] = np.arange(n + 1) * GAP_COST, np.arange(m + 1) * GAP_COST
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i, j] = min(cost[i - 1, j - 1] + d[i - 1, j - 1], cost[i - 1, j] + GAP_COST, cost[i, j - 1] + GAP_COST)
    out = []
    i, j = n, m
    while i and j:
        if cost[i, j] == cost[i - 1, j - 1] + d[i - 1, j - 1]:
            i, j = i - 1, j - 1
            out.append((i, j))
        elif cost[i, j] == cost[i - 1, j] + GAP_COST:
            i -= 1
        else:
            j -= 1
    return out[::-1]


def _split_or_joined(ref: Sequence[str], hyp: Sequence[str], i: int, j: int) -> bool:
    """Whether the detector's word ``j`` looks like two transcribed words, or like only a part of word ``i``."""
    d = distance(ref[i], hyp[j])
    joined = [ref[i - 1] + ref[i]] if i else []
    joined += [ref[i] + ref[i + 1]] if i + 1 < len(ref) else []
    parts = [hyp[j - 1] + hyp[j]] if j else []
    parts += [hyp[j] + hyp[j + 1]] if j + 1 < len(hyp) else []
    return (any(distance(x, hyp[j].replace(" ", "")) < d for x in joined)
            or any(distance(ref[i], x) < d for x in parts))


def edge_marks(word: str) -> tuple[int, int]:
    """Number of punctuation marks and symbols before and after the letters of a word."""
    marks = [unicodedata.category(c)[0] in "PS" for c in word]
    lead = marks.index(False) if False in marks else len(marks)
    trail = marks[::-1].index(False) if False in marks else 0
    return lead, trail


def printed_quotes(label: str, read: str) -> str:
    """``label`` with the curly quotation marks our reader saw at its edges: typists write straight ones for them."""
    lead, trail = edge_marks(label)
    out = list(label)
    for k in [*range(lead), *range(-trail, 0)]:
        curly = {'"': "“”", "'": "‘’"}.get(label[k], "")
        if len(read) >= lead + trail and read[k] in curly:
            out[k] = read[k]
    return "".join(out)


def align_words(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[int, int]]:
    """Trusted (ref index, hyp index) pairs, in order. Empty when too little of the page was read right."""
    pairs: list[tuple[int, int]] = []
    exact = 0
    ops = SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes()
    for k, (op, i1, i2, j1, j2) in enumerate(ops):
        if op == "equal":
            # a lone short match far from others may be a coincidence ("is", "।")
            if i2 - i1 > 1 or len(ref[i1]) > 3:
                pairs += zip(range(i1, i2), range(j1, j2), strict=True)
            exact += i2 - i1
        elif op == "replace" and 0 < k < len(ops) - 1 and max(i2 - i1, j2 - j1) <= MAX_GAP:
            limit = SAME_COUNT_DISTANCE if i2 - i1 == j2 - j1 else OTHER_DISTANCE
            for i, j in _pair_gap(ref[i1:i2], hyp[j1:j2]):
                if (distance(ref[i1 + i], hyp[j1 + j]) <= limit
                        and edge_marks(ref[i1 + i]) == edge_marks(hyp[j1 + j])  # a mark may be cut off the crop
                        and not _split_or_joined(ref, hyp, i1 + i, j1 + j)):
                    pairs.append((i1 + i, j1 + j))
    if not ref or exact / len(ref) < MIN_EXACT_SHARE:
        return []
    return pairs


def word_grams(lines: Sequence[str]) -> set[tuple[str, ...]]:
    """Sequences of ``GRAM`` words without punctuation: the same text in another edition still matches."""
    text = normalize(" ".join(lines))
    words = "".join(c for c in text if c.isspace() or unicodedata.category(c)[0] not in "PS").split()
    return {tuple(words[k:k + GRAM]) for k in range(len(words) - GRAM + 1)}


def evaluation_grams(manifest: Path) -> set[tuple[str, ...]]:
    """Word sequences of every page of an evaluation set, all splits."""
    from strataocr.data.manifest import annotation_rows

    out: set[tuple[str, ...]] = set()
    for row in annotation_rows(manifest):
        out |= word_grams(row["lines"])
    return out


def shares_text(lines: Sequence[str], held_out: set[tuple[str, ...]]) -> bool:
    """Whether a page has too much running text of the evaluation set (``evaluation_grams``) to be used for training,
    whatever its book is called."""
    grams = word_grams(lines)
    return len(grams & held_out) > MAX_SHARED_TEXT * len(grams)


def page_ids(manifest: Path) -> set[str]:
    """Ids of every record of a page dataset, all splits."""
    from strataocr.data.manifest import annotation_rows

    return {str(row["id"]) for row in annotation_rows(manifest)}


def cut_pages(words_manifest: Path) -> set[str]:
    """Ids of the pages that gave crops in a word-crop dataset. Pages it rejected are missing: they are tried again."""
    credits = words_manifest.parent / "attribution.jsonl"
    if not credits.is_file():
        raise ValidationFailed(f"{words_manifest} is not a word-crop dataset (no {credits.name})")
    return {str(json.loads(row)["page"]) for row in credits.read_text("utf-8").split("\n") if row.strip()}


def page_crops(pipe: OCRPipeline, data: bytes, lines: list[str], lang: str, *, pad: float, jitter: float,
               rng: np.random.Generator, max_words: int) -> tuple[list[tuple[np.ndarray, str, bool]], str | None]:
    """[(crop, label, was read right)] for one page, or a reason why the page gives none."""
    from strataocr.pipeline.ocr import crop_word
    from strataocr.preprocessing.input import InputLimits, decode_image

    page = pipe.process_bytes(data).pages[0]
    if page.error is not None:
        return [], "page_error"
    # rotation_applied also holds the small deskew angle; word polygons are on the original page either way, so only
    # pages read sideways or upside down are left out
    if round(page.rotation_applied / 90) % 4:
        return [], "page_turned"
    words = [w for b in page.blocks for ln in b.lines if not ln.rotation for w in ln.words]
    ref = normalize(" ".join(lines)).split()
    pairs = align_words(ref, [w.text for w in words])
    if not pairs:
        return [], "too_few_anchors"
    allowed = {LANGUAGE_SCRIPTS[lang], "Latin"}
    good = [(i, j) for i, j in pairs
            if len(ref[i]) <= MAX_LABEL and not validate_label(ref[i], allowed_scripts=allowed)
            and not pipe.recognizer.tok.unknown_chars(ref[i])]  # training refuses characters it has no token for
    wrong = [(i, j) for i, j in good if ref[i] != words[j].text]
    right = [(i, j) for i, j in good if ref[i] == words[j].text]
    # misread words teach the most, but a set of only hard cases would be one-sided
    n_wrong = min(len(wrong), max(max_words * 2 // 3, max_words - len(right)))
    n_right = min(len(right), max_words - n_wrong)
    wrong = [wrong[int(k)] for k in rng.choice(len(wrong), size=n_wrong, replace=False)]
    right = [right[int(k)] for k in rng.choice(len(right), size=n_right, replace=False)]
    gray = decode_image(data, InputLimits())
    out = []
    for i, j in sorted(wrong + right):
        poly = np.array([[p[0], p[1]] if isinstance(p, list | tuple) else [p.x, p.y] for p in words[j].polygon], float)
        height = float(np.ptp(poly[:, 1])) or 1.0
        poly = poly + rng.uniform(-jitter * height, jitter * height, size=poly.shape)
        crop = crop_word(gray, poly, pad, 0.0, upright=True)
        if min(crop.shape) >= 8:
            out.append((crop, printed_quotes(ref[i], words[j].text), ref[i] == words[j].text))
    return out, None


def build_crops(pages_manifest: Path, out: Path, pipe: OCRPipeline, dataset_id: str, version: str, *,
                evaluation_manifest: Path, pad: float = 0.25, jitter: float = 0.08, max_words: int = 150,
                seed: int = 42, shard: tuple[int, int] = (0, 1), skip_manifests: Sequence[Path] = ()) -> Path:
    """Write a ``strata-lines-jsonl`` word-crop dataset from a training page-text dataset. Splits stay book-disjoint.

    Pages that share running text with ``evaluation_manifest`` are dropped, whatever their book is called.
    Pages that gave crops in ``skip_manifests`` (earlier word-crop datasets) are left out; pages those rejected are not.
    """
    import cv2

    from strataocr.data.manifest import DatasetManifest, dump_manifest, load_manifest, manifest_data_root
    from strataocr.data.validate import validate_dataset

    src = load_manifest(pages_manifest)
    if src.annotation.format != "strata-pagetext-jsonl":
        raise ValidationFailed("page alignment needs a strata-pagetext-jsonl dataset")
    if "test" in src.splits or not validate_dataset(pages_manifest, purpose="training-commercial").passed:
        raise ValidationFailed("only a dataset that validates for training can be turned into training crops")
    if out.exists():
        raise ValidationFailed(f"{out} exists; choose a new directory or version")
    root = manifest_data_root(pages_manifest, src)
    held_out = evaluation_grams(evaluation_manifest)
    done = {pid for m in skip_manifests for pid in cut_pages(m)}
    part = out.parent / f".{out.name}.partial"
    shutil.rmtree(part, ignore_errors=True)
    splits: dict[str, dict[str, Any]] = {}
    credits: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    stats: Counter[str] = Counter()
    languages: set[str] = set()
    for split_no, (split, entry) in enumerate(sorted(src.splits.items())):
        (part / "images" / split).mkdir(parents=True, exist_ok=True)
        records = []
        rows = [json.loads(x) for x in safe_join(root, entry.annotations).read_text("utf-8").split("\n") if x.strip()]
        for n, page in enumerate(rows):
            if n % shard[1] != shard[0]:
                continue
            if page["id"] in done:
                skipped["done_earlier"] += 1
                continue
            if shares_text(page["lines"], held_out):
                skipped["evaluation_text"] += 1
                continue
            rng = np.random.default_rng([seed, split_no, n])
            try:
                crops, reason = page_crops(pipe, safe_join(root, page["image"]).read_bytes(), page["lines"],
                                           page["language"], pad=pad, jitter=jitter, rng=rng, max_words=max_words)
            except StrataError as exc:
                crops, reason = [], type(exc).__name__
            if reason:
                skipped[reason] += 1
                continue
            for k, (crop, text, right) in enumerate(crops):
                # an English word on an Indic page is an English word
                lang = "en" if set(script_histogram(text)) == {"Latin"} else page["language"]
                languages.add(lang)
                rid = f"{split}-{page['id']}-{k:03d}"
                rel = f"images/{split}/{rid}.png"
                if not cv2.imwrite(str(part / rel), crop):
                    raise OSError(f"failed to write {rel}")
                stats[f"{page['language']}:{'read_right' if right else 'misread'}"] += 1
                records.append({"id": rid, "image": rel, "sha256": sha256_file(part / rel), "text": text,
                                "language": lang, "width": int(crop.shape[1]), "height": int(crop.shape[0]),
                                "meta": {"page": page["id"], "cluster": page["meta"]["cluster"], "read_right": right}})
            credits.append({"page": page["id"], **{k: page["meta"].get(k) for k in CREDIT_FIELDS}})
            if n % 50 == 0:
                print(f"{split} page {n}/{len(rows)}: {len(records)} crops", flush=True)
        if records:
            # fixed shuffled order: the first n records are then a fair sample of all languages and books
            records.sort(key=lambda r: hashlib.sha256(str(r["id"]).encode()).hexdigest())
            ann = part / f"{split}.jsonl"
            ann.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records), "utf-8")
            splits[split] = {"annotations": ann.name, "sha256": sha256_file(ann), "count": len(records)}
    if not splits:
        raise ValidationFailed(f"no page gave usable crops: {dict(skipped)}")
    (part / "attribution.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in credits), "utf-8")
    doc = src.model_dump(mode="json")
    doc["dataset"] |= {"id": dataset_id, "version": version, "collection_date": date.today().isoformat(),
                       "name": "Real word crops from public-domain books",
                       "description": f"Word crops from {src.dataset.id} {src.dataset.version}, placed by StrataOCR "
                                      "and labelled with the human transcription (ADR-0042)."}
    doc["license"]["attribution_text"] = ("Transcriptions by Wikisource contributors (CC BY-SA 4.0); page, history and "
                                          "scan links per page in attribution.jsonl.")
    doc["annotation"] = {"format": "strata-lines-jsonl", "version": 1}
    doc["split_policy"] = {"description": "Book-disjoint (meta.cluster = scan file), as in the source pages.",
                           "isolate_by": ["source_document"]}
    doc["splits"] = splits
    doc["scripts"] = sorted({LANGUAGE_SCRIPTS[x] for x in languages} | {"Latin"})
    doc["languages"] = sorted(languages)
    readers = {k: v.version for k, v in (("recognizer", pipe.rec_ref), ("detector", pipe.det_ref)) if v}
    readers |= {k.removeprefix("recognizer_"): v.version for k, v in pipe.partner_refs.items()}
    doc["notes"] = json.dumps({"pages_skipped": dict(sorted(skipped.items())), "words": dict(sorted(stats.items())),
                               "readers": readers})
    doc["known_limitations"] = ["Only words our own reader could place: pages and words it fails on are missing.",
                                "Transcribers may modernise spelling, so a few labels differ from the print.",
                                "Old books only."]
    atomic_write_text(part / "manifest.yaml", dump_manifest(DatasetManifest.model_validate(doc)))
    part.rename(out)
    return out / "manifest.yaml"
