"""Word counts from real training pages for the language model (``PipelineConfig.word_counts``).

A set of counts is a directory ``<artifacts>/word-counts/<name>/`` with one ``<language>.tsv`` per language (word, tab,
count, most frequent first) and ``counts.json``: the SHA-256 of every file, the training manifests the words were
counted in, and how many pages were left out because their book or their text is in an evaluation set. The files are
plain text and checked against ``counts.json`` before they are read. They hold single words, never sentences.

Like a model, one set can be active: ``word-counts/active.json`` names it and holds the SHA-256 of its ``counts.json``.
The pipeline uses the active set by default, and deployment bundles ship it.

Pages of evaluation books are never counted: the title key of every page is compared with theirs (``book_key`` in
``data/wikisource.py``). Books that carry another title are found by their running text (``shares_text`` in
``data/page_alignment.py``), like for the word crops and the detector pages.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from strataocr.core.errors import IntegrityError, ValidationFailed
from strataocr.core.hashing import sha256_bytes, sha256_file
from strataocr.core.io import atomic_write_json, atomic_write_text
from strataocr.core.unicode import LANGUAGE_SCRIPTS, normalize

FORMAT = "strataocr-word-counts-v1"
INDEX = "counts.json"
ACTIVE = "active"  # PipelineConfig.word_counts value for "the active set, if there is one"
MAX_WORD = 40  # longer runs are joined words or noise
_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")


def counts_dir(artifacts: str | Path, name: str) -> Path:
    """Directory of the counts called ``name``. Names are single path components, never paths."""
    if not _NAME.fullmatch(name) or name == ACTIVE:
        raise ValidationFailed(f"invalid word counts name {name!r}")
    return Path(artifacts) / "word-counts" / name


def active_counts(artifacts: str | Path) -> str:
    """Name of the active set, "" when there is none. A changed or broken pointer is refused, never ignored."""
    file = Path(artifacts) / "word-counts" / f"{ACTIVE}.json"
    if not file.is_file():
        return ""
    try:
        entry = json.loads(file.read_text(encoding="utf-8"))
        name, digest = str(entry["name"]), entry["index_sha256"]
        index = counts_dir(artifacts, name) / INDEX
        if sha256_file(index) != digest:
            raise IntegrityError(f"active word counts {name!r} do not match {file.name}")
    except (OSError, ValueError, KeyError, TypeError, ValidationFailed) as exc:
        raise IntegrityError(f"{file.name} of the word counts is unreadable") from exc
    return name


def activate_counts(artifacts: str | Path, name: str | None) -> dict:
    """Make the set ``name`` the active one after verifying every file; ``None`` switches the active set off."""
    root = Path(artifacts) / "word-counts"
    file = root / f"{ACTIVE}.json"
    if name is None:
        file.unlink(missing_ok=True)
        return {"name": None}
    WordCounts(counts_dir(artifacts, name))
    entry = {"name": name, "index_sha256": sha256_file(counts_dir(artifacts, name) / INDEX),
             "activated_at": datetime.now(UTC).isoformat(timespec="seconds")}
    atomic_write_json(file, entry)
    return entry


def build_word_counts(manifests: Sequence[str | Path], evaluation: Sequence[str | Path], out: str | Path,
                      min_count: int = 1) -> dict:
    """Count the words of the ``train`` pages in ``manifests`` and write them to ``out``. Pages whose book is in any
    split of an ``evaluation`` manifest, or that share running text with one, are left out. A manifest that may not be
    used for training is refused."""
    from strataocr.data.license_policy import evaluate_license
    from strataocr.data.manifest import load_manifest, manifest_data_root
    from strataocr.data.page_alignment import evaluation_grams, shares_text
    from strataocr.data.wikisource import blocked_books, book_key
    from strataocr.recognition.language_model import words_of

    if not evaluation:
        raise ValidationFailed("word counts need the evaluation manifests whose books must be left out")
    blocked = set().union(*(blocked_books(Path(p)) for p in evaluation))
    held_out = set().union(*(evaluation_grams(Path(p)) for p in evaluation))
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    seen: set[str] = set()
    sources = []
    left_out = same_text = 0
    for path in manifests:
        manifest = load_manifest(path)
        decision = evaluate_license(manifest, "training-commercial")
        if not decision.allowed:
            raise ValidationFailed(f"{manifest.dataset.id}: {'; '.join(decision.reasons)}")
        split = manifest.splits.get("train")
        if split is None:
            raise ValidationFailed(f"{manifest.dataset.id} has no train split")
        file = manifest_data_root(path, manifest) / split.annotations
        if sha256_file(file) != split.sha256:
            raise IntegrityError(f"{manifest.dataset.id}: annotations do not match the manifest")
        pages = 0
        with file.open(encoding="utf-8") as fh:
            for raw in fh:
                rec = json.loads(raw)
                if rec["id"] in seen:
                    continue
                seen.add(rec["id"])
                if book_key(rec["meta"]["scan_file"]) in blocked:
                    left_out += 1
                    continue
                if shares_text(rec["lines"], held_out):
                    same_text += 1
                    continue
                pages += 1
                for line in rec["lines"]:
                    counts[rec["language"]].update(w for w in words_of(normalize(line)) if len(w) <= MAX_WORD)
        sources.append({"id": manifest.dataset.id, "version": manifest.dataset.version, "pages": pages,
                        "manifest_sha256": sha256_file(path), "annotations_sha256": split.sha256,
                        "license": manifest.license.spdx, "attribution": manifest.license.attribution_text})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for lang, words in sorted(counts.items()):
        kept = sorted(((w, n) for w, n in words.items() if n >= min_count), key=lambda x: (-x[1], x[0]))
        atomic_write_text(out / f"{lang}.tsv", "".join(f"{w}\t{n}\n" for w, n in kept))
        files[lang] = {"sha256": sha256_file(out / f"{lang}.tsv"), "words": len(kept), "running_words": words.total()}
    index = {"format": FORMAT, "min_count": min_count, "files": files, "sources": sources,
             "evaluation_manifests": [sha256_file(p) for p in evaluation], "pages_left_out": left_out,
             "pages_with_evaluation_text": same_text}
    atomic_write_json(out / INDEX, index)
    return index


class WordCounts:
    """Verified counts of one directory; each language is read when it is first needed. ``sha256`` is the checksum of
    ``counts.json``, which holds those of all other files."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        try:
            raw = (self.directory / INDEX).read_bytes()
            self.sha256 = hashlib.sha256(raw).hexdigest()
            index = json.loads(raw)
            if index["format"] != FORMAT:
                raise IntegrityError(f"unknown word counts format {index['format']!r}")
            self._sha256: dict[str, str] = {lang: f["sha256"] for lang, f in index["files"].items()}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise IntegrityError(f"word counts {self.directory.name!r} are missing or unreadable") from exc
        for lang, digest in self._sha256.items():
            file = self.directory / f"{lang}.tsv"
            if lang not in LANGUAGE_SCRIPTS or not file.is_file() or sha256_file(file) != digest:
                raise IntegrityError(f"word counts {self.directory.name!r}: {lang}.tsv does not match {INDEX}")

    def language(self, lang: str) -> dict[str, int]:
        """word -> count; empty for a language without counts."""
        if lang not in self._sha256:
            return {}
        data = (self.directory / f"{lang}.tsv").read_bytes()
        if sha256_bytes(data) != self._sha256[lang]:  # it may have changed since the start of the server
            raise IntegrityError(f"word counts {self.directory.name!r}: {lang}.tsv does not match {INDEX}")
        rows = (line.split("\t") for line in data.decode("utf-8").splitlines())
        return {word: int(n) for word, n in rows}
