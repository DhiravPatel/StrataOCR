"""Synthetic full-page generator for text detection (and later layout/table work).

Each word is rendered as a tight ink mask and placed on a shared baseline, so word boxes are exact.
Regions are word-level (``level: word``) with ``category`` (layout role) and ``group``
(``b<block>-l<line>`` or ``t<table>-r<row>-c<col>``) so lines, blocks, reading order and table cells
can be reconstructed. Geometric page degradations transform every polygon with the same homography.

Layouts: paragraphs (1-3 columns, header/footer/page number), invoice (key-value + ruled table),
receipt (narrow column, right-aligned prices), form (labels, underlines, checkboxes), table page.
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from strataocr import __version__
from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_file, sha256_json
from strataocr.core.io import atomic_write_text
from strataocr.core.unicode import LANGUAGE_SCRIPTS, scripts_in
from strataocr.data.manifest import (
    AnnotationFormat,
    DatasetInfo,
    DatasetManifest,
    LicenseInfo,
    Origin,
    OriginType,
    Permission,
    Privacy,
    SplitEntry,
    SplitPolicy,
    Task,
    dump_manifest,
)
from strataocr.synthetic import oldprint
from strataocr.synthetic.corpus import CORPUS_VERSION, TextSampler
from strataocr.synthetic.degrade import (
    DegradationConfig,
    apply_homography,
    bitonal_scan,
    degrade,
    paper_texture,
    print_realism,
)
from strataocr.synthetic.fonts import DEFAULT_FONT_DIR, DEFAULT_INVENTORY, FontRegistry, require_complex_shaping
from strataocr.synthetic.render import render_mask_with_baseline, segment_runs, shear_mask, to_uint8
from strataocr.synthetic.words import WordSampler
from strataocr.synthetic.worn import worn_page

GENERATOR_ID = f"strataocr.synthetic.pages {__version__} r2"  # r2: hash-seed-independent font draws
SPLIT_ORDER = ("test", "validation", "train")
LAYOUTS = ("paragraphs", "invoice", "receipt", "form", "table", "letter", "book")


def long_s_word(word: str) -> str:
    """Old English orthography: s -> ſ except word-finally (before a non-letter) and next to an f (ſ was avoided
    before and after f in most printing)."""
    out = []
    for i, ch in enumerate(word):
        nxt = word[i + 1] if i + 1 < len(word) else ""
        prev = word[i - 1] if i else ""
        out.append("ſ" if ch == "s" and nxt.isalpha() and nxt != "f" and prev != "f" else ch)
    return "".join(out)


def _block_key(category: str, group: str) -> str:
    """Layout block a word belongs to: key/value words form one field per row; others group by block."""
    return group if category in ("key", "value") else group.split("-")[0]


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PagesDatasetMeta(_Cfg):
    id: str
    name: str
    version: str = "0.1.0"
    description: str
    maintainer: str = "StrataOCR contributors"


class PagesConfig(_Cfg):
    generator: str = "pages"
    seed: int = 99
    dataset: PagesDatasetMeta
    output_dir: str
    languages: dict[str, float]
    mix_language: str = "en"
    mix_prob: float = Field(0.1, ge=0, le=1)
    layouts: dict[str, float] = Field(default_factory=lambda: {k: 1.0 for k in LAYOUTS})
    splits: dict[str, int]
    page_width: tuple[int, int] = (760, 960)
    body_font_size: tuple[int, int] = (14, 24)
    degradation_probability: float = 0.6
    geometric_probability: float = 0.3
    figure_probability: float = Field(0.0, ge=0, le=1, description="per-column chance of a figure+caption")
    emit_blocks: bool = Field(False, description="also emit block-level layout regions with reading order")
    # Table variety (T-038). Both default to 0, which reproduces the original ruled, span-free tables byte for
    # byte (no extra RNG draws). When either is > 0, every table also emits per-cell ground truth
    # (``level: block``, ``category: table_cell``, ``group: t<k>-r<r>-c<c>-rs<rs>-cs<cs>``) and page meta
    # ``tables`` records each table's ruling style and span count.
    table_merge_probability: float = Field(
        0.0, ge=0, le=1, description="per-table chance of merged cells (row and/or column spans)"
    )
    table_unruled_probability: float = Field(
        0.0, ge=0, le=1, description="per-table chance of no ruling lines (or only a header underline)"
    )
    # T-047: unruled tables with more variety (styles none/header/booktabs/stripes, narrow gutters, per-column
    # alignment, multi-line cells, empty cells, cell boxes at the visible gutter midpoints). Off by default, which
    # keeps every earlier dataset byte-identical (no extra RNG draws).
    table_unruled_variety: bool = Field(False, description="varied unruled tables (T-047)")
    # T-062: a font inventory other than configs/fonts/inventory.yaml (e.g. inventory-v2.yaml with serif and
    # traditional typefaces). Unset = the default inventory; then the field is left out of the recorded config.
    font_inventory: str | None = None
    # T-062: per-page probability of letterpress print effects (ink spread/starve, aged paper, bitonal scanning),
    # drawn from a separate RNG stream. Unset (= 0) leaves every earlier dataset byte-identical.
    print_realism: float | None = Field(None, ge=0, le=1)
    # T-062: per-page probability that the page is letter-spaced like letterpress books (each akshara set apart,
    # 0.08-0.35 em; word spaces widen by the same amount). Words keep one box, so the detector learns to group spaced
    # letters. Own RNG stream; unset leaves every earlier dataset byte-identical.
    letter_spacing: float | None = Field(None, ge=0, le=1)
    # T-066: per-page probability that the page is set in an oblique (slanted) face, as many real Tamil/Telugu DTP
    # books are: every word is sheared 0.12-0.30 (tan of the slant) inside its upright box. Own RNG stream; unset
    # leaves every earlier dataset byte-identical.
    oblique: float | None = Field(None, ge=0, le=1)
    # T-066: "v2" syllable rules (corpus.TextSampler): Tamil without the anusvara and with dead consonants, Malayalam
    # with word-final chillus and viramas. Unset = v1, left out of the recorded config.
    syllables: Literal["v2"] | None = None
    # T-085 (spec v2 REQ-LAY-001): "v2" adds the layout classes footer, footnote, signature (a pen scribble above the
    # typed name in letters) and stamp (ring or box with short text) to suitable pages. Drawn from an own RNG stream
    # after the page layout; unset leaves every earlier dataset byte-identical.
    layout_classes: Literal["v2"] | None = None
    # T-089: per-page probability that an ENGLISH page is set in the old orthography with the long s (ſ): every s
    # except a word-final one and one next to an f becomes ſ, as in 17th-19th century printing (real Wikisource English
    # books use it; recognizers need vocabulary v2). Own RNG stream; unset leaves every earlier dataset byte-identical.
    long_s: float | None = Field(None, ge=0, le=1)
    # T-097 (ADR-0035): per-page probability of 1-3 short phrases printed sideways on free space, mostly in the
    # margins: ``vertical_up`` (reads bottom to top) and ``vertical_down`` words. Own RNG stream after the page layout;
    # unset leaves every earlier dataset byte-identical.
    vertical_text: float | None = Field(None, ge=0, le=1)
    # ADR-0037, ADR-0039: "v2"/"v3"/"v4" draw varied words (synthetic/words.py) instead of mostly the 50-word lists.
    # Changes every page, so only for new datasets; unset leaves every earlier dataset byte-identical. Overrides
    # ``syllables``.
    text: Literal["v2", "v3", "v4"] | None = None
    # T-103: per-page probability that a Hindi, Gujarati, Telugu or Malayalam page is set in old print
    # (synthetic/oldprint.py): old spellings (Telugu arasunna, Malayalam dot reph and u endings) and old letter forms
    # (Hindi old a, Gujarati two-piece o). Own RNG stream; unset leaves every earlier dataset byte-identical.
    old_print: float | None = Field(None, ge=0, le=1)
    # Per-page probability of worn letterpress and book-scan tones (synthetic/worn.py). On such a page they replace
    # ``print_realism`` and the photometric degradations; rotation and perspective stay. Own RNG stream; unset leaves
    # every earlier dataset byte-identical.
    worn_print: float | None = Field(None, ge=0, le=1)
    workers: int = Field(4, ge=1, le=32)

    @field_validator("layouts")
    @classmethod
    def _known_layouts(cls, v: dict[str, float]) -> dict[str, float]:
        unknown = sorted(set(v) - set(LAYOUT_FNS))
        if unknown:
            raise ValueError(f"unknown layouts {unknown}; known: {sorted(LAYOUT_FNS)}")
        if not v or any(w < 0 for w in v.values()) or sum(v.values()) <= 0:
            raise ValueError("layout weights must be >= 0 with a positive sum")
        return v


# Optional fields added after datasets were published: omitted from the recorded/hashed config while unset, so those
# datasets keep their generator_config_sha256 (the RC builder compares it) and their bytes.
_ADDED_OPTIONAL = ("font_inventory", "print_realism", "letter_spacing", "oblique", "syllables", "layout_classes",
                   "long_s", "vertical_text", "text", "old_print", "worn_print")


def config_dict(cfg: BaseModel) -> dict:
    d = cfg.model_dump(mode="json")
    for k in _ADDED_OPTIONAL:
        if k in d and d[k] is None:
            del d[k]
    if d.get("upright_tall_words") is False:  # CropsConfig flag added after RC6: same rule
        del d["upright_tall_words"]
    return d


def license_evidence(text: str | None) -> str:
    extra = " Unicode CLDR words are Unicode-3.0 (strataocr/synthetic/lexicon/cldr/README.md)." if text else ""
    if text == "v4":
        extra += " Frequent words: CC0-1.0 text (strataocr/synthetic/lexicon/words/README.md)."
    return "All inputs are repository-authored (CC0-1.0) or OFL-1.1 fonts pinned by SHA-256." + extra


def text_components(text: str | None) -> list[str]:
    out = ["Unicode-3.0: CLDR 47 names (strataocr/synthetic/lexicon/cldr)"] if text else []
    if text == "v4":
        out.append("CC0-1.0: Common Voice and Wikidata words (strataocr/synthetic/lexicon/words)")
    return out


def load_pages_config(path: str | Path) -> PagesConfig:
    return PagesConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


_REGISTRIES: dict[str, FontRegistry] = {}


def _registry(inventory: str | None = None) -> FontRegistry:
    key = str(inventory or DEFAULT_INVENTORY)
    if key not in _REGISTRIES:
        _REGISTRIES[key] = FontRegistry.load(key, DEFAULT_FONT_DIR)
    return _REGISTRIES[key]


@dataclass
class _Composer:
    rng: np.random.Generator
    reg: FontRegistry
    sampler: TextSampler
    lang: str
    mix_lang: str
    mix_prob: float
    width: int
    height: int
    ink: np.ndarray = field(init=False)
    regions: list[dict] = field(default_factory=list)
    fonts: dict[tuple[str, str], str] = field(default_factory=dict)
    figure_prob: float = 0.0
    figures: list[dict] = field(default_factory=list)
    table_merge_prob: float = 0.0
    table_unruled_prob: float = 0.0
    table_unruled_variety: bool = False
    table_cells: list[dict] = field(default_factory=list)  # per-cell GT (only when table variety is enabled)
    tables: list[dict] = field(default_factory=list)  # per-table meta (only when table variety is enabled)
    sequence: list[str] = field(default_factory=list)  # block keys in generation (= reading) order
    tracking: float = 0.0  # letter spacing, fraction of the font size (PagesConfig.letter_spacing)
    slant: float = 0.0  # oblique shear, tan of the slant angle (PagesConfig.oblique)
    long_s: bool = False  # PagesConfig.long_s drew this page: English words use the long s
    old_print: bool = False  # PagesConfig.old_print drew this page (synthetic/oldprint.py)
    old_rng: np.random.Generator | None = None  # own stream for old spellings
    marks: list[dict] = field(default_factory=list)  # non-word ink that belongs to a block: {key, box, category}
    classes_v2: bool = False  # PagesConfig.layout_classes == "v2"

    def free(self, x0: int, y0: int, x1: int, y1: int) -> bool:
        """True when the rectangle lies on the page and holds no ink yet."""
        if x0 < 0 or y0 < 0 or x1 > self.width or y1 > self.height or x1 <= x0 or y1 <= y0:
            return False
        return not bool(self.ink[y0:y1, x0:x1].any())

    def mark(self, key: str, box: tuple[int, int, int, int], category: str, before: str | None = None) -> None:
        """Record non-word ink (a scribble, a stamp ring) as part of block ``key`` with a fixed layout category."""
        self.marks.append({"key": key, "box": box, "category": category})
        if key not in self.sequence:
            if before is not None and before in self.sequence:
                self.sequence.insert(self.sequence.index(before), key)
            else:
                self.sequence.append(key)

    def __post_init__(self) -> None:
        self.ink = np.zeros((self.height, self.width), np.float32)
        for weight in ("regular", "bold"):
            # sorted(): set iteration order depends on PYTHONHASHSEED and would make RNG draws non-reproducible
            for script in sorted({LANGUAGE_SCRIPTS[self.lang], LANGUAGE_SCRIPTS[self.mix_lang], "Latin"}):
                opts = self.reg.for_script(script, weight)
                self.fonts[(script, weight)] = opts[int(self.rng.integers(0, len(opts)))].id

    def sample_word(self, lang: str | None = None) -> tuple[str, str]:
        if lang is None:
            lang = self.mix_lang if self.rng.random() < self.mix_prob else self.lang
        for _ in range(20):
            w = self.sampler.word(lang, self.rng)
            present = scripts_in(w)
            if not present or LANGUAGE_SCRIPTS[lang] in present:
                return self._old(w, lang), lang
        return self._old(w, lang), lang

    def _old(self, w: str, lang: str) -> str:
        if self.long_s and lang == "en":
            return long_s_word(w)
        if self.old_print and lang == self.lang and self.old_rng is not None:
            return oldprint.old_spelling(w, lang, self.old_rng)
        return w

    def _render(self, text: str, size: int, bold: bool) -> tuple[np.ndarray, int]:
        if self.old_print:
            text = oldprint.old_drawing(text, self.lang)  # drawn form only: the caller keeps the label
        weight = "bold" if bold else "regular"
        primary = {s: self.reg.by_id[self.fonts[(s, weight)]] for s in scripts_in(text) if (s, weight) in self.fonts}
        primary.setdefault(
            LANGUAGE_SCRIPTS[self.lang], self.reg.by_id[self.fonts[(LANGUAGE_SCRIPTS[self.lang], weight)]]
        )
        fallback = self.reg.by_id[self.fonts[("Latin", weight)]]
        last = tuple(f for f in sorted(self.reg.fonts, key=lambda f: f.id) if f.weight == weight)
        mask, base = render_mask_with_baseline(segment_runs(text, primary, fallback, last), size, self.tracking)
        return (shear_mask(mask, self.slant) if self.slant else mask), base

    def word_width(self, text: str, size: int, bold: bool = False) -> int:
        return self._render(text, size, bold)[0].shape[1]

    def place(
        self, text: str, lang: str, x: int, baseline: int, size: int, *, bold: bool = False, category: str, group: str
    ) -> int | None:
        """Place a word with its baseline at ``baseline``; returns the right edge or None if it doesn't fit."""
        present = scripts_in(text)
        if present and LANGUAGE_SCRIPTS[lang] not in present:
            # e.g. "INV-123" or "12-Mar-2024" sampled for an Indic page: label by the script actually written.
            lang = "en" if "Latin" in present else lang
        mask, base_off = self._render(text, size, bold)
        h, w = mask.shape
        y = baseline - base_off
        if x < 0 or y < 0 or x + w > self.width or y + h > self.height:
            return None
        region = self.ink[y : y + h, x : x + w]
        np.maximum(region, mask, out=region)
        key = _block_key(category, group)
        if key not in self.sequence:
            self.sequence.append(key)
        self.regions.append(
            {
                "polygon": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                "level": "word",
                "text": text,
                "language": lang,
                "category": category,
                "group": group,
            }
        )
        return x + w

    def line_of_words(
        self,
        x0: int,
        x1: int,
        baseline: int,
        size: int,
        *,
        bold=False,
        category: str,
        group: str,
        max_words: int = 50,
        words: list[tuple[str, str]] | None = None,
    ) -> int:
        """Fill [x0, x1] with words; returns the number placed."""
        space = max(3, int(size * (0.33 + self.tracking)))
        x = x0
        n = 0
        while n < max_words:
            if words is not None:
                if n >= len(words):
                    break
                text, lang = words[n]
            else:
                text, lang = self.sample_word()
            w = self.word_width(text, size, bold)
            if x + w > x1:
                break
            end = self.place(text, lang, x, baseline, size, bold=bold, category=category, group=group)
            if end is None:
                break
            x = end + space
            n += 1
        return n

    def figure(self, x0: int, y0: int, w: int, h: int, key: str) -> None:
        """Draw a synthetic figure (frame + chart-like shapes) and record it as a block (no text)."""
        rng = self.rng
        cv2.rectangle(self.ink, (x0, y0), (x0 + w, y0 + h), float(rng.uniform(0.5, 1.0)), 1)
        kind = int(rng.integers(0, 3))
        if kind == 0:  # bar chart
            n = int(rng.integers(3, 9))
            bw = max(2, (w - 20) // (2 * n))
            for i in range(n):
                bh = int(rng.uniform(0.15, 0.85) * (h - 20))
                bx = x0 + 10 + i * 2 * bw
                cv2.rectangle(
                    self.ink, (bx, y0 + h - 10 - bh), (bx + bw, y0 + h - 10), float(rng.uniform(0.3, 0.9)), -1
                )
        elif kind == 1:  # line plot
            xs = np.linspace(x0 + 10, x0 + w - 10, 12)
            ys = y0 + 10 + rng.uniform(0, 1, 12) * (h - 20)
            pts = np.stack([xs, ys], 1).astype(np.int32)
            cv2.polylines(self.ink, [pts], False, 1.0, 2)
        else:  # photo-like blobs
            for _ in range(int(rng.integers(3, 8))):
                cx, cy = int(rng.integers(x0 + 5, x0 + w - 5)), int(rng.integers(y0 + 5, y0 + h - 5))
                rad = int(rng.integers(5, max(6, min(w, h) // 4)))
                cv2.circle(self.ink, (cx, cy), rad, float(rng.uniform(0.2, 0.8)), -1)
            self.ink[y0 + 1 : y0 + h, x0 + 1 : x0 + w] = cv2.GaussianBlur(
                self.ink[y0 + 1 : y0 + h, x0 + 1 : x0 + w], (0, 0), 2.0
            )
        if key not in self.sequence:
            self.sequence.append(key)
        self.figures.append({"key": key, "box": (x0, y0, x0 + w, y0 + h)})

    def hline(self, x0: int, x1: int, y: int, thickness: int = 1) -> None:
        cv2.line(self.ink, (x0, y), (x1, y), 1.0, thickness)

    def vline(self, x: int, y0: int, y1: int, thickness: int = 1) -> None:
        cv2.line(self.ink, (x, y0), (x, y1), 1.0, thickness)

    # --- T-092 (ADR-0030): newspaper and journal pages. Used only by the layouts added there, so the RNG draws of
    # every earlier layout are unchanged.

    def justified_line(
        self,
        x0: int,
        x1: int,
        baseline: int,
        size: int,
        *,
        category: str,
        group: str,
        bold: bool = False,
        indent: int = 0,
        justify: bool = True,
        max_words: int = 60,
    ) -> int:
        """Fill [x0 + indent, x1] with words and, if ``justify``, stretch the spaces so the line ends at x1 (as in
        printed columns, whose gutters are then straight). Returns the number of words placed."""
        space = max(2, int(size * (0.3 + self.tracking)))
        items: list[tuple[str, str, int]] = []
        total = 0
        while len(items) < max_words:
            text, lang = self.sample_word()
            w = self.word_width(text, size, bold)
            need = total + (space if items else 0) + w
            if x0 + indent + need > x1:
                break
            items.append((text, lang, w))
            total = need
        if not items:
            return 0
        extra = x1 - x0 - indent - total
        gaps = len(items) - 1
        step = extra / gaps if justify and gaps and extra < size * 2.5 else 0.0
        x = float(x0 + indent)
        n = 0
        for text, lang, _ in items:
            end = self.place(text, lang, int(round(x)), baseline, size, bold=bold, category=category, group=group)
            if end is None:
                break
            n += 1
            x = end + space + step
        return n

    def centered_words(self, x0: int, x1: int, baseline: int, size: int, words: list[tuple[str, str]], *,
                       bold: bool, category: str, group: str) -> int:
        """Place ``words`` centred in [x0, x1] (as many as fit)."""
        space = max(3, int(size * 0.3))
        widths = [self.word_width(t, size, bold) for t, _ in words]
        while widths and sum(widths) + space * (len(widths) - 1) > x1 - x0:
            widths.pop()
        if not widths:
            return 0
        x = x0 + (x1 - x0 - (sum(widths) + space * (len(widths) - 1))) // 2
        n = 0
        for (t, lang), _w in zip(words, widths, strict=False):
            end = self.place(t, lang, x, baseline, size, bold=bold, category=category, group=group)
            if end is None:
                break
            x = end + space
            n += 1
        return n

    def photo(self, x0: int, y0: int, w: int, h: int, key: str) -> None:
        """A photograph-like figure: a smooth random tone field, sometimes halftone-screened, sometimes framed."""
        rng = self.rng
        if w < 8 or h < 8:
            return
        gh, gw = int(rng.integers(3, 7)), int(rng.integers(3, 7))
        field_ = cv2.resize(rng.uniform(0.0, 1.0, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        detail = cv2.GaussianBlur(rng.uniform(0, 1, (h, w)).astype(np.float32), (0, 0), float(rng.uniform(1.0, 3.0)))
        tone = np.clip(0.15 + 0.6 * field_ + 0.5 * (detail - 0.5), 0.0, 1.0)
        if rng.random() < 0.4:  # halftone screen
            period = int(rng.integers(3, 6))
            yy, xx = np.mgrid[0:h, 0:w]
            screen = ((np.sin(xx * np.pi * 2 / period) * np.sin(yy * np.pi * 2 / period)) + 1) / 2
            tone = (tone > screen).astype(np.float32) * float(rng.uniform(0.7, 1.0))
        region = self.ink[y0 : y0 + h, x0 : x0 + w]
        np.maximum(region, tone[: region.shape[0], : region.shape[1]], out=region)
        if rng.random() < 0.5:
            cv2.rectangle(self.ink, (x0, y0), (x0 + w - 1, y0 + h - 1), 1.0, 1)
        if key not in self.sequence:
            self.sequence.append(key)
        self.figures.append({"key": key, "box": (x0, y0, x0 + w, y0 + h)})

    def diagram(self, x0: int, y0: int, w: int, h: int, key: str, size: int) -> None:
        """Line art like a chemical structure: one or two hexagon rings, bonds and short Latin labels. The labels
        are words of the figure's block (category ``diagram_label``), as on real journal pages. The figure box is
        the tight box around what was drawn."""
        rng = self.rng
        before = self.ink[y0 : y0 + h, x0 : x0 + w].copy()
        fs = max(9, int(size * 0.85))
        rad = max(6, int(min(w * 0.18, h * 0.32)))
        rings = 2 if w > rad * 7 and rng.random() < 0.5 else 1
        cy = y0 + h // 2
        cx0 = x0 + int(w * rng.uniform(0.3, 0.45))
        centres = [(cx0, cy)] + ([(cx0 + int(rad * 1.73), cy)] if rings == 2 else [])
        th = int(rng.integers(1, 3))
        for cx, cyy in centres:
            pts = np.array([(cx + rad * np.cos(np.pi / 6 + k * np.pi / 3),
                             cyy + rad * np.sin(np.pi / 6 + k * np.pi / 3)) for k in range(6)], np.int32)
            cv2.polylines(self.ink, [pts], True, 1.0, th, cv2.LINE_AA)
            if rng.random() < 0.5:
                cv2.circle(self.ink, (cx, cyy), int(rad * 0.55), 1.0, th, cv2.LINE_AA)
        labels = ("NO2", "CH3", "F3C", "N", "OH", "Cl", "C2H5", "NH2", "COOH", "Br", "OCH3", "H")
        bond = int(rad * rng.uniform(0.5, 0.9))
        n = 0
        # (anchor point on a ring, direction): left of the first ring, right of the last, above/below the first
        sites = [((centres[0][0] - rad, cy), (-1, 0)), ((centres[-1][0] + rad, cy), (1, 0))]
        sites += [((centres[0][0], cy - rad), (0, -1)), ((centres[0][0], cy + rad), (0, 1))]
        for (ax, ay), (dx, dy) in sites:
            if n and rng.random() < 0.35:
                continue
            text = labels[int(rng.integers(0, len(labels)))]
            tw = self.word_width(text, fs)
            ex, ey = ax + dx * bond, ay + dy * bond
            tx = ex - tw - 2 if dx < 0 else (ex + 2 if dx > 0 else ex - tw // 2)
            base = ey + fs // 3 if dy == 0 else (ey - 2 if dy < 0 else ey + fs)
            if tx < x0 or tx + tw > x0 + w or base - fs < y0 or base + 2 > y0 + h:
                continue
            cv2.line(self.ink, (int(ax), int(ay)), (int(ex), int(ey)), 1.0, th, cv2.LINE_AA)
            if self.place(text, "en", int(tx), int(base), fs, category="diagram_label", group=f"{key}-l{n}"):
                n += 1
        drawn = np.argwhere(self.ink[y0 : y0 + h, x0 : x0 + w] > before + 0.05)
        if drawn.size == 0:
            return
        (ty0, tx0), (ty1, tx1) = drawn.min(0), drawn.max(0)
        box = (x0 + int(tx0) - 2, y0 + int(ty0) - 2, x0 + int(tx1) + 3, y0 + int(ty1) + 3)
        if key not in self.sequence:
            self.sequence.append(key)
        self.figures.append({"key": key, "box": box})


def _layout_paragraphs(c: _Composer, body: int) -> None:
    rng = c.rng
    margin = int(c.width * rng.uniform(0.06, 0.1))
    cols = int(rng.choice([1, 1, 2, 2, 3]))
    gutter = int(c.width * 0.04)
    y = margin
    block = 0
    if rng.random() < 0.6:  # running header
        c.line_of_words(
            margin,
            c.width - margin,
            y + body,
            max(10, body - 4),
            category="header",
            group=f"b{block}-l0",
            max_words=int(rng.integers(2, 6)),
        )
        block += 1
        y += int(body * 2.2)
    title = int(body * rng.uniform(1.5, 2.2))
    c.line_of_words(
        margin,
        c.width - margin,
        y + title,
        title,
        bold=True,
        category="title",
        group=f"b{block}-l0",
        max_words=int(rng.integers(1, 6)),
    )
    block += 1
    y += int(title * 1.8)
    col_w = (c.width - 2 * margin - (cols - 1) * gutter) // cols
    bottom = c.height - margin - body * 3
    for col in range(cols):
        x0 = margin + col * (col_w + gutter)
        yy = y
        line = 0
        while yy + body * 2 < bottom:
            if rng.random() < 0.08:  # heading inside column
                block += 1
                line = 0
                yy += body
                c.line_of_words(
                    x0,
                    x0 + col_w,
                    yy + body,
                    int(body * 1.2),
                    bold=True,
                    category="heading",
                    group=f"b{block}-l0",
                    max_words=4,
                )
                yy += int(body * 2)
                block += 1
                continue
            if c.figure_prob > 0 and line == 0 and rng.random() < c.figure_prob:
                fh = int(body * rng.uniform(5, 10))
                if yy + fh + body * 3 < bottom:
                    block += 1
                    fw = int(col_w * rng.uniform(0.6, 1.0))
                    c.figure(x0, yy, fw, fh, f"f{block}")
                    yy += fh + int(body * 0.6)
                    block += 1
                    c.line_of_words(
                        x0,
                        x0 + col_w,
                        yy + body,
                        max(10, body - 3),
                        category="caption",
                        group=f"c{block}-l0",
                        max_words=int(rng.integers(3, 9)),
                    )
                    yy += int(body * 2.2)
                    block += 1
                    continue
            ls = rng.uniform(1.3, 1.7)
            c.line_of_words(x0, x0 + col_w, yy + body, body, category="paragraph", group=f"b{block}-l{line}")
            line += 1
            yy += int(body * ls) + 2
            if rng.random() < 0.15:  # paragraph break
                block += 1
                line = 0
                yy += body
        block += 1
    if rng.random() < 0.7:  # page number footer
        num = str(int(rng.integers(1, 400)))
        c.place(
            num, "en", c.width // 2, c.height - margin, max(10, body - 2), category="page_number", group=f"b{block}-l0"
        )


def _table(c: _Composer, x0: int, y0: int, width: int, rows: int, cols: int, body: int, tid: int) -> int:
    if c.table_merge_prob > 0 or c.table_unruled_prob > 0:
        return _table_v2(c, x0, y0, width, rows, cols, body, tid)
    rng = c.rng
    row_h = int(body * 2.0)
    weights = rng.uniform(0.6, 1.6, size=cols)
    widths = (weights / weights.sum() * width).astype(int)
    xs = [x0, *list(x0 + np.cumsum(widths))]
    for r in range(rows + 1):
        c.hline(x0, xs[-1], y0 + r * row_h)
    for x in xs:
        c.vline(x, y0, y0 + rows * row_h)
    for r in range(rows):
        for k in range(cols):
            pad = max(3, body // 3)
            numeric = k == cols - 1 and r > 0
            words = [(c.sampler.numeric_token(c.lang, rng), c.lang)] if numeric else None
            c.line_of_words(
                xs[k] + pad,
                xs[k + 1] - pad,
                y0 + r * row_h + int(row_h * 0.7),
                body,
                bold=(r == 0),
                category="table_header" if r == 0 else "table_cell",
                group=f"t{tid}-r{r}-c{k}",
                max_words=int(rng.integers(1, 4)),
                words=words,
            )
    return y0 + rows * row_h


def _sample_merges(rng: np.random.Generator, rows: int, cols: int) -> list[tuple[int, int, int, int]]:
    """Non-overlapping merged cells (row, col, row_span, col_span).

    Every internal ruling line stays visible in at least one row/column, otherwise the grid could not be recovered
    from the image (e.g. two row spans side by side over all columns are just one taller row)."""
    label = np.full((rows, cols), -1)
    merges: list[tuple[int, int, int, int]] = []
    for _ in range(int(rng.integers(1, 4))):
        if rng.random() < 0.5 and cols >= 3:  # column span (header groups or body cells)
            cs = int(rng.integers(2, min(3, cols - 1) + 1))
            rs = 1
        elif rows >= 4:  # row span in the body
            rs = int(rng.integers(2, min(3, rows - 2) + 1))
            cs = 1
        else:
            continue
        r = int(rng.integers(0 if rs == 1 else 1, rows - rs + 1))
        k = int(rng.integers(0, cols - cs + 1))
        if (label[r : r + rs, k : k + cs] >= 0).any():
            continue
        trial = label.copy()
        trial[r : r + rs, k : k + cs] = len(merges)
        hidden_h = (trial[:-1] == trial[1:]) & (trial[:-1] >= 0)  # line between rows i, i+1 hidden at column k
        hidden_v = (trial[:, :-1] == trial[:, 1:]) & (trial[:, :-1] >= 0)
        if hidden_h.all(axis=1).any() or hidden_v.all(axis=0).any():
            continue
        label = trial
        merges.append((r, k, rs, cs))
    return merges


def _table_v2(c: _Composer, x0: int, y0: int, width: int, rows: int, cols: int, body: int, tid: int) -> int:
    """Table with optional merged cells and optional ruling removal (only used when table variety is on)."""
    rng = c.rng
    row_h = int(body * 2.0)
    unruled = bool(rng.random() < c.table_unruled_prob)
    if unruled and c.table_unruled_variety:
        return _table_unruled_v3(c, x0, y0, width, rows, cols, body, tid)
    style = ("header" if rng.random() < 0.5 else "none") if unruled else "full"
    merges = _sample_merges(rng, rows, cols) if (not unruled and rng.random() < c.table_merge_prob) else []
    weights = rng.uniform(0.6, 1.6, size=cols)
    widths = (weights / weights.sum() * width).astype(int)
    xs = [x0, *list(x0 + np.cumsum(widths))]
    ys = [y0 + r * row_h for r in range(rows + 1)]
    anchor = {(r, k): (rs, cs) for r, k, rs, cs in merges}
    covered: dict[tuple[int, int], tuple[int, int]] = {}
    for r, k, rs, cs in merges:
        for rr in range(r, r + rs):
            for kk in range(k, k + cs):
                covered[(rr, kk)] = (r, k)
    if style == "full":
        for r in range(rows + 1):  # horizontal line r, drawn per column; skipped inside a row span
            for k in range(cols):
                a, b = covered.get((r - 1, k)), covered.get((r, k))
                if 0 < r < rows and a is not None and a == b:
                    continue
                c.hline(xs[k], xs[k + 1], ys[r])
        for k in range(cols + 1):  # vertical line k, drawn per row; skipped inside a column span
            for r in range(rows):
                a, b = covered.get((r, k - 1)), covered.get((r, k))
                if 0 < k < cols and a is not None and a == b:
                    continue
                c.vline(xs[k], ys[r], ys[r + 1])
    elif style == "header":
        c.hline(x0, xs[-1], ys[1])  # header underline only
    pad = max(3, body // 3) if style == "full" else max(4, int(body * 0.9))  # unruled: whitespace gutters
    n_spans = 0
    for r in range(rows):
        for k in range(cols):
            if (r, k) in covered and covered[(r, k)] != (r, k):
                continue
            rs, cs = anchor.get((r, k), (1, 1))
            n_spans += int(rs > 1 or cs > 1)
            numeric = k == cols - 1 and r > 0 and cs == 1
            words = [(c.sampler.numeric_token(c.lang, rng), c.lang)] if numeric else None
            # Row-spanning text is top-aligned in its first row; column-spanning text runs across the span.
            c.line_of_words(
                xs[k] + pad,
                xs[k + cs] - pad,
                ys[r] + int(row_h * 0.7),
                body,
                bold=(r == 0),
                category="table_header" if r == 0 else "table_cell",
                group=f"t{tid}-r{r}-c{k}",
                max_words=int(rng.integers(1, 4)) + (cs - 1),
                words=words,
            )
            c.table_cells.append(
                {"group": f"t{tid}-r{r}-c{k}-rs{rs}-cs{cs}", "box": (xs[k], ys[r], xs[k + cs], ys[r + rs])}
            )
    c.tables.append({"id": f"t{tid}", "ruling": style, "rows": rows, "cols": cols, "spans": n_spans})
    return y0 + rows * row_h


UNRULED_STYLES = ("none", "header", "booktabs", "stripes")
ALIGNMENTS = ("left", "right", "center")


def _cell_lines(c: _Composer, inner: int, body: int, bold: bool, n_lines: int, last_words: int,
                numeric: bool) -> list[list[tuple[str, str, int]]]:
    """Sample a cell's text as lines that each fit ``inner`` px: (text, lang, width) per word. All lines but the
    last are filled to the width (a wrapped cell); the last holds at most ``last_words`` words."""
    space = max(3, int(body * (0.33 + c.tracking)))
    if numeric:
        tok = c.sampler.numeric_token(c.lang, c.rng)
        w = c.word_width(tok, body, bold)
        return [[(tok, c.lang, w)]] if w <= inner else []
    lines: list[list[tuple[str, str, int]]] = []
    for i in range(n_lines):
        cap = last_words if i == n_lines - 1 else 50
        line: list[tuple[str, str, int]] = []
        used = 0
        while len(line) < cap:
            text, lang = c.sample_word()
            w = c.word_width(text, body, bold)
            need = w + (space if line else 0)
            if used + need > inner:
                break
            line.append((text, lang, w))
            used += need
        if not line:
            break
        lines.append(line)
    return lines


def _table_unruled_v3(c: _Composer, x0: int, y0: int, width: int, rows: int, cols: int, body: int, tid: int) -> int:
    """Varied unruled table (T-047). No merged cells. Cell boxes follow the *visible* structure: column and row
    boundaries sit at the midpoint of the whitespace gutter between neighbouring text, so the separator targets do
    not depend on invisible layout parameters (e.g. where a right-aligned column's box starts)."""
    rng = c.rng
    space = max(3, int(body * (0.33 + c.tracking)))
    style = UNRULED_STYLES[int(rng.integers(0, len(UNRULED_STYLES)))]
    pad = max(2, int(round(body * rng.uniform(0.3, 0.9))))  # half gutter: 0.6-1.8 x body between columns
    floor = 2 * pad + 3 * body  # every column can hold a few characters
    cols = max(2, min(cols, width // floor))
    floor = min(floor, width // cols)
    weights = rng.uniform(0.6, 1.6, size=cols)
    widths = (floor + (width - cols * floor) * weights / weights.sum()).astype(int)
    xs = [x0, *list(x0 + np.cumsum(widths))]
    align = []
    for k in range(cols):
        a = "left" if k == 0 and rng.random() < 0.8 else ALIGNMENTS[int(rng.integers(0, len(ALIGNMENTS)))]
        align.append(a)
    numeric_last = bool(rng.random() < 0.7)
    multiline = bool(rng.random() < 0.5)
    ragged = bool(rng.random() < 0.4)
    blank_stub = bool(rng.random() < 0.2)  # empty top-left header cell
    line_pitch = int(round(body * rng.uniform(1.15, 1.35)))
    row_gap = int(round(body * rng.uniform(0.7, 1.2)))
    # Plan the text of every cell first, then fit the table on the page, then draw.
    plan: list[list[list[list[tuple[str, str, int]]]]] = []
    for r in range(rows):
        row_plan: list[list[list[tuple[str, str, int]]]] = []
        for k in range(cols):
            inner = widths[k] - 2 * pad
            empty = (r == 0 and k == 0 and blank_stub) or (r > 0 and k > 0 and ragged and rng.random() < 0.18)
            if empty:
                row_plan.append([])
                continue
            n_lines = 1
            if multiline and k < cols - 1 and rng.random() < (0.25 if r == 0 else 0.3):
                n_lines = int(rng.integers(2, 4))
            numeric = numeric_last and k == cols - 1 and r > 0
            row_plan.append(_cell_lines(c, inner, body, r == 0, n_lines, int(rng.integers(1, 4)), numeric))
        plan.append(row_plan)
    for k in range(cols):  # a column with no text cannot be seen: give its first body row some text back
        if not any(plan[r][k] for r in range(rows)):
            plan[1 if rows > 1 else 0][k] = _cell_lines(c, widths[k] - 2 * pad, body, rows == 1, 1, 1, False)
    for r in range(rows):  # a row with no text cannot be seen either
        if not any(plan[r]):
            plan[r][0] = _cell_lines(c, widths[0] - 2 * pad, body, r == 0, 1, 1, False)
    avail = c.height - int(c.width * 0.05) - y0

    def heights() -> list[int]:
        return [max(1, *(len(cell) for cell in row)) * line_pitch + row_gap for row in plan]

    while sum(heights()) > avail and len(plan) > 2:
        plan.pop()
    if sum(heights()) > avail:  # still too tall: unwrap every cell to its first line
        plan = [[cell[:1] for cell in row] for row in plan]
    rows = len(plan)
    hs = heights()
    ys = [y0]
    for h_row in hs:  # plain ints (same values as a cumulative sum)
        ys.append(ys[-1] + h_row)
    if style == "stripes":  # light shading on alternate body rows (drawn first: text is max-combined on top)
        shade = float(rng.uniform(0.08, 0.18))
        for r in range(2, rows, 2):
            c.ink[ys[r] : ys[r + 1], xs[0] : xs[-1]] = np.maximum(c.ink[ys[r] : ys[r + 1], xs[0] : xs[-1]], shade)
    elif style in ("header", "booktabs"):
        c.hline(x0, xs[-1], ys[1])
        if style == "booktabs":
            c.hline(x0, xs[-1], ys[0], 2)
            c.hline(x0, xs[-1], ys[rows], 2)
    word_boxes: dict[tuple[int, int], list[list[float]]] = {}
    for r in range(rows):
        for k in range(cols):
            boxes: list[list[float]] = []
            for li, line in enumerate(plan[r][k]):
                line_w = sum(w for _, _, w in line) + space * (len(line) - 1)
                if align[k] == "right":
                    x = xs[k + 1] - pad - line_w
                elif align[k] == "center":
                    x = (xs[k] + xs[k + 1] - line_w) // 2
                else:
                    x = xs[k] + pad
                baseline = ys[r] + row_gap // 2 + int(body * 0.95) + li * line_pitch
                for text, lang, w in line:
                    n = len(c.regions)
                    end = c.place(text, lang, x, baseline, body, bold=(r == 0),
                                  category="table_header" if r == 0 else "table_cell", group=f"t{tid}-r{r}-c{k}")
                    if end is not None:
                        poly = c.regions[n]["polygon"]
                        boxes.append([poly[0][0], poly[0][1], poly[2][0], poly[2][1]])
                    x += w + space
            word_boxes[(r, k)] = boxes
    # Boundaries at gutter midpoints of the visible text (fallback: the layout grid).
    bx = [float(v) for v in xs]
    for k in range(1, cols):
        right = [b[2] for r in range(rows) for b in word_boxes[(r, k - 1)]]
        left = [b[0] for r in range(rows) for b in word_boxes[(r, k)]]
        if right and left and max(right) < min(left):
            bx[k] = (max(right) + min(left)) / 2
    by = [float(v) for v in ys]
    for r in range(1, rows):
        bottom = [b[3] for k in range(cols) for b in word_boxes[(r - 1, k)]]
        top = [b[1] for k in range(cols) for b in word_boxes[(r, k)]]
        if bottom and top and max(bottom) < min(top):
            by[r] = (max(bottom) + min(top)) / 2
    for r in range(rows):
        for k in range(cols):
            c.table_cells.append({"group": f"t{tid}-r{r}-c{k}-rs1-cs1", "box": (bx[k], by[r], bx[k + 1], by[r + 1])})
    c.tables.append({
        "id": f"t{tid}", "ruling": style, "rows": rows, "cols": cols, "spans": 0, "align": align,
        "multiline": any(len(cell) > 1 for row in plan for cell in row),
        "ragged": any(not cell for row in plan for cell in row),
        "gutter_body": round(2 * pad / body, 3),
    })
    return int(ys[rows])


def _layout_invoice(c: _Composer, body: int) -> None:
    rng = c.rng
    m = int(c.width * 0.07)
    y = m + body * 2
    c.line_of_words(m, c.width // 2, y, int(body * 2), bold=True, category="title", group="b0-l0", max_words=2)
    y += body * 3
    for i in range(int(rng.integers(3, 6))):
        key, lang = c.sample_word()
        end = c.place(key + ":", lang, m, y, body, bold=True, category="key", group=f"b1-l{i}")
        if end:
            c.line_of_words(end + body, c.width // 2 - 10, y, body, category="value", group=f"b1-l{i}", max_words=3)
        tok = c.sampler.numeric_token(c.lang, rng)
        c.place(tok, c.lang, int(c.width * 0.62), y, body, category="value", group=f"b2-l{i}")
        y += int(body * 1.8)
    y += body
    y = _table(c, m, y, c.width - 2 * m, int(rng.integers(3, 8)), int(rng.integers(3, 6)), body, 0)
    y += body * 2
    for i in range(int(rng.integers(1, 4))):
        key, lang = c.sample_word()
        c.place(key, lang, int(c.width * 0.55), y, body, bold=True, category="key", group=f"b3-l{i}")
        c.place(
            c.sampler.numeric_token(c.lang, rng),
            c.lang,
            int(c.width * 0.75),
            y,
            body,
            category="value",
            group=f"b3-l{i}",
        )
        y += int(body * 1.8)


def _layout_receipt(c: _Composer, body: int) -> None:
    rng = c.rng
    w = int(c.width * rng.uniform(0.45, 0.6))
    x0 = (c.width - w) // 2
    y = int(c.height * 0.06) + body
    c.line_of_words(x0 + w // 6, x0 + w, y, int(body * 1.4), bold=True, category="title", group="b0-l0", max_words=3)
    y += body * 2
    c.hline(x0, x0 + w, y)
    y += body * 2
    i = 0
    while y < c.height * 0.8:
        c.line_of_words(x0, x0 + int(w * 0.6), y, body, category="item", group=f"b1-l{i}", max_words=3)
        price = c.sampler.numeric_token("en", rng)
        pw = c.word_width(price, body)
        c.place(price, "en", x0 + w - pw, y, body, category="price", group=f"b1-l{i}")
        y += int(body * 1.6)
        i += 1
    c.hline(x0, x0 + w, y)
    y += body * 2
    total, lang = c.sample_word()
    c.place(total, lang, x0, y, body, bold=True, category="key", group="b2-l0")
    val = c.sampler.numeric_token("en", rng)
    c.place(val, "en", x0 + w - c.word_width(val, body, True), y, body, bold=True, category="value", group="b2-l0")


def _layout_form(c: _Composer, body: int) -> None:
    rng = c.rng
    m = int(c.width * 0.08)
    y = m + body * 2
    c.line_of_words(m, c.width - m, y, int(body * 1.6), bold=True, category="title", group="b0-l0", max_words=4)
    y += body * 3
    i = 0
    while y < c.height - m - body * 2:
        key, lang = c.sample_word()
        end = c.place(key + ":", lang, m, y, body, category="key", group=f"b1-l{i}")
        if end is None:
            break
        if rng.random() < 0.25:  # checkbox
            s = body
            cv2.rectangle(c.ink, (end + body, y - s), (end + body + s, y), 1.0, 1)
        else:
            c.hline(end + body // 2, c.width - m, y + 3)
            if rng.random() < 0.7:
                c.line_of_words(
                    end + body,
                    c.width - m,
                    y,
                    body,
                    category="value",
                    group=f"b1-l{i}",
                    max_words=int(rng.integers(1, 5)),
                )
        y += int(body * rng.uniform(2.0, 2.8))
        i += 1


def _layout_table(c: _Composer, body: int) -> None:
    m = int(c.width * 0.06)
    y = m + body * 2
    c.line_of_words(m, c.width - m, y, int(body * 1.5), bold=True, category="title", group="b0-l0", max_words=5)
    y += body * 2
    tid = 0
    while y < c.height * 0.6:
        rows, cols = int(c.rng.integers(3, 9)), int(c.rng.integers(2, 6))
        if y + rows * body * 2 > c.height - m:
            break
        y = _table(c, m, y, c.width - 2 * m, rows, cols, body, tid) + body * 3
        tid += 1


def _layout_letter(c: _Composer, body: int) -> None:
    rng = c.rng
    m = int(c.width * 0.1)
    y = m + body
    for i in range(int(rng.integers(2, 4))):  # sender address block
        c.line_of_words(m, c.width // 2, y, body, category="address", group=f"b0-l{i}", max_words=4)
        y += int(body * 1.5)
    date = c.sampler.numeric_token("en", rng)
    c.place(date, "en", int(c.width * 0.65), m + body, body, category="date", group="b1-l0")
    y += body * 2
    c.line_of_words(m, c.width - m, y, body, category="salutation", group="b2-l0", max_words=3)
    y += body * 2
    block = 3
    while y < c.height - m - body * 8:
        for li in range(int(rng.integers(3, 7))):
            if y >= c.height - m - body * 8:
                break
            c.line_of_words(m, c.width - m, y, body, category="paragraph", group=f"b{block}-l{li}")
            y += int(body * 1.5)
        block += 1
        y += body
    y += body
    for i in range(2):  # closing + signature name
        c.line_of_words(m, c.width // 2, y, body, category="signature", group=f"b{block}-l{i}", max_words=3)
        y += int(body * 2.5)


def _layout_book(c: _Composer, body: int) -> None:
    rng = c.rng
    m = int(c.width * 0.12)
    y = m
    c.line_of_words(m, c.width - m, y, max(10, body - 4), category="header", group="b0-l0", max_words=4)
    y += body * 3
    block = 1
    if rng.random() < 0.5:
        c.line_of_words(
            m, c.width - m, y + body, int(body * 1.8), bold=True, category="title", group="b1-l0", max_words=4
        )
        y += body * 4
        block = 2
    li = 0
    while y < c.height - m - body * 3:
        c.line_of_words(
            m + (body * 2 if li == 0 else 0), c.width - m, y, body, category="paragraph", group=f"b{block}-l{li}"
        )
        y += int(body * 1.45)
        li += 1
        if rng.random() < 0.12:
            block += 1
            li = 0
    num = str(int(rng.integers(1, 600)))
    c.place(
        num, "en", c.width // 2, c.height - m // 2, max(10, body - 2), category="page_number", group=f"b{block + 1}-l0"
    )


def _column_text(c: _Composer, x0: int, x1: int, y: int, bottom: int, size: int, lead: float, key: str,
                 start_block: int, *, para_prob: float = 0.12, justify: bool = True) -> tuple[int, int]:
    """Fill one column [x0, x1] from y down to bottom with paragraph lines (first-line indent, short last line).
    Paragraphs are blocks ``{key}p{n}``. Returns (next y, next paragraph number)."""
    rng = c.rng
    block, li = start_block, 0
    step = int(size * lead)
    while y + step <= bottom:
        last = li > 1 and rng.random() < para_prob
        n = c.justified_line(
            x0, x1, y + size, size, category="paragraph", group=f"{key}p{block}-l{li}",
            indent=int(size * 1.2) if li == 0 else 0, justify=justify and not last,
            max_words=int(rng.integers(1, 5)) if last else 60,
        )
        y += step
        li += 1
        if n == 0 or last:
            block, li = block + 1, 0
    return y, block


def _layout_newspaper(c: _Composer, body: int) -> None:
    """T-092: a broadsheet page. Masthead (title) with optional boxed ears, a ruled dateline (header), then 4-7
    narrow columns packed with articles: headline and optional deck (heading), optional photo (figure) with caption,
    justified body text per column (paragraph), rules between articles, and boxed advertisements (figure, with
    their words). Gutters are 0.7-1.6 x the body size, as in real newspapers."""
    rng = c.rng
    size = max(9, int(body * rng.uniform(0.6, 0.8)))
    m = int(c.width * rng.uniform(0.03, 0.05))
    W = c.width - 2 * m
    y = m
    # masthead
    tsize = int(size * rng.uniform(3.2, 4.8))
    ear_w = int(W * rng.uniform(0.16, 0.22)) if rng.random() < 0.5 else 0
    words = [c.sample_word() for _ in range(int(rng.integers(1, 3)))]
    c.centered_words(m + ear_w, m + W - ear_w, y + tsize, tsize, words, bold=True, category="title", group="mh-l0")
    if ear_w:
        for side, ex in (("l", m), ("r", m + W - ear_w)):
            eh = int(tsize * 1.2)
            cv2.rectangle(c.ink, (ex, y), (ex + ear_w - 1, y + eh), 1.0, 1)
            yy = y + int(size * 1.5)
            for i in range(3):
                if yy > y + eh - 2:
                    break
                c.line_of_words(ex + 4, ex + ear_w - 4, yy, max(8, size - 2), category="paragraph",
                                group=f"ear{side}-l{i}", max_words=6)
                yy += int(size * 1.2)
    y += int(tsize * 1.35)
    c.hline(m, m + W, y, int(rng.integers(1, 3)))
    y += int(size * 0.6)
    ds = max(8, size - 1)
    for k, (a, b) in enumerate(((m, m + W // 3), (m + W // 3, m + 2 * W // 3), (m + 2 * W // 3, m + W))):
        ws = [c.sample_word() for _ in range(int(rng.integers(1, 4)))]
        c.centered_words(a, b, y + ds, ds, ws, bold=False, category="header", group=f"dl{k}-l0")
    y += int(ds * 1.6)
    c.hline(m, m + W, y, int(rng.integers(1, 4)))
    y += int(size * 0.8)

    gutter = max(6, int(size * rng.uniform(0.7, 1.6)))
    cols = int(np.clip(rng.integers(4, 8), 2, max(2, (W + gutter) // (size * 11 + gutter))))
    col_w = (W - (cols - 1) * gutter) // cols
    xs = [m + j * (col_w + gutter) for j in range(cols)]
    col_y = [y] * cols
    bottom = c.height - m
    rules = rng.random() < 0.5
    lead = float(rng.uniform(1.15, 1.35))
    art = 0
    while True:
        start = int(np.argmin(col_y))
        top = col_y[start]
        if top > bottom - size * 6:
            break
        span = 1
        while (start + span < cols and span < 4 and abs(col_y[start + span] - top) < size * 3
               and rng.random() < 0.55):
            span += 1
        top = max(col_y[start:start + span])
        ax0, ax1 = xs[start], xs[start + span - 1] + col_w
        room = bottom - top
        height = int(min(room, size * rng.uniform(10, 34) * (1 + 0.15 * span)))
        if room - height < size * 8:
            height = room
        abot = top + height
        key = f"a{art}"
        if rng.random() < 0.1 and height > size * 6:  # advertisement: framed box with display type
            cv2.rectangle(c.ink, (ax0, top), (ax1 - 1, abot - 1), 1.0, int(rng.integers(1, 4)))
            c.figures.append({"key": key, "box": (ax0, top, ax1, abot)})
            c.sequence.append(key)
            big = int(min(size * rng.uniform(1.6, 3.0), (abot - top) / 3))
            yy = top + int(big * 1.4)
            c.centered_words(ax0 + 4, ax1 - 4, yy, big, [c.sample_word() for _ in range(int(rng.integers(1, 3)))],
                             bold=True, category="ad", group=f"{key}-l0")
            for i in range(int(rng.integers(1, 4))):
                yy += int(size * 1.6)
                if yy > abot - size:
                    break
                c.centered_words(ax0 + 4, ax1 - 4, yy, size, [c.sample_word() for _ in range(int(rng.integers(2, 7)))],
                                 bold=False, category="ad", group=f"{key}-l{i + 1}")
        else:
            yy = top
            hs = int(size * rng.uniform(1.3, 2.4) * (1 + 0.12 * (span - 1)))
            for i in range(int(rng.integers(1, 3))):
                if yy + hs * 1.3 > abot:
                    break
                c.line_of_words(ax0, ax1, yy + hs, hs, bold=True, category="heading", group=f"{key}h-l{i}",
                                max_words=int(rng.integers(2, 6)))
                yy += int(hs * 1.25)
            if rng.random() < 0.3 and yy + size * 3 < abot:  # deck
                c.line_of_words(ax0, ax1, yy + int(size * 1.6), int(size * 1.15), bold=True, category="heading",
                                group=f"{key}d-l0", max_words=8)
                yy += int(size * 2.0)
            yy += int(size * 0.5)
            if rng.random() < 0.35 and abot - yy > size * 16:  # photo + caption
                pw = ax1 - ax0 if span > 1 and rng.random() < 0.6 else col_w
                ph = int(min(pw * rng.uniform(0.55, 0.9), (abot - yy) * 0.5))
                c.photo(ax0, yy, pw, ph, f"{key}f")
                yy += ph + int(size * 0.4)
                cs = max(8, size - 1)
                for i in range(int(rng.integers(1, 3))):
                    c.line_of_words(ax0, ax0 + pw, yy + cs, cs, category="caption", group=f"{key}c-l{i}",
                                    max_words=int(rng.integers(3, 12)))
                    yy += int(cs * 1.3)
                yy += int(size * 0.4)
            para = 0
            for j in range(start, start + span):
                _, para = _column_text(c, xs[j], xs[j] + col_w, yy, abot - int(size * 0.4), size, lead,
                                       f"{key}c{j - start}", para)
                if rules and j < start + span - 1:
                    c.vline(xs[j] + col_w + gutter // 2, yy, abot - int(size * 0.5))
        for j in range(start, start + span):
            col_y[j] = abot + int(size * 0.8)
        if rng.random() < 0.7 and abot + size < bottom:
            c.hline(ax0, ax1, abot + int(size * 0.35))
        art += 1


def _layout_journal(c: _Composer, body: int) -> None:
    """T-092: a journal or magazine page. Running header with folio, optional section masthead (title) and author
    line (heading), a centred article title (title), then bands: an optional section heading centred across the
    columns, and 2-3 justified columns with narrow gutters (0.8-1.8 x the body size). Columns may hold a labelled
    line-art figure (structure name as a heading, then the drawing) or a chart with a caption."""
    rng = c.rng
    size = max(10, int(body * rng.uniform(0.7, 0.9)))
    m = int(c.width * rng.uniform(0.05, 0.08))
    W = c.width - 2 * m
    y = m
    if rng.random() < 0.7:  # running header + folio
        hs = max(8, size - 2)
        c.line_of_words(m, m + W // 2, y + hs, hs, category="header", group="rh-l0", max_words=int(rng.integers(2, 6)))
        c.place(str(int(rng.integers(1, 900))), "en", m + W - hs * 3, y + hs, hs, category="page_number",
                group="pn-l0")
        y += int(hs * 2.4)
    if rng.random() < 0.5:  # section masthead + author
        ms = int(size * rng.uniform(2.5, 3.6))
        c.line_of_words(m, m + W, y + ms, ms, bold=True, category="title", group="ms-l0", max_words=2)
        y += int(ms * 1.3)
        c.line_of_words(m, m + W, y + size, int(size * 1.1), bold=True, category="heading", group="au-l0",
                        max_words=3)
        y += int(size * 2.2)
    ts = int(size * rng.uniform(1.5, 2.2))
    c.centered_words(m, m + W, y + ts, ts, [c.sample_word() for _ in range(int(rng.integers(2, 6)))], bold=True,
                     category="title", group="tt-l0")
    y += int(ts * 1.9)
    cols = 2 if rng.random() < 0.75 else 3
    gutter = max(8, int(size * rng.uniform(0.8, 1.8)))
    col_w = (W - (cols - 1) * gutter) // cols
    lead = float(rng.uniform(1.3, 1.6))
    bottom = c.height - m
    band = 0
    para = 0
    while y < bottom - size * 6:
        if band > 0 or rng.random() < 0.3:  # spanning section heading
            hs = int(size * rng.uniform(1.3, 1.8))
            if y + hs * 3 > bottom:
                break
            c.centered_words(m, m + W, y + int(hs * 1.4), hs, [c.sample_word() for _ in range(int(rng.integers(1, 4)))],
                             bold=True, category="heading", group=f"sh{band}-l0")
            y += int(hs * 2.4)
        band_h = bottom - y if rng.random() < 0.45 else int((bottom - y) * rng.uniform(0.35, 0.65))
        bb = y + band_h
        for j in range(cols):
            x0 = m + j * (col_w + gutter)
            yy = y
            if j == cols - 1 and rng.random() < 0.5 and bb - yy > size * 18:  # figures in the last column
                yy, para = _column_text(c, x0, x0 + col_w, yy, yy + int(size * lead * rng.integers(2, 6)), size,
                                        lead, f"b{band}c{j}", para)
                para += 1  # text after the figures is a new block, not the paragraph above them
                for f in range(int(rng.integers(1, 4))):
                    fh = int(size * rng.uniform(5, 8))
                    if yy + fh + size * 3 > bb:
                        break
                    fk = f"b{band}g{f}"
                    if rng.random() < 0.7:
                        c.line_of_words(x0, x0 + col_w, yy + size, size, bold=True, category="heading",
                                        group=f"{fk}n-l0", max_words=2)
                        yy += int(size * 1.6)
                        c.diagram(x0 + int(col_w * 0.12), yy, int(col_w * 0.8), fh, fk, size)
                        yy += fh + int(size * 0.8)
                    else:
                        c.figure(x0, yy, col_w, fh, fk)
                        yy += fh + int(size * 0.5)
                        c.line_of_words(x0, x0 + col_w, yy + size, max(9, size - 2), category="caption",
                                        group=f"{fk}c-l0", max_words=int(rng.integers(3, 9)))
                        yy += int(size * 2)
            _, para = _column_text(c, x0, x0 + col_w, yy, bb, size, lead, f"b{band}c{j}", para)
        y = bb + int(size * 0.8)
        band += 1


def _word_box(r: dict) -> tuple[float, float, float, float]:
    (x0, y0), _, (x1, y1), _ = r["polygon"]
    return x0, y0, x1, y1


def _classes_v2(c: _Composer, layout: str, body: int) -> list[str]:
    """Footnote, footer, signature and stamp (PagesConfig.layout_classes == "v2"). ``c.rng`` is the v2 stream here.
    Every element is placed only on free space, so earlier ground truth never changes."""
    rng = c.rng
    added: list[str] = []
    words = [r for r in c.regions if r["level"] == "word"]
    if not words:
        return added
    left = int(min(_word_box(r)[0] for r in words))
    right = int(max(_word_box(r)[2] for r in words))
    bottom_marks = [r for r in words if r["category"] == "page_number"]
    limit = int(min(_word_box(r)[1] for r in bottom_marks)) if bottom_marks else c.height
    body_words = [r for r in words if r["category"] != "page_number"]
    text_end = int(max([_word_box(r)[3] for r in body_words] + [f["box"][3] for f in c.figures]))
    pn_key = _block_key("page_number", bottom_marks[0]["group"]) if bottom_marks else None

    if layout in ("paragraphs", "book") and rng.random() < 0.6:  # footnote: rule + 1-2 small lines above the folio
        fs = max(9, int(body * rng.uniform(0.6, 0.8)))
        y = text_end + int(body * 0.8)
        rule_w = int((right - left) * rng.uniform(0.2, 0.4))
        if c.free(left, y - 2, right, y + int(fs * 1.6)) and y + int(fs * 1.6) < limit - 2:
            c.hline(left, left + rule_w, y)
            base = y + int(fs * 1.3)
            n = 0
            for i in range(int(rng.integers(1, 3))):
                if base + int(fs * 0.4) >= limit - 2 or not c.free(left, base - fs, right, base + int(fs * 0.4)):
                    break
                marker = [(str(int(rng.integers(1, 30))), "en")] if i == 0 else []
                ws = marker + [c.sample_word() for _ in range(int(rng.integers(4, 12)))]
                n += c.line_of_words(left, right, base, fs, category="footnote", group=f"fn0-l{i}", words=ws)
                base += int(fs * 1.35)
            if n:
                c.mark("fn0", (left, y, left + rule_w, y + 1), "footnote", before=pn_key)
                added.append("footnote")

    if layout in ("paragraphs", "book", "letter", "invoice", "form") and rng.random() < 0.5:  # footer line
        fs = max(9, int(body * rng.uniform(0.55, 0.75)))
        used = int(max(_word_box(r)[3] for r in c.regions if r["level"] == "word"))
        base = int(rng.uniform(used + fs * 1.4, c.height - fs * 0.5))
        x1 = c.width // 2 - body * 2 if bottom_marks else right
        if base < c.height - 2 and c.free(left, base - fs, x1, min(c.height, base + int(fs * 0.4))):
            ws = [c.sample_word() for _ in range(int(rng.integers(2, 7)))]
            if c.line_of_words(left, x1, base, fs, category="footer", group="ft0-l0", words=ws):
                added.append("footer")

    sig = [r for r in words if r["category"] == "signature"]
    if layout == "letter" and len({r["group"] for r in sig}) == 2:  # pen scribble between closing and name
        closing = [r for r in sig if r["group"].endswith("-l0")]
        name = [r for r in sig if r["group"].endswith("-l1")]
        y0 = int(max(_word_box(r)[3] for r in closing)) + 2
        y1 = int(min(_word_box(r)[1] for r in name)) - 2
        x0 = int(min(_word_box(r)[0] for r in name))
        x1 = x0 + int(body * rng.uniform(4, 9))
        if y1 - y0 >= max(6, body // 2) and c.free(x0, y0, x1, y1):
            n = int(rng.integers(10, 24))
            xs = np.linspace(x0 + 2, x1 - 2, n)
            ys = np.convolve(rng.uniform(y0 + 2, y1 - 2, n + 2), np.ones(3) / 3, mode="valid")
            pts = np.stack([xs, ys], 1).astype(np.int32)
            cv2.polylines(c.ink, [pts], False, float(rng.uniform(0.7, 1.0)), int(rng.integers(1, 3)), cv2.LINE_AA)
            c.mark(_block_key("signature", name[0]["group"]), (x0, y0, x1, y1), "signature")
            added.append("signature")

    if layout in ("invoice", "receipt", "form", "letter") and rng.random() < 0.6:  # stamp: ring or box, short text
        d = int(body * rng.uniform(4.5, 7.5))
        for _ in range(25):
            x = int(rng.integers(0, max(1, c.width - d)))
            y = int(rng.integers(c.height // 3, max(c.height // 3 + 1, c.height - d)))
            if not c.free(x - 4, y - 4, x + d + 4, y + d + 4):
                continue
            level = float(rng.uniform(0.35, 0.9))
            if rng.random() < 0.6:
                cv2.circle(c.ink, (x + d // 2, y + d // 2), d // 2, level, 2, cv2.LINE_AA)
                if rng.random() < 0.6:
                    cv2.circle(c.ink, (x + d // 2, y + d // 2), int(d * 0.4), level, 1, cv2.LINE_AA)
                box = (x, y, x + d, y + d)
            else:
                box = (x, y + d // 4, x + d, y + 3 * d // 4)
                cv2.rectangle(c.ink, box[:2], box[2:], level, 2)
            fs = max(9, int(d * 0.16))
            lines = int(rng.integers(1, 3))
            top = y + d // 2 - (lines * int(fs * 1.3)) // 2 + fs
            for i in range(lines):
                w, lang = c.sample_word("en" if rng.random() < 0.5 else c.lang)
                ww = c.word_width(w, fs, True)
                if ww < d * 0.75:
                    c.place(w, lang, x + (d - ww) // 2, top + i * int(fs * 1.3), fs, bold=True, category="stamp",
                            group=f"st0-l{i}")
            c.mark("st0", box, "stamp")
            added.append("stamp")
            break
    return added


LAYOUT_FNS = {
    "paragraphs": _layout_paragraphs,
    "invoice": _layout_invoice,
    "receipt": _layout_receipt,
    "form": _layout_form,
    "table": _layout_table,
    "letter": _layout_letter,
    "book": _layout_book,
    # T-092 (ADR-0030); not in LAYOUTS, so the default layout mix (and every earlier dataset) is unchanged.
    "newspaper": _layout_newspaper,
    "journal": _layout_journal,
}


WORD_TO_LAYOUT = {
    "title": "title",
    "heading": "heading",
    "paragraph": "paragraph",
    "header": "header",
    "page_number": "page_number",
    "key": "form_field",
    "value": "form_field",
    "table_header": "table",
    "table_cell": "table",
    "item": "list",
    "price": "list",
    "address": "paragraph",
    "date": "paragraph",
    "salutation": "paragraph",
    "signature": "paragraph",
    "caption": "caption",
    # layout_classes v2 only (these word categories do not occur otherwise)
    "footer": "footer",
    "footnote": "footnote",
    "stamp": "stamp",
    # T-092: words inside figures (advertisements, diagram labels) belong to the figure block
    "ad": "figure",
    "diagram_label": "figure",
}
WORD_TO_LAYOUT_V2 = {**WORD_TO_LAYOUT, "signature": "signature"}
LAYOUT_CLASSES = (
    "title",
    "heading",
    "paragraph",
    "list",
    "table",
    "figure",
    "caption",
    "header",
    "page_number",
    "form_field",
)
LAYOUT_CLASSES_V2 = (*LAYOUT_CLASSES, "footer", "footnote", "signature", "stamp")


def _vertical_text(c: _Composer, body: int) -> int:
    """Phrases printed sideways (PagesConfig.vertical_text). ``c.rng`` is the vertical stream here. Placed only on free
    space, so earlier ground truth never changes. Returns the number of phrases placed."""
    rng = c.rng
    placed = 0
    for _ in range(int(rng.integers(1, 4))):
        size = max(10, int(body * rng.uniform(0.7, 1.5)))
        up = bool(rng.random() < 0.65)  # spines, margin notes and axis labels mostly run up the page
        bold = bool(rng.random() < 0.3)
        items = []
        for _w in range(int(rng.integers(1, 5))):
            text, lang = c.sample_word()
            present = scripts_in(text)
            if present and LANGUAGE_SCRIPTS[lang] not in present:
                lang = "en" if "Latin" in present else lang
            items.append((text, lang, *c._render(text, size, bold)))
        space = max(3, int(size * (0.33 + c.tracking)))
        ascent = max(base for _, _, _, base in items)
        thick = max(ascent - base + m.shape[0] for _, _, m, base in items)
        length = sum(m.shape[1] for _, _, m, _ in items) + space * (len(items) - 1)
        if length + 8 >= c.height or thick + 8 >= c.width:
            continue
        for _try in range(40):
            margin = rng.random() < 0.7
            x = int(rng.integers(3, max(4, int(c.width * 0.1)))) if margin else int(rng.integers(3, c.width - thick))
            if margin and rng.random() < 0.5:
                x = c.width - x - thick
            y = int(rng.integers(3, c.height - length))
            if c.free(x - 3, y - 3, x + thick + 3, y + length + 3):
                break
        else:
            continue
        along = 0
        for text, lang, mask, base in items:
            h, w = mask.shape
            drop = ascent - base  # distance from the line's top edge to this word's ink
            x0 = x + drop if up else x + thick - drop - h
            y0 = y + length - along - w if up else y + along
            region = c.ink[y0 : y0 + w, x0 : x0 + h]
            np.maximum(region, np.rot90(mask, 1 if up else -1), out=region)
            c.regions.append({"polygon": [[x0, y0], [x0 + h, y0], [x0 + h, y0 + w], [x0, y0 + w]], "level": "word",
                              "text": text, "language": lang, "category": "vertical_up" if up else "vertical_down",
                              "group": f"v{placed}-l0"})
            along += w + space
        c.sequence.append(f"v{placed}")
        placed += 1
    return placed


def _block_regions(comp: _Composer, matrix: np.ndarray, w: int, h: int) -> list[dict]:
    """Block-level layout regions (union of member words, or figure boxes), in generation = reading order."""
    from collections import Counter

    boxes: dict[str, list[float]] = {}
    cats: dict[str, Counter] = {}
    mapping = WORD_TO_LAYOUT_V2 if comp.classes_v2 else WORD_TO_LAYOUT
    for r in comp.regions:
        key = _block_key(r["category"], r["group"])
        (x0, y0), _, (x1, y1), _ = r["polygon"]
        b = boxes.setdefault(key, [x0, y0, x1, y1])
        b[0], b[1], b[2], b[3] = min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1)
        cats.setdefault(key, Counter())[mapping.get(r["category"], "paragraph")] += 1
    for f in comp.figures:
        boxes[f["key"]] = list(f["box"])
        cats[f["key"]] = Counter({"figure": 1})
    for mk in comp.marks:  # scribbles and stamp rings: widen their block's box and fix its category
        x0, y0, x1, y1 = mk["box"]
        b = boxes.setdefault(mk["key"], [x0, y0, x1, y1])
        b[0], b[1], b[2], b[3] = min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1)
        cats[mk["key"]] = Counter({mk["category"]: 1})
    out = []
    for order, key in enumerate(k for k in comp.sequence if k in boxes):
        x0, y0, x1, y1 = boxes[key]
        pts = apply_homography(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float), matrix)
        pts[:, 0] = np.clip(pts[:, 0], 0, w)
        pts[:, 1] = np.clip(pts[:, 1], 0, h)
        out.append(
            {
                "polygon": [[round(float(x), 2), round(float(y), 2)] for x, y in pts],
                "level": "block",
                "category": cats[key].most_common(1)[0][0],
                "group": key,
                "order": order,
            }
        )
    return out


def render_page(cfg_dict: dict, split_idx: int, index: int) -> tuple[np.ndarray, list[dict], dict]:
    cfg = PagesConfig.model_validate(cfg_dict)
    rng = np.random.default_rng([cfg.seed, split_idx, index])
    reg = _registry(cfg.font_inventory)
    langs = sorted(cfg.languages)
    p = np.array([cfg.languages[k] for k in langs], float)
    lang = langs[int(rng.choice(len(langs), p=p / p.sum()))]
    lays = sorted(cfg.layouts)
    lp = np.array([cfg.layouts[k] for k in lays], float)
    layout = lays[int(rng.choice(len(lays), p=lp / lp.sum()))]
    width = int(rng.integers(cfg.page_width[0], cfg.page_width[1] + 1))
    height = int(width * rng.uniform(1.3, 1.45))
    body = int(rng.integers(cfg.body_font_size[0], cfg.body_font_size[1] + 1))
    comp = _Composer(
        rng, reg, WordSampler(cfg.text) if cfg.text else TextSampler(syllables=cfg.syllables or "v1"), lang,
        cfg.mix_language, cfg.mix_prob if lang != cfg.mix_language else 0, width, height,
    )
    comp.figure_prob = cfg.figure_probability
    comp.table_merge_prob = cfg.table_merge_probability
    comp.table_unruled_prob = cfg.table_unruled_probability
    comp.table_unruled_variety = cfg.table_unruled_variety
    if cfg.letter_spacing:
        trng = np.random.default_rng([cfg.seed, split_idx, index, 13])  # own stream: main draws unchanged
        if trng.random() < cfg.letter_spacing:
            comp.tracking = float(trng.uniform(0.08, 0.35))
    if cfg.oblique:
        orng = np.random.default_rng([cfg.seed, split_idx, index, 17])  # own stream: main draws unchanged
        if orng.random() < cfg.oblique:
            comp.slant = float(orng.uniform(0.12, 0.30))
    if cfg.long_s and lang == "en":
        lrng = np.random.default_rng([cfg.seed, split_idx, index, 23])  # own stream: main draws unchanged
        comp.long_s = bool(lrng.random() < cfg.long_s)
    if cfg.old_print and lang in oldprint.LANGS:
        oprng = np.random.default_rng([cfg.seed, split_idx, index, 31])  # own stream: main draws unchanged
        comp.old_print = bool(oprng.random() < cfg.old_print)
        comp.old_rng = oprng
    LAYOUT_FNS[layout](comp, body)
    extras: list[str] = []
    if cfg.layout_classes == "v2":
        comp.classes_v2 = True
        main_rng, comp.rng = comp.rng, np.random.default_rng([cfg.seed, split_idx, index, 19])  # own stream
        extras = _classes_v2(comp, layout, body)
        comp.rng = main_rng
    vertical = 0
    if cfg.vertical_text:
        vrng = np.random.default_rng([cfg.seed, split_idx, index, 29])  # own stream: main draws unchanged
        if vrng.random() < cfg.vertical_text:
            main_rng, comp.rng = comp.rng, vrng
            vertical = _vertical_text(comp, body)
            comp.rng = main_rng
    bg = rng.uniform(0.82, 1.0)
    ink_level = rng.uniform(0.0, 0.35)
    print_ops: list[str] = []
    wrng = np.random.default_rng([cfg.seed, split_idx, index, 37])  # own stream: main draws unchanged
    worn = bool(cfg.worn_print) and bool(wrng.random() < (cfg.worn_print or 0.0))
    if cfg.print_realism and not worn:
        prng = np.random.default_rng([cfg.seed, split_idx, index, 11])  # own stream: main draws unchanged
        if prng.random() < cfg.print_realism:
            comp.ink, print_ops = print_realism(comp.ink, prng)
    img = bg + (ink_level - bg) * comp.ink
    if worn:
        img, print_ops = worn_page(comp.ink, wrng)
    elif cfg.print_realism:
        if prng.random() < 0.5 * cfg.print_realism:
            img, print_ops = paper_texture(img, prng), [*print_ops, "paper_texture"]
        if prng.random() < 0.3 * cfg.print_realism:
            img, print_ops = bitonal_scan(img, prng), [*print_ops, "bitonal_scan"]
    deg = DegradationConfig(probability=cfg.degradation_probability, max_ops=3)
    allow_geo = bool(rng.random() < cfg.geometric_probability)
    if allow_geo:
        deg.weights = {**deg.weights, "rotate": 3.0, "perspective": 1.0, "shear": 0.0}
    else:
        deg.weights = {k: v for k, v in deg.weights.items() if k not in ("rotate", "perspective", "shear")}
    if worn:  # the scan is already degraded: only turn or tilt the page
        deg.weights = {k: v for k, v in deg.weights.items() if k in ("rotate", "perspective")}
    img, ops, matrix = degrade(img, rng, deg, allow_geometric=allow_geo)
    h, w = img.shape
    regions = []
    for r in comp.regions:
        pts = apply_homography(np.array(r["polygon"], float), matrix)
        pts[:, 0] = np.clip(pts[:, 0], 0, w)
        pts[:, 1] = np.clip(pts[:, 1], 0, h)
        regions.append({**r, "polygon": [[round(float(x), 2), round(float(y), 2)] for x, y in pts]})
    if cfg.emit_blocks:
        regions += _block_regions(comp, matrix, w, h)
    for cell in comp.table_cells:  # empty unless table variety is enabled
        x0, y0, x1, y1 = cell["box"]
        pts = apply_homography(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float), matrix)
        pts[:, 0] = np.clip(pts[:, 0], 0, w)
        pts[:, 1] = np.clip(pts[:, 1], 0, h)
        regions.append(
            {
                "polygon": [[round(float(x), 2), round(float(y), 2)] for x, y in pts],
                "level": "block",
                "category": "table_cell",
                "group": cell["group"],
            }
        )
    meta = {
        "layout": layout,
        "language": lang,
        "body_font_size": body,
        "degradations": [*print_ops, *ops],
        "fonts": {f"{s}/{wt}": fid for (s, wt), fid in comp.fonts.items()},
        "text_source": CORPUS_VERSION,
    }
    if comp.tables:
        meta["tables"] = comp.tables
    if comp.tracking:
        meta["letter_spacing"] = round(comp.tracking, 4)
    if comp.slant:
        meta["oblique"] = round(comp.slant, 4)
    if comp.long_s:
        meta["long_s"] = True
    if comp.old_print:
        meta["old_print"] = True
    if vertical:
        meta["vertical_text"] = vertical
    if extras:
        meta["layout_classes_v2"] = extras
    return to_uint8(img), regions, meta


def _render_job(args: tuple[dict, str, int, int, str]) -> dict:
    cfg_dict, split, split_idx, index, out_dir = args
    img, regions, meta = render_page(cfg_dict, split_idx, index)
    rid = f"{split}-{index:06d}"
    rel = f"images/{split}/{rid}.png"
    path = Path(out_dir) / rel
    if not cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, 6]):
        raise OSError(f"failed to write {path}")
    return {
        "id": rid,
        "image": rel,
        "sha256": sha256_file(path),
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
        "regions": regions,
        "meta": meta,
    }


def generate_pages(cfg: PagesConfig, *, overwrite: bool = False, repo_root: Path | None = None) -> Path:
    require_complex_shaping()
    out = ((repo_root or Path.cwd()) / cfg.output_dir).resolve()
    if out.exists():
        if not overwrite:
            raise ValidationFailed(f"output directory {cfg.output_dir} exists; pass overwrite to replace it")
        if not (out / "manifest.yaml").exists() and any(out.iterdir()):
            raise ValidationFailed("refusing to overwrite a non-empty directory that is not a StrataOCR dataset")
    final_out, out = out, out.parent / f".{out.name}.partial"
    if out.exists():
        shutil.rmtree(out)
    cfg_dict = config_dict(cfg)
    jobs = []
    for split in SPLIT_ORDER:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        jobs += [(cfg_dict, split, SPLIT_ORDER.index(split), i, str(out)) for i in range(cfg.splits.get(split, 0))]
    if cfg.workers > 1:
        with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
            records = list(pool.map(_render_job, jobs, chunksize=4))
    else:
        records = [_render_job(j) for j in jobs]
    splits = {}
    for split in SPLIT_ORDER:
        recs = [r for r in records if r["id"].startswith(f"{split}-")]
        if not recs:
            continue
        ann = out / f"{split}.jsonl"
        ann.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in recs), "utf-8")
        splits[split] = SplitEntry(annotations=f"{split}.jsonl", sha256=sha256_file(ann), count=len(recs))
    langs = sorted(set(cfg.languages) | ({cfg.mix_language} if cfg.mix_prob > 0 else set()))
    config_hash = sha256_json(cfg_dict)
    manifest = DatasetManifest(
        dataset=DatasetInfo(
            id=cfg.dataset.id,
            name=cfg.dataset.name,
            version=cfg.dataset.version,
            description=cfg.dataset.description,
            maintainer=cfg.dataset.maintainer,
            collection_date=date.today(),
        ),
        origin=Origin(
            type=OriginType.synthetic,
            generator=GENERATOR_ID,
            generator_config_sha256=config_hash,
            source_description="Synthetic pages rendered by StrataOCR from repository-authored lexicons, "
            "syllable generators and structured tokens with approved OFL-1.1 fonts.",
        ),
        license=LicenseInfo(
            spdx="LicenseRef-StrataOCR-Synthetic",
            license_url="docs/data-governance/license-policy.md",
            evidence=license_evidence(cfg.text),
            verified=True,
            verified_by=f"automated: {GENERATOR_ID}",
            verified_on=date.today(),
            commercial_use=Permission.allowed,
            redistribution=Permission.allowed,
            derivatives=Permission.allowed,
            model_weights_redistribution=Permission.allowed,
            attribution_required=bool(cfg.text),
            components=[f"OFL-1.1: {'Noto fonts' if not cfg.font_inventory else 'fonts'} "
                        f"({cfg.font_inventory or 'configs/fonts/inventory.yaml'})", "CC0-1.0: StrataOCR lexicons",
                        *text_components(cfg.text)],
        ),
        privacy=Privacy(
            contains_personal_data=False,
            consent_status="not_applicable",
            notes="Synthetic text; numbers and IDs are random.",
        ),
        tasks=[Task.detection, Task.layout],
        languages=langs,
        scripts=sorted({LANGUAGE_SCRIPTS[k] for k in langs}),
        annotation=AnnotationFormat(format="strata-pages-jsonl", version=1),
        split_policy=SplitPolicy(
            description="Pages are rendered from independent seeds per split; words from the "
            "small lexicons necessarily recur across splits.",
            isolate_by=["image"],
        ),
        splits=splits,
        notes=f"seed={cfg.seed}; generator config sha256={config_hash}",
        known_limitations=[
            "Synthetic layouts are simple templates; real documents are far more varied.",
            "No photographs, stamps, handwriting or figures yet.",
        ],
    )
    atomic_write_text(out / "manifest.yaml", dump_manifest(manifest))
    atomic_write_text(out / "generator_config.yaml", yaml.safe_dump(cfg_dict, allow_unicode=True))
    if final_out.exists():
        shutil.rmtree(final_out)
    out.rename(final_out)
    return final_out / "manifest.yaml"
