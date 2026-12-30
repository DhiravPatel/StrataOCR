"""End-to-end OCR: validate -> decode/rasterize -> quality -> detect -> deskew -> orientation -> crop -> recognize ->
script hints -> reading order -> structured result.

Only StrataOCR's own registered models are used. If a model is missing, ``ModelUnavailable`` is raised —
the pipeline never substitutes fabricated output. A failure on one page is recorded on that page and
does not affect other pages.
"""

from __future__ import annotations

import copy
import json
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from strataocr.core.device import KEEP_BYTES
from strataocr.core.errors import Cancelled, ModelUnavailable, StrataError, TimeoutExceeded
from strataocr.core.unicode import SCRIPT_LANGUAGES, dominant_script, normalize, script_histogram, script_share
from strataocr.detection.geometry import order_clockwise
from strataocr.detection.inference import PREPROCESSING_VERSION as DET_PRE
from strataocr.detection.inference import Detector
from strataocr.pipeline.cleanup import (
    DANDA_SCRIPTS,
    clean_word,
    cut_words,
    danda_attachments,
    line_end_words,
    noise_words,
)
from strataocr.pipeline.confidence import low_confidence_spans, word_char_scores
from strataocr.pipeline.danda_strokes import find_dandas, ink_mask
from strataocr.pipeline.dark_ground import area_of, light_text_as_dark, side_columns
from strataocr.pipeline.deskew import estimate_skew, rotate_expanded
from strataocr.pipeline.loose_marks import (
    QUOTES,
    LooseMark,
    added_marks,
    find_loose_marks,
    free_parts,
    ink_parts,
    only_once,
    repeats_quote,
    with_mark,
)
from strataocr.pipeline.mps_batch_norm import replace_batch_norm
from strataocr.pipeline.page_edges import outside_page
from strataocr.pipeline.pdf_text_check import check_text_layer
from strataocr.pipeline.profiles import missing_parts
from strataocr.pipeline.reading_order import (
    COLUMN_SPLIT_TYPES,
    MERGE_TYPES,
    SIDE_COLUMN,
    Box,
    LineGroup,
    Unit,
    assemble_blocks,
    drawn_rules,
    drop_noise_lines,
    drop_stray_marks,
    group_lines,
    join_over_holes,
    line_regions,
    merge_overlapping_regions,
    merge_regions_sharing_lines,
    row_boxes,
    split_at_gutters,
    split_at_known_gutters,
    trim_edge_marks,
    with_columns,
)
from strataocr.pipeline.schema import (
    Block,
    DocumentAnalysis,
    DocumentClass,
    Line,
    ModelRef,
    OCRResult,
    Page,
    PageQuality,
    ScoreSpan,
    Table,
    TableCell,
    Warning_,
    Word,
    WordCountsRef,
    WordRef,
)
from strataocr.pipeline.strips import BATCH as STRIP_BATCH
from strataocr.pipeline.strips import WordRows, crop_strip, plan_strips, word_rows
from strataocr.pipeline.vertical import VerticalLine, find_vertical, tall_boxes
from strataocr.pipeline.word_merge import merge_word_fragments
from strataocr.pipeline.word_spaces import false_spaces, missed_spaces
from strataocr.preprocessing.input import InputLimits, decode_document_with_text, sniff_mime
from strataocr.preprocessing.pdf_text import PageText
from strataocr.recognition.inference import BATCH_WIDTHS, Recognizer, SecondLook
from strataocr.recognition.inference import PREPROCESSING_VERSION as REC_PRE
from strataocr.recognition.language_model import KNESER_NEY, WordLanguageModel, aligned_scores
from strataocr.recognition.word_counts import ACTIVE, WordCounts, active_counts, counts_dir

REC_FAMILY = "strataocr-recognition-ctc"
DET_FAMILY = "strataocr-detection-seg"
PARTNER_FAMILY = "strataocr-recognition-partner"  # optional second recognizer (ADR-0041)
PARTNER_2_FAMILY = "strataocr-recognition-partner-2"  # optional third one
LAYOUT_FAMILY = "strataocr-layout-seg"
CLS_FAMILY = "strataocr-doc-classifier"
TABLE_FAMILY = "strataocr-table-split"
PIPELINE_VERSION = f"pipeline-v1/{DET_PRE}/{REC_PRE}"
RUNNING_TEXT = ("text", "paragraph")  # block types whose lines go on in the next one (join_line_ends)


@dataclass
class PipelineConfig:
    max_side: int = 1280
    det_threshold: float = 0.3
    det_box_threshold: float = 0.5
    # Cut detector components over this x the page's word height that join words of two text lines (ADR-0045).
    # None = off.
    det_split_tall: float | None = 2.0
    # Leave out marks on the scanner background (any dark area at the edge of the image) and on a sliver of the facing
    # page (pipeline/page_edges.py, ADR-0045).
    skip_outside_page: bool = True
    # Read light text on dark ground (dark headers, table heads, buttons, sidebars, posters): solid dark areas of at
    # least this share of the page that hold rows of light marks are inverted once, before the page is read (ADR-0050,
    # pipeline/dark_ground.py). None = off; 0.001 is the value it was measured with.
    dark_ground_area: float | None = None
    # Vertical crop padding (x word height). 0.15 chosen on the REAL validation split (ADR-0028): 0.25, tuned on
    # synthetic data, reads real books worse (page CER 0.342 vs 0.319).
    crop_pad: float = 0.15
    crop_pad_x: float = 0.0
    low_confidence: float = 0.6
    deskew_min_degrees: float = 1.0
    deskew_max_degrees: float = 20.0  # search range of the skew estimate (REQ-OCR-008: +/-15)
    detect_orientation: bool = True
    use_layout: bool = True
    # Smallest layout region kept, in layout output pixels (layout.inference.MIN_AREA_PX, ADR-0015 am. 2026-12-06).
    layout_min_area: int = 8
    # Column handling (ADR-0030): split lines that run across a narrow column gutter, and read lines inside a layout
    # region column by column (text regions with columns become one block per column).
    gutter_split: bool = True
    region_column_order: bool = True
    # Also split at a gutter that at least six rows nearby show when the text on one side of it is as short as this x
    # the median word height: the last line of a paragraph (ADR-0045). None = both sides need a column's width of text.
    gutter_short_side: float | None = 0.5
    # Narrowest whitespace (x median word height) read as a column gutter by XY-cut. 1.5 missed real letterpress
    # gutters (about 1.3 x); see ADR-0030 for the validation choice.
    column_gap: float = 0.5
    # Order blocks that no whitespace cut separates by pairwise reading-order rules (ADR-0030) instead of
    # top-to-bottom; only with region_column_order.
    topological_order: bool = True
    # Merge text regions whose boxes overlap by >= this share of the smaller box before lines join regions
    # (ADR-0031); None = off. region_merge_types: "body" (paragraph, list, form field) or "text" (also headings,
    # titles, captions, footnotes). Also merge text regions that one line falls into by >= region_merge_line_share
    # of its area in each, after the gutter split; None = off. Chosen on the REAL validation split: page CER
    # 0.318123 -> 0.316239, -0.0019 [-0.0037, -0.0005], no language worse (0.3 overlap and 0.4 share were no better).
    region_merge_overlap: float | None = 0.5
    region_merge_types: str = "text"
    region_merge_line_share: float | None = 0.25
    # Read the columns of one table, list or index row by row even when the layout model labels each column as its own
    # region (ADR-0045): lines of the narrower column under this x the median word height, and those of the other one
    # too when it is running text with at least as many lines. None = off.
    row_merge_width: float | None = 14.0
    # Words more than this x as tall as the median word (a pen stroke or a stain on a word, a drop cap) do not decide
    # what is a row: they join the nearest one, and the words after them are compared with the words of ordinary height
    # (ADR-0045, rule 15; reading_order._group_around_tall). None = off.
    row_tall_words: float | None = None
    # Join two pieces of a row over a wide gap that holds print without a word box (words under a pen stroke or a stain
    # that were not detected), when no white in it is wider than this x the median word height (ADR-0045, rule 16;
    # reading_order.join_over_holes). None = off.
    row_hole_white: float | None = None
    # Rows, columns and blocks are found with word boxes this x as high as detected (around the same middle). Their
    # limits are multiples of the median word height and were chosen with a detector whose boxes are lower: those of a
    # detector trained on real pages are about 8 % higher (ADR-0045, rule 17). None = as detected.
    row_box_height: float | None = None
    # Drop lines whose mean word score is below this: noise in drawings, borders and the neighbouring page's edge
    # (ADR-0045). Nothing is dropped when that would take more than three quarters of its words. None = off.
    min_line_score: float | None = 0.5
    # Drop words without a letter or digit at either end of a line when they score below this: specks and rules read
    # as punctuation (ADR-0045). None = off.
    edge_mark_score: float | None = 0.7
    # Drop lines made only of dandas, bars and dashes whatever they score (page borders, ornaments and dirt), and in
    # other lines marks and stray Latin letters that score below this (ADR-0045, amendment). Tables are left alone.
    # None = off.
    stray_mark_score: float | None = None
    # Drop upright lines of a frame or a column rule that were read as a danda or a dash: words without a letter or
    # digit at least this x as tall as the median of the others, whatever their score (reading_order.drawn_rules).
    # None = off.
    drawn_rule_height: float | None = None
    orientation_sample: int = 24
    orientation_candidates: str = "all"  # "all" = score 0/90/180/270; "axis" = box-aspect vote first
    # Early accept: if the upright reading scores >= this, only 180 is still checked (90/270 skipped). Chosen on
    # validation (max 0-degree score of a rotated page 0.737). Skipping 180 as well failed 1/84 held-out trials.
    orientation_accept: float = 0.80
    # A page is turned only when the turned reading scores at least this much above the upright one: near-ties are
    # noise (a 1689 page read 0.4814 upright and 0.4816 upside down with rec-v18-real2). On real validation the upright
    # page beat the upside-down one by >= 0.05 (ADR-0043).
    orientation_margin: float = 0.02
    # A page is turned only when the turned sample holds at least this many letters in words scored low_confidence or
    # better, and no less such text (letters x score) than the upright one. Drawings read as dashes and dandas in
    # every direction, and their mean score says nothing (ADR-0045). 1 = only the comparison with the upright sample.
    # 0 = off.
    orientation_min_letters: int = 0
    rec_batch_size: int = 64
    # Recognition test-time augmentation (spec v2 §14.2 "accurate"): every word is read again with each of these
    # vertical crop paddings, and the reading with the highest recognizer score is kept. () = off.
    rec_tta_pads: tuple[float, ...] = ()
    # Word boxes taller than wide (a single tall syllable, "I", a digit; 9 % of real words, 20 % in Hindi). "rotate"
    # (historical name): stretched sideways into a wide crop, as training crops up to RC6 were cut (ADR-0034);
    # "upright": read undistorted; "best": read both ways and keep the higher recognizer score (ties keep "rotate").
    # "upright" chosen on the REAL validation split (ADR-0032): page CER -0.0014 [-0.0020, -0.0009], word recall
    # +0.0044, no language worse ("best" -0.0012).
    tall_words: str = "upright"
    # Vertical text (ADR-0035): boxes at least this many times taller than wide are also read turned 90 degrees each
    # way, and words that read better turned become vertical lines after the page's other text. None = off.
    vertical_min_aspect: float | None = None
    # Language model (ADR-0040): weight of a letter-sequence model built from the CC0 word lists that re-ranks the
    # recognizer's own best readings of uncertain words. None = off. Chosen on the REAL validation split: page CER
    # 0.1765 -> 0.1554, all ten languages better.
    lm_weight: float | None = 0.5
    # Name of a set of word counts from real training pages (``<artifacts>/word-counts/<name>``, built by
    # scripts/build_word_counts.py) for the language model, which then uses its own weights instead of lm_weight and
    # also guides the search for readings (ADR-0047). "active" = the active set, if there is one; "" = off. The
    # pipeline replaces "active" by the set's name. A named set needs lm_weight.
    word_counts: str = ACTIVE
    # Letter model for words the word counts do not know: "kneser-ney" (six letters, ADR-0047 amendment) or "" (the
    # five-letter model ADR-0047 began with). No effect without word counts.
    lm_letters: str = KNESER_NEY
    # Let the active partner recognizers (ADR-0041) read every word too. Needs lm_weight; no effect without a partner.
    use_partner: bool = True
    # At most this many of the active partners read along, in the order of their families: a profile can leave out the
    # third reader for speed. Partners that are named by hand (``partner_ref``) all read. None = every active one.
    max_partners: int | None = None
    # Second look (ADR-0041 am.): the recognizers read uncertain words again from a crop with this much vertical
    # padding (x word height), and every such reading has a say like one more recognizer. second_look_max_score: only
    # words scored below it (None = every uncertain word). Needs lm_weight, no effect without it. None = off.
    second_look_pad: float | None = None
    second_look_max_score: float | None = None
    # Strips (ADR-0051, pipeline/strips.py): the main recognizer also reads runs of up to this many neighbouring words
    # as one image, and each word's piece of it has a say like one more recognizer. 2 to 12; 6 is the value it was
    # measured with. Needs lm_weight, no effect without it. None = off.
    strip_words: int | None = None
    # Page-level script prior (ADR-0005 amendment 2). Real pages are written in one Indic script plus Latin. When one
    # non-Latin script holds >= page_script_min_share of the page's recognised non-Latin letters (and there are at
    # least page_script_min_letters of them), words containing letters of another non-Latin script are re-read with
    # the output restricted to {that script, Latin}. Bilingual pages fall under the share and are left alone.
    page_script_prior: bool = True
    page_script_min_share: float = 0.75
    page_script_min_letters: int = 20
    # Latin page prior (T-086): when no non-Latin script dominates and Latin holds >= this share of ALL recognised
    # letters (at least page_script_min_letters), words containing non-Latin letters are re-read restricted to Latin.
    # Real English book pages carry stray Indic letters from recognizer confusions (a->ટ). 0.97 chosen on the real
    # validation split (en CER -0.003, others unchanged; 0.90 gained a little more but risks bilingual pages, which the
    # evaluation set does not contain). None = off.
    page_latin_min_share: float | None = 0.97
    # Word clean-up from line and page context (ADR-0037, pipeline/cleanup.py): dandas read as l, I or |, and split
    # vowel signs; and dropping words scored below noise_script_score in a script the page is not written in
    # (ornaments and borders; None = off). Both chosen on the REAL validation split.
    mark_cleanup: bool = True
    noise_script_score: float | None = 0.6
    # A word that is only a danda joins the word before it in a Devanagari or Bengali line ("थी ।" -> "थी।"):
    # old books print a space before the danda, standard spelling has none (pipeline/cleanup.py).
    attach_dandas: bool = True
    # Add the danda (or double danda) that is printed after a word but lies outside every detected word box, in
    # Devanagari, Bengali and Gurmukhi lines (ADR-0045, pipeline/danda_strokes.py). Not in tables.
    danda_strokes: bool = True
    # Add the punctuation that is printed beside a word but lies outside every word box: the recognizers read the word
    # again with that ink in its crop, and a mark is added when it makes the reading likelier by this much (log of the
    # ratio, mean over the recognizers; ADR-0045, pipeline/loose_marks.py). Not in tables. None = off.
    loose_marks: float | None = None
    # Join same-line detector boxes closer than this x their height before recognition: fragments of one word
    # (ADR-0006 amendment 2). None = off: rejected on real validation (gaps inside letterpress words overlap the
    # spaces between words).
    word_merge_gap: float | None = None
    # Join two words of a Tamil, Telugu, Kannada or Malayalam line that stand close together when the word counts find
    # them this much likelier as one word than as two (log of the ratio of the chances): the detector cuts long words
    # in two (ADR-0045, pipeline/cleanup.py). Not in tables; no effect without word_counts. None = off.
    join_cut_words: float | None = 5.0
    # Running text (``Page.text``, TXT, Markdown and HTML) has a word printed over a line end in one piece: with a
    # hyphen, or without one when the word counts find it this much likelier as one word than as two (ADR-0045,
    # pipeline/cleanup.py; 4.0 to 6.0 did about equally well). Words and lines stay as printed (``Line.whole_word``
    # names the word). No effect without word_counts. None = off.
    join_line_ends: float | None = None
    # Split a word at white space inside its box, and join two words without white between them (Tamil, Telugu, Kannada
    # and Malayalam lines), when the ink and the word counts together say so: the log ratio a missed space needs
    # (ADR-0045, pipeline/word_spaces.py; chosen: 5.0). Not in tables; no effect without word_counts. None = off.
    word_spaces: float | None = None
    # Table structure reader when a learned table model is active: "rules" (ADR-0016 baseline), "learned", or
    # "hybrid" (rules when a full ruling grid is found, else learned). Without an active model: always "rules".
    table_reader: str = "hybrid"
    document_timeout_s: float = 300.0
    limits: InputLimits = InputLimits()
    # Name of the profile these settings came from (pipeline/profiles.py); recorded in every result.
    profile: str = "balanced"


def pipeline_config_with(options: dict[str, Any] | None, base: PipelineConfig | None = None) -> PipelineConfig:
    """The default PipelineConfig with ``options`` applied (evaluation experiments). Unknown names, ``limits`` and
    values of the wrong type are refused; ints are accepted for float fields and ``None`` only for optional
    settings (declared ``... | None``: an optional stage switched off). ``base`` (default: the default settings)
    is what the options change, e.g. a profile's settings."""
    cfg = base or PipelineConfig()
    if not options:
        return cfg
    known = {f.name for f in fields(PipelineConfig)} - {"limits", "profile"}
    optional = {f.name for f in fields(PipelineConfig) if "None" in str(f.type)}
    whole = {f.name for f in fields(PipelineConfig) if str(f.type) == "int | None"}
    out: dict[str, Any] = {}
    for k, v in options.items():
        if k not in known:
            raise ValueError(f"unknown pipeline option {k!r}; known: {', '.join(sorted(known))}")
        default = getattr(cfg, k)
        if isinstance(default, tuple):
            if not isinstance(v, list | tuple) or any(isinstance(x, bool) or not isinstance(x, int | float) for x in v):
                raise ValueError(f"pipeline option {k!r} needs a list of numbers, got {v!r}")
            out[k] = tuple(float(x) for x in v)
            continue
        if v is None and k in optional:
            out[k] = None
            continue
        if k in whole:
            if isinstance(v, bool) or not isinstance(v, int | float) or not float(v).is_integer():
                raise ValueError(f"pipeline option {k!r} needs a whole number, got {v!r}")
            out[k] = int(v)
        elif default is None or isinstance(default, float):
            if isinstance(v, bool) or not isinstance(v, int | float):
                raise ValueError(f"pipeline option {k!r} needs a number, got {v!r}")
            out[k] = float(v)
        elif not isinstance(v, type(default)) or (isinstance(v, bool) and not isinstance(default, bool)):
            raise ValueError(f"pipeline option {k!r} needs {type(default).__name__}, got {v!r}")
        else:
            out[k] = v
    return replace(cfg, **out)


def _quality(gray: np.ndarray) -> tuple[float, float]:
    small = (
        gray
        if max(gray.shape) <= 1600
        else cv2.resize(gray, None, fx=1600 / max(gray.shape), fy=1600 / max(gray.shape))
    )
    return float(cv2.Laplacian(small, cv2.CV_64F).var()), float(small.std() / 255.0)


def _off_horizontal(deg: float) -> float:
    a = abs(deg) % 180.0
    return min(a, 180.0 - a)


def crop_word(gray: np.ndarray, poly: np.ndarray, pad: float, pad_x: float | None = None,
              upright: bool = False) -> np.ndarray:
    """Rectified crop of a word polygon. By default the output is as wide as the box's long side. A box taller than
    wide is then STRETCHED into a wide image, not turned: the corners are re-ordered from the top left, so the top of
    the word stays on top (ADR-0034; training crops up to RC6 were cut this way). ``upright``: the side closest to the
    page's horizontal gives the width instead, so a tall word (a single tall syllable, "I", a digit) keeps its shape."""
    (cx, cy), (w, h), ang = cv2.minAreaRect(np.asarray(poly, np.float32))
    if upright:
        if _off_horizontal(ang - 90) < _off_horizontal(ang):
            w, h, ang = h, w, ang - 90
    elif w < h:  # make width the long side so text is horizontal
        w, h, ang = h, w, ang - 90
    p = pad * h
    px = (pad if pad_x is None else pad_x) * h  # small horizontal pad: neighbouring words are ~0.3h away
    src = order_clockwise(cv2.boxPoints(((cx, cy), (w + 2 * px, h + 2 * p), ang))).astype(np.float32)
    ow, oh = max(4, int(round(w + 2 * px))), max(4, int(round(h + 2 * p)))
    dst = np.array([[0, 0], [ow, 0], [ow, oh], [0, oh]], dtype=np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(gray, m, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def crop_turned(gray: np.ndarray, poly: np.ndarray, pad: float, pad_x: float, turn: int) -> np.ndarray:
    """Crop of a word printed sideways, turned clockwise by ``turn`` (90 or 270) so that it reads horizontally. The
    padding is relative to the text height, which is the box's width on the page."""
    b = Box.of(np.asarray(poly))
    k = (b.x1 - b.x0) / max(1e-6, b.h)
    return rotate_page(crop_word(gray, poly, pad_x * k, pad * k, upright=True), turn)


def turned_by_crop(poly: np.ndarray) -> bool:
    """True for a word box taller than wide: its long side is more than 45 degrees off the page's horizontal, so
    ``crop_word``'s default stretches it (the name predates ADR-0034; nothing is turned)."""
    (_, _), (w, h), ang = cv2.minAreaRect(np.asarray(poly, np.float32))
    return _off_horizontal(ang if w >= h else ang - 90) > 45.0


_ROT = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def rotate_page(gray: np.ndarray, k: int) -> np.ndarray:
    """Rotate clockwise by k in {0, 90, 180, 270}."""
    return gray if k == 0 else cv2.rotate(gray, _ROT[k])


def unrotate_points(pts: np.ndarray, k: int, w: int, h: int) -> np.ndarray:
    """Map points from a page rotated clockwise by k back to the original (w x h) page."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    x, y = p[:, 0], p[:, 1]
    if k == 0:
        return p
    if k == 90:
        return np.stack([y, h - x], axis=1)
    if k == 180:
        return np.stack([w - x, h - y], axis=1)
    if k == 270:
        return np.stack([w - y, x], axis=1)
    raise ValueError(f"unsupported rotation {k}")


def _box_poly(b: Box, to_page: Callable[[np.ndarray], np.ndarray]) -> list[tuple[float, float]]:
    """An upright-frame box as a clockwise quadrilateral in original-page pixels (rotated when the page was
    deskewed)."""
    pts = np.array([[b.x0, b.y0], [b.x1, b.y0], [b.x1, b.y1], [b.x0, b.y1]], dtype=np.float64)
    return [(round(float(x), 2), round(float(y), 2)) for x, y in order_clockwise(to_page(pts))]


def _model_ref(prov, status: str) -> ModelRef:
    return ModelRef(
        family=prov.model_family,
        version=prov.model_version,
        checkpoint_sha256=prov.checkpoint_sha256,
        status=status,
        smoke_test=prov.smoke_test,
        track=prov.track,
    )


def _has_real_heldout_eval(artifact_dir: Path) -> bool:
    ev = artifact_dir / "evaluations"
    if not ev.is_dir():
        return False
    for f in [*ev.glob("*.json"), *ev.glob("e2e/*.json")]:  # e2e: page-level reports on real documents
        r = json.loads(f.read_text(encoding="utf-8"))
        if r.get("split") == "test" and r.get("dataset", {}).get("origin") != "synthetic":
            return True
    return False


def _check_config(cfg: PipelineConfig) -> None:
    if cfg.table_reader not in ("rules", "learned", "hybrid"):
        raise ValueError("table_reader must be rules, learned or hybrid")
    if cfg.tall_words not in ("rotate", "upright", "best"):
        raise ValueError("tall_words must be rotate, upright or best")
    if cfg.lm_weight is not None and not 0 < cfg.lm_weight <= 5:
        raise ValueError("lm_weight must be in (0, 5], or None to switch the language model off")
    if cfg.word_counts not in ("", ACTIVE) and cfg.lm_weight is None:
        raise ValueError("word_counts needs the language model (lm_weight)")
    if cfg.second_look_pad is not None and not 0 <= cfg.second_look_pad <= 1:
        raise ValueError("second_look_pad must be in [0, 1], or None to switch the second look off")
    if cfg.second_look_max_score is not None and not 0 < cfg.second_look_max_score <= 1:
        raise ValueError("second_look_max_score must be in (0, 1], or None to look again at every uncertain word")
    if cfg.max_partners is not None and cfg.max_partners < 1:
        raise ValueError("max_partners must be at least 1, or None for every active one (use_partner: false for none)")
    if cfg.strip_words is not None and cfg.strip_words not in range(2, 13):
        raise ValueError("strip_words must be a whole number from 2 to 12, or None to switch strips off")
    if cfg.lm_letters not in ("", KNESER_NEY):
        raise ValueError(f'lm_letters must be "{KNESER_NEY}" or ""')
    if cfg.min_line_score is not None and not 0 < cfg.min_line_score < 1:
        raise ValueError("min_line_score must be in (0, 1), or None to keep every line")
    if cfg.edge_mark_score is not None and not 0 < cfg.edge_mark_score <= 1:
        raise ValueError("edge_mark_score must be in (0, 1], or None to keep every mark")
    if cfg.stray_mark_score is not None and not 0 < cfg.stray_mark_score <= 1:
        raise ValueError("stray_mark_score must be in (0, 1], or None to keep every mark")
    if cfg.loose_marks is not None and not 0 < cfg.loose_marks <= 20:
        raise ValueError("loose_marks must be in (0, 20], or None to leave such marks out")
    if cfg.drawn_rule_height is not None and cfg.drawn_rule_height < 1.2:
        raise ValueError("drawn_rule_height must be at least 1.2, or None to keep every mark")
    if cfg.det_split_tall is not None and cfg.det_split_tall < 1.2:
        raise ValueError("det_split_tall must be at least 1.2, or None to switch it off")
    if cfg.dark_ground_area is not None and not 0 < cfg.dark_ground_area < 1:
        raise ValueError("dark_ground_area must be in (0, 1), or None to read dark areas as they are")
    if cfg.orientation_min_letters < 0:
        raise ValueError("orientation_min_letters must be 0 (off) or more")
    if cfg.row_merge_width is not None and cfg.row_merge_width <= 0:
        raise ValueError("row_merge_width must be positive, or None to switch row merging off")
    if cfg.row_tall_words is not None and cfg.row_tall_words < 1.2:
        raise ValueError("row_tall_words must be at least 1.2, or None to treat every word alike")
    if cfg.row_hole_white is not None and not 0 < cfg.row_hole_white < 2:
        raise ValueError("row_hole_white must be in (0, 2), or None to leave such rows in pieces")
    if cfg.row_box_height is not None and not 0.5 <= cfg.row_box_height <= 1.5:
        raise ValueError("row_box_height must be in [0.5, 1.5], or None for the boxes as detected")
    if cfg.gutter_short_side is not None and cfg.gutter_short_side <= 0:
        raise ValueError("gutter_short_side must be positive, or None to switch short sides off")
    if cfg.join_cut_words is not None and cfg.join_cut_words <= 0:
        raise ValueError("join_cut_words must be positive, or None to switch joining off")
    if cfg.join_line_ends is not None and cfg.join_line_ends <= 0:
        raise ValueError("join_line_ends must be positive, or None to leave line ends as printed")
    if cfg.word_spaces is not None and cfg.word_spaces <= 0:
        raise ValueError("word_spaces must be positive, or None to keep the detector's spaces")
    if cfg.region_merge_types not in MERGE_TYPES:
        raise ValueError(f"region_merge_types must be one of {', '.join(sorted(MERGE_TYPES))}")


def _on_page(scan: np.ndarray, boxes: list, cfg: PipelineConfig, turn: int = 0, inv: np.ndarray | None = None,
             size: tuple[int, int] = (0, 0)) -> list:
    """``boxes`` without those outside the page, unless that is switched off.

    They are always judged on the page as scanned: deskewing adds paper-coloured corners, so a facing page's strip no
    longer touches the side. The boxes were found on ``scan`` after deskewing (``inv`` maps back to it, ``size``: width
    and height of the deskewed image) and then turning clockwise by ``turn``."""
    if not cfg.skip_outside_page or not boxes:
        return boxes
    pts = np.stack([b.polygon for b in boxes]).astype(np.float64)
    rows = pts[:, :, 1].mean(axis=1)  # whether two words are level only shows after deskewing
    view = rotate_page(scan, turn)
    if inv is not None:
        flat = cv2.transform(unrotate_points(pts, turn, *size)[:, None], inv)[:, 0]
        pts = unrotate_points(flat, -turn % 360, view.shape[1], view.shape[0]).reshape(-1, 4, 2)
    upright = np.concatenate([pts.min(axis=1), pts.max(axis=1)], axis=1)
    return [b for b, off in zip(boxes, outside_page(view, upright, rows), strict=True) if not off]


# Word scores depend a little on the batch a word is read in: the widest word of a batch has no paper to its right. On
# real validation pages that moved one score by up to 0.12, and the sum over a sample of 24 words by up to 0.12 on
# upright pages and by up to 0.40 on pages upside down, whose words read badly. A page's direction is only decided from
# scores of other batches when it would be the same with the sum moved by this much, and by a tenth of what the sample
# falls short of a perfect reading.
READING_NOISE = 0.25


def _standing(boxes: list) -> int:
    """How many boxes are clearly taller than wide."""
    return sum(1 for b in boxes if np.ptp(b.polygon[:, 1]) > 1.5 * np.ptp(b.polygon[:, 0]))


def orientation_words(boxes: list, count: int) -> list:
    """The ``count`` boxes that say most about the page's direction: the largest ones of ordinary text size.

    Pieces of drawings and borders are often the largest boxes on a page and read about as badly in every direction.
    Boxes thicker than twice the page's typical text (median short side, weighted by length) only fill up the sample."""
    if not boxes:
        return []
    sides = np.array([cv2.minAreaRect(np.asarray(b.polygon, np.float32))[1] for b in boxes], float)
    short, long = sides.min(axis=1), sides.max(axis=1)
    order = np.argsort(short)
    typical = short[order][np.searchsorted(np.cumsum(long[order]), long.sum() / 2)]
    area = [float(np.ptp(b.polygon[:, 0]) * np.ptp(b.polygon[:, 1])) for b in boxes]
    ranked = sorted(range(len(boxes)), key=lambda i: (short[i] > 2 * typical, -area[i]))
    return [boxes[i] for i in ranked[:count]]


class OCRPipeline:
    _more_partners: tuple[tuple[Recognizer, ModelRef], ...] = ()  # recognizers after the partner, with their names

    def __init__(
        self,
        detector: Detector,
        recognizer: Recognizer,
        *,
        det_status: str = "unregistered",
        rec_status: str = "unregistered",
        det_dir: Path | None = None,
        rec_dir: Path | None = None,
        config: PipelineConfig | None = None,
        layout=None,
        layout_status: str = "unregistered",
        classifier=None,
        classifier_status: str = "unregistered",
        table_model=None,
        table_status: str = "unregistered",
        partner: Recognizer | None = None,
        partner_status: str = "unregistered",
        partners: Sequence[Recognizer] = (),
        partners_status: Sequence[str] = (),
        artifacts: str | Path = "artifacts",
    ):
        """``partner``, then ``partners``: any number of recognizers that read along. ``partners_status``: one for
        each of ``partners``, or none for models that are not registered."""
        _check_config(config or PipelineConfig())
        self._loaded: dict[Path, Any] = {}  # models by artifact directory (``from_registry``)
        self.table_model = table_model
        self.table_ref = _model_ref(table_model.provenance, table_status) if table_model is not None else None
        self.classifier = classifier
        self.cls_ref = _model_ref(classifier.provenance, classifier_status) if classifier is not None else None
        self.detector = detector
        self.layout = layout
        self.layout_ref = _model_ref(layout.provenance, layout_status) if layout is not None else None
        self.recognizer = recognizer
        everyone = [(partner, partner_status)] if partner is not None else []
        everyone += zip(partners, partners_status or ["unregistered"] * len(partners), strict=True)
        for reader, _ in everyone:
            recognizer.check_partner(reader)
        named = tuple((reader, _model_ref(reader.provenance, status)) for reader, status in everyone)
        self._partner: Recognizer | None = named[0][0] if named else None
        self._partner_ref: ModelRef | None = named[0][1] if named else None
        self._more_partners = named[1:]
        if self._more_partners:  # each works in buffers of its own; a page after giving them back takes seconds longer
            detector.keep_bytes = KEEP_BYTES * len(named)
        self._artifacts = Path(artifacts)
        self.cfg = self._with_counts(config or PipelineConfig())
        self.det_ref = _model_ref(detector.provenance, det_status)
        self.rec_ref = _model_ref(recognizer.provenance, rec_status)
        self.rec_dir = rec_dir
        self._cal_cache: tuple[tuple[str, str | None, str | None], Any] | None = None
        self.real_eval = bool(
            rec_dir and det_dir and _has_real_heldout_eval(rec_dir) and _has_real_heldout_eval(det_dir)
        )
        self._lock = threading.Lock()  # models are not re-entrant across threads on all backends
        self._count_lms: dict[tuple[str, float, str], WordLanguageModel] = {}  # shared by with_config copies
        self._lm()  # missing or changed word counts are refused here, not on the first page

    @property
    def partner(self) -> Recognizer | None:
        """The second recognizer, when there is one and the settings use it."""
        return self._partner if self.cfg.use_partner and self.cfg.lm_weight is not None else None

    @property
    def partner_ref(self):
        return self._partner_ref if self.partner is not None else None

    @property
    def partners(self) -> tuple[Recognizer, ...]:
        """All recognizers that read along with the first one, the partner first."""
        return () if self.partner is None else (self.partner, *(reader for reader, _ in self._more_in_use))

    @property
    def _more_in_use(self) -> tuple[tuple[Recognizer, ModelRef], ...]:
        most = self.cfg.max_partners
        return self._more_partners if most is None else self._more_partners[:most - 1]

    @property
    def partner_refs(self) -> dict[str, ModelRef]:
        """The names of ``partners`` under the keys they have in results and reports."""
        if self.partner_ref is None:
            return {}
        more = {f"recognizer_partner_{n}": ref for n, (_, ref) in enumerate(self._more_in_use, start=2)}
        return {"recognizer_partner": self.partner_ref, **more}

    @property
    def partners_sha256(self) -> str | None:
        """What a calibration knows the partners by: the checksum of the only one, or of all in a fixed order (their
        order changes nothing). None without a partner."""
        return "+".join(sorted(ref.checkpoint_sha256 for ref in self.partner_refs.values())) or None

    @property
    def layout_sha256(self) -> str | None:
        """Checksum of the layout model the settings use, None without one."""
        return self.layout_ref.checkpoint_sha256 if self.layout_ref is not None and self.cfg.use_layout else None

    @property
    def word_counts_ref(self) -> WordCountsRef | None:
        """Name and checksum of the word counts the language model uses, None without any."""
        lm = self._lm()
        counts = lm.counts if lm is not None else None
        return WordCountsRef(name=counts.directory.name, sha256=counts.sha256) if counts is not None else None

    def calibration(self):
        """The word calibration fitted on exactly these models and this configuration, or None (ADR-0029)."""
        from strataocr.pipeline.calibration import config_fingerprint, load_calibration

        fp = config_fingerprint(self.cfg)
        # with_config copies share the models but may leave the partners out, which is not part of the fingerprint
        key = (fp, self.partners_sha256, self.layout_sha256)
        if self._cal_cache is None or self._cal_cache[0] != key:
            cal = load_calibration(self.rec_dir, self.det_ref.checkpoint_sha256, self.rec_ref.checkpoint_sha256, *key)
            self._cal_cache = (key, cal)
        return self._cal_cache[1]

    def with_config(self, config: PipelineConfig) -> OCRPipeline:
        """The same loaded models with other settings (a profile): no second copy of any model; calls on both
        pipelines share one model lock."""
        _check_config(config)
        other = copy.copy(self)
        other.cfg = other._with_counts(config)
        other._lm()
        return other

    @classmethod
    def from_registry(
        cls,
        artifacts: str | Path = "artifacts",
        *,
        device: str = "auto",
        recognizer_ref: str | None = None,
        detector_ref: str | None = None,
        layout_ref: str | None = None,
        table_ref: str | None = None,
        partner_ref: str | Sequence[str] | None = None,
        config: PipelineConfig | None = None,
        beside: OCRPipeline | None = None,
    ) -> OCRPipeline:
        """``partner_ref``: one recognizer that reads along, or several; they replace all active partners, and all of
        them read (``max_partners`` only limits the active ones). ``beside``: a pipeline from the same registry on the
        same device; models and word counts that both need are loaded once."""
        from strataocr.registry.registry import ModelRegistry

        reg = ModelRegistry(artifacts)

        def resolve(ref: str | None, family: str) -> tuple[Path, str]:
            if ref:
                p = Path(ref)
                if p.is_dir():
                    return p, "unregistered"
                e = reg.find_version(ref)
                return Path(e["artifact_dir"]), e["status"]
            act = reg.active(family)
            if act is None:
                raise ModelUnavailable(
                    f"no active {family} model. Train one and run `strataocr models activate <version>`; "
                    "StrataOCR does not fall back to any external OCR engine."
                )
            return Path(act["artifact_dir"]), act["status"]

        loaded = beside._loaded if beside is not None else {}

        def load(kind: Any, path: Path) -> Any:
            path = path.resolve()
            if path not in loaded:
                loaded[path] = kind.from_artifact(path, device)
            return loaded[path]

        rec_dir, rec_status = resolve(recognizer_ref, REC_FAMILY)
        det_dir, det_status = resolve(detector_ref, DET_FAMILY)
        partners: list[tuple[Recognizer, str]] = []
        if config is None or (config.use_partner and config.lm_weight is not None):
            wanted = [partner_ref] if isinstance(partner_ref, str) else list(partner_ref or ())
            found = [resolve(ref, PARTNER_FAMILY) for ref in wanted if ref]
            if found and config is not None:
                config = replace(config, max_partners=None)
            elif not found:  # optional models
                found = [resolve(None, family) for family in (PARTNER_FAMILY, PARTNER_2_FAMILY)
                         if reg.active(family) is not None][:config.max_partners if config is not None else None]
            partners = [(load(Recognizer, path), status) for path, status in found]
        layout, layout_status = None, "unregistered"
        if (config is None or config.use_layout) and (layout_ref or reg.active(LAYOUT_FAMILY) is not None):
            from strataocr.layout.inference import LayoutModel

            lay_dir, layout_status = resolve(layout_ref, LAYOUT_FAMILY)  # optional model: absent = geometric only
            layout = load(LayoutModel, lay_dir)
        classifier, cls_status = None, "unregistered"
        if reg.active(CLS_FAMILY) is not None:
            from strataocr.document.classifier import DocClassifier

            cls_dir, cls_status = resolve(None, CLS_FAMILY)
            classifier = load(DocClassifier, cls_dir)
        table_model, table_status = None, "unregistered"
        if (config is None or config.table_reader != "rules") and (table_ref or reg.active(TABLE_FAMILY) is not None):
            from strataocr.tables.learned import TableStructureModel

            tab_dir, table_status = resolve(table_ref, TABLE_FAMILY)  # optional model: absent = rule-based reader
            table_model = load(TableStructureModel, tab_dir)
        detector, recognizer = load(Detector, det_dir), load(Recognizer, rec_dir)
        for reader in (detector, recognizer, *(p for p, _ in partners), layout, classifier, table_model):
            if reader is not None:
                replace_batch_norm(reader.model)
        pipe = cls(
            detector,
            recognizer,
            det_status=det_status,
            rec_status=rec_status,
            det_dir=det_dir,
            rec_dir=rec_dir,
            config=config,
            layout=layout,
            layout_status=layout_status,
            classifier=classifier,
            classifier_status=cls_status,
            table_model=table_model,
            table_status=table_status,
            partners=[p for p, _ in partners],
            partners_status=[status for _, status in partners],
            artifacts=artifacts,
        )
        pipe._loaded = loaded
        if beside is not None:
            pipe._count_lms, pipe._lock = beside._count_lms, beside._lock
            readers = sum(isinstance(m, Recognizer) for m in loaded.values())
            for model in loaded.values():
                if isinstance(model, Detector):  # as in __init__: every recognizer works in buffers of its own
                    model.keep_bytes = KEEP_BYTES * max(1, readers - 1)
        return pipe

    # ------------------------------------------------------------------ public entry points
    def process_bytes(
        self,
        data: bytes,
        *,
        filename: str | None = None,
        document_id: str | None = None,
        cancel: threading.Event | None = None,
        request_id: str | None = None,
    ) -> OCRResult:
        mime = sniff_mime(data)
        t0 = time.perf_counter()
        pages, text_layers = decode_document_with_text(data, self.cfg.limits)
        decode_ms = (time.perf_counter() - t0) * 1000
        source = {
            "mime": mime,
            "bytes": len(data),
            "filename": Path(filename).name if filename else None,
            "pages": len(pages),
        }
        return self.process_pages(
            pages,
            source=source,
            document_id=document_id,
            cancel=cancel,
            request_id=request_id,
            extra_timings={"decode": decode_ms},
            text_layers=text_layers,
        )

    def process_image_file(self, path: str | Path) -> OCRResult:
        return self.process_bytes(Path(path).read_bytes(), filename=str(path))

    def process_pdf_file(self, path: str | Path, dpi: int | None = None) -> OCRResult:
        if dpi:
            from dataclasses import replace

            self.cfg.limits = replace(self.cfg.limits, pdf_dpi=dpi)
        return self.process_bytes(Path(path).read_bytes(), filename=str(path))

    def process_pages(
        self,
        pages: list[np.ndarray],
        *,
        source: dict,
        document_id: str | None = None,
        cancel: threading.Event | None = None,
        request_id: str | None = None,
        extra_timings: dict | None = None,
        text_layers: list[PageText | None] | None = None,
    ) -> OCRResult:
        """``text_layers``: each PDF page's own text. It is checked against the finished OCR result and reported next
        to it (``Page.pdf_text_layer``); it never influences the OCR output (spec v2 §5.1)."""
        deadline = time.monotonic() + self.cfg.document_timeout_s
        t0 = time.perf_counter()
        out_pages: list[Page] = []
        for i, gray in enumerate(pages):
            if cancel is not None and cancel.is_set():
                raise Cancelled("job cancelled")
            if time.monotonic() > deadline:
                raise TimeoutExceeded("document processing exceeded its time limit")
            try:
                out_pages.append(self._process_page(gray, i, cancel))
            except Cancelled:
                raise
            except StrataError as exc:
                out_pages.append(self._failed_page(gray, i, exc.code, exc.message))
            except Exception as exc:  # noqa: BLE001 - isolate unexpected failures to this page
                out_pages.append(self._failed_page(gray, i, "page_failed", type(exc).__name__))
            if text_layers and text_layers[i] is not None:
                try:
                    out_pages[i].pdf_text_layer = check_text_layer(text_layers[i], gray, out_pages[i])
                except Exception as exc:  # noqa: BLE001 - an optional extra must not cost the OCR result
                    out_pages[i].warnings.append(Warning_(code="pdf_text_layer_failed", message=type(exc).__name__))
        warnings = []
        refs = (self.det_ref, self.rec_ref, *self.partner_refs.values(), self.layout_ref, self.cls_ref,
                self.table_ref)
        for ref in (r for r in refs if r is not None):
            if ref.status != "stable":
                warnings.append(
                    Warning_(
                        code="model_not_stable",
                        message=f"{ref.family}@{ref.version} status is {ref.status}; output is not release quality",
                    )
                )
            if ref.smoke_test:
                warnings.append(
                    Warning_(
                        code="smoke_test_model",
                        message=f"{ref.family}@{ref.version} is a laptop "
                        "smoke-test model trained on synthetic data only",
                    )
                )
        if not self.real_eval:
            warnings.append(
                Warning_(
                    code="accuracy_unmeasured_on_real_documents",
                    message="models have no held-out evaluation on real (non-synthetic) documents",
                )
            )
        if missing := missing_parts(self.cfg.profile, len(self.partners), bool(self.word_counts_ref)):
            warnings.append(Warning_(code="profile_incomplete", message=f"profile {self.cfg.profile} was read without "
                                     f"{' and '.join(missing)}; it was measured with them"))
        result = OCRResult(
            request_id=request_id or uuid.uuid4().hex,
            document_id=document_id,
            created_at=datetime.now(UTC),
            source=source,
            models={
                "detector": self.det_ref,
                "recognizer": self.rec_ref,
                **self.partner_refs,
                **({"layout": self.layout_ref} if self.layout_ref else {}),
                **({"classifier": self.cls_ref} if self.cls_ref else {}),
                **({"table": self.table_ref} if self.table_ref else {}),
            },
            preprocessing_version=PIPELINE_VERSION,
            profile=self.cfg.profile,
            word_counts=self.word_counts_ref,
            calibration=({"report_id": cal.report_id, "method": "platt-on-logit", "target": "word correct"}
                         if (cal := self.calibration()) is not None else None),
            pages=out_pages,
            warnings=warnings,
            timings_ms={**(extra_timings or {}), "total": round((time.perf_counter() - t0) * 1000, 2)},
        )
        if out_pages:
            result.document = self._analyze_document(result, pages[0])
        return result

    def _analyze_document(self, result: OCRResult, first_page: np.ndarray) -> DocumentAnalysis:
        """Evidence-only fields for every document; classification only when a classifier model is active."""
        from strataocr.document.fields import extract_fields

        classification = None
        if self.classifier is not None and self.cls_ref is not None:
            with self._lock:
                ranked = self.classifier.classify(first_page)
            classification = DocumentClass(label=ranked[0][0], score=ranked[0][1], alternatives=ranked[1:4],
                                           model=self.cls_ref)
        return DocumentAnalysis(classification=classification, fields=extract_fields(result))

    # ------------------------------------------------------------------ internals
    def _failed_page(self, gray: np.ndarray, i: int, code: str, msg: str) -> Page:
        h, w = gray.shape[:2]
        return Page(
            index=i,
            width=w,
            height=h,
            quality=PageQuality(blur_variance=0, contrast=0, skew_degrees=0),
            blocks=[],
            text="",
            warnings=[],
            timings_ms={},
            error=Warning_(code=code, message=msg),
        )

    def page_script(self, texts: list[str]) -> str | None:
        """The page's dominant non-Latin script if it clearly dominates, else "Latin" for a clearly Latin page when
        ``page_latin_min_share`` is set, else None (see ``PipelineConfig.page_script_prior``)."""
        from collections import Counter

        from strataocr.core.unicode import script_histogram

        hist: Counter[str] = Counter()
        for text in texts:
            hist.update(script_histogram(text))
        latin = hist.pop("Latin", 0)
        hist.pop("Unknown", None)
        total = sum(hist.values())
        if total >= self.cfg.page_script_min_letters:
            script, n = hist.most_common(1)[0]
            if n / total >= self.cfg.page_script_min_share:
                return script
        share = self.cfg.page_latin_min_share
        if share is not None and total and latin + total >= self.cfg.page_script_min_letters \
                and latin / (latin + total) >= share:
            return "Latin"
        return None

    def _with_counts(self, cfg: PipelineConfig) -> PipelineConfig:
        """``cfg`` with the name of the active word counts filled in, so options and fingerprints say what is used."""
        if cfg.word_counts != ACTIVE:
            return cfg
        return replace(cfg, word_counts=active_counts(self._artifacts) if cfg.lm_weight is not None else "")

    def _lm(self) -> WordLanguageModel | None:
        weight, name = self.cfg.lm_weight, self.cfg.word_counts
        if weight is None:
            return None
        if not name:
            return WordLanguageModel(weight)
        key = name, weight, self.cfg.lm_letters
        lm = self._count_lms.get(key)
        if lm is None:
            counts = WordCounts(counts_dir(self._artifacts, name))
            lm = self._count_lms[key] = WordLanguageModel(weight, counts, self.cfg.lm_letters)
        return lm

    def _second_look(self, img: np.ndarray, boxes, words: Sequence[int], vertical: Sequence[VerticalLine] = (),
                     upright: Sequence[bool] = ()) -> SecondLook | None:
        """The wider crops for a reading of ``boxes[words[0]]``, ``boxes[words[1]]``, ... ``upright``: which boxes
        were cut upright, when that differs from box to box (``tall_words``)."""
        pad = self.cfg.second_look_pad
        if pad is None or self.cfg.lm_weight is None:
            return None

        turns = {i: line.turn for line in vertical for i in line.indices}
        up_cut = self.cfg.tall_words == "upright"

        def crop(i: int) -> np.ndarray:
            poly = boxes[words[i]].polygon
            if words[i] in turns:
                return crop_turned(img, poly, pad, self.cfg.crop_pad_x, turns[words[i]])
            return crop_word(img, poly, pad, self.cfg.crop_pad_x, upright=upright[words[i]] if upright else up_cut)

        return SecondLook(crop, self.cfg.second_look_max_score)

    def _strip_rows(self, img: np.ndarray, boxes, cancel: threading.Event | None = None) -> WordRows | None:
        """For every word its piece of a strip of neighbouring words, None for a word without neighbours. None when
        there is no strip to read. Call with the model lock held."""
        if self.cfg.strip_words is None or self.cfg.lm_weight is None:
            return None
        rec, polygons, aspect = self.recognizer, [b.polygon for b in boxes], self.cfg.vertical_min_aspect
        sideways = tall_boxes([Box.of(p) for p in polygons], aspect) if aspect is not None else []
        widest = min(rec.max_width, BATCH_WIDTHS[-1]) / rec.height
        strips = plan_strips(polygons, self.cfg.strip_words, widest, sideways)
        if not strips:
            return None
        rows = rec.rows([crop_strip(img, s) for s in strips], min(STRIP_BATCH, self.cfg.rec_batch_size), cancel)
        return word_rows(strips, rows, len(boxes), rec.tok.blank_index, rec.tok.tokens.index(" "))

    def _page_script_prior(self, crops: list[np.ndarray], recs: list,
                           look: Callable[[list[int]], SecondLook | None] = lambda words: None,
                           cancel: threading.Event | None = None,
                           strips: WordRows | None = None) -> list:
        if not self.cfg.page_script_prior or not recs:
            return recs
        from strataocr.core.unicode import script_histogram

        script = self.page_script([r.text for r in recs])
        if script is None:
            return recs
        allowed = frozenset({script, "Latin"})  # {"Latin"} for a Latin page
        redo = [i for i, r in enumerate(recs) if set(script_histogram(r.text)) - allowed]
        if not redo:
            return recs
        again = self.recognizer.recognize([crops[i] for i in redo], batch_size=self.cfg.rec_batch_size,
                                          allowed_scripts=allowed, language_model=self._lm(),
                                          partner=self.partners, second_look=look(redo), cancel=cancel,
                                          extra_rows=None if strips is None else [strips[i] for i in redo])
        out = list(recs)
        for i, r in zip(redo, again, strict=True):
            out[i] = r
        return out

    def _tall_words(self, img: np.ndarray, boxes, crops: list[np.ndarray], recs: list) -> tuple[list, list, list]:
        """Apply ``tall_words`` to word boxes taller than wide. Returns crops, readings and per-word upright flags
        (so later re-reads cut the same orientation). Call with the model lock held."""
        mode = self.cfg.tall_words
        if mode == "upright":  # already cut upright by the caller
            return crops, recs, [turned_by_crop(b.polygon) for b in boxes]
        upright = [False] * len(boxes)
        idx = [i for i, b in enumerate(boxes) if turned_by_crop(b.polygon)] if mode == "best" else []
        if not idx:
            return crops, recs, upright
        crops, recs = list(crops), list(recs)
        alt = [crop_word(img, boxes[i].polygon, self.cfg.crop_pad, self.cfg.crop_pad_x, upright=True) for i in idx]
        again = self.recognizer.recognize(alt, batch_size=self.cfg.rec_batch_size)
        for i, c, r in zip(idx, alt, again, strict=True):
            if r.text.strip() and r.score > recs[i].score:
                crops[i], recs[i], upright[i] = c, r, True
        return crops, recs, upright

    def _vertical(self, img: np.ndarray, boxes, crops: list, recs: list) -> tuple[list, list, list[VerticalLine]]:
        """Find words printed sideways and use their turned readings. Call with the model lock held."""
        if self.cfg.vertical_min_aspect is None:
            return crops, recs, []

        def read(keys: list[tuple[int, int]]) -> list:
            cut = [crop_turned(img, boxes[i].polygon, self.cfg.crop_pad, self.cfg.crop_pad_x, t) for i, t in keys]
            return list(zip(cut, self.recognizer.recognize(cut, batch_size=self.cfg.rec_batch_size), strict=True))

        found = find_vertical([Box.of(b.polygon) for b in boxes], recs, self.cfg.vertical_min_aspect, read)
        crops, recs = list(crops), list(recs)
        for i, (c, r) in found.readings.items():
            crops[i], recs[i] = c, r
        return crops, recs, found.lines

    def _tta(self, img: np.ndarray, boxes, crops: list[np.ndarray], recs: list,
             upright: list[bool] | None = None, cancel: threading.Event | None = None,
             strips: WordRows | None = None) -> tuple[list, list]:
        """Re-read every word at each ``rec_tta_pads`` padding; keep the highest-scoring reading per word (ties keep
        the earlier one, so the default padding wins a tie). Returns the chosen crops with their readings, so the
        page script prior re-reads the same crop that was kept. Call with the model lock held."""
        crops, recs = list(crops), list(recs)
        up = upright or [False] * len(boxes)
        for pad in self.cfg.rec_tta_pads:
            alt = [crop_word(img, b.polygon, pad, self.cfg.crop_pad_x, upright=u)
                   for b, u in zip(boxes, up, strict=True)]
            again = self.recognizer.recognize(alt, batch_size=self.cfg.rec_batch_size, language_model=self._lm(),
                                          partner=self.partners, cancel=cancel, extra_rows=strips)
            for i, r in enumerate(again):
                if r.text.strip() and r.score > recs[i].score:
                    crops[i], recs[i] = alt[i], r
        return crops, recs

    def _detect(self, gray: np.ndarray):
        c = self.cfg
        return self.detector.detect(
            gray, max_side=c.max_side, threshold=c.det_threshold, box_threshold=c.det_box_threshold,
            split_tall=c.det_split_tall,
        )

    def _sample_score(self, img: np.ndarray, boxes) -> tuple[float, int, float]:
        """Read a sample of the words. Returns their mean score, and how many letters the words scored
        ``low_confidence`` or better hold: counted, and weighted by score."""
        sample = orientation_words(boxes, self.cfg.orientation_sample)
        if not sample:
            return 0.0, 0, 0.0
        crops = [crop_word(img, b.polygon, self.cfg.crop_pad, self.cfg.crop_pad_x) for b in sample]
        with self._lock:
            recs = self.recognizer.recognize(crops, batch_size=self.cfg.rec_batch_size)
        nonempty = [r.score for r in recs if r.text.strip()]
        sure = [(sum(script_histogram(r.text).values()), r.score) for r in recs if r.score >= self.cfg.low_confidence]
        return (float(np.mean(nonempty)) * len(nonempty) / len(recs) if nonempty else 0.0,
                sum(n for n, _ in sure), float(sum(n * s for n, s in sure)))

    def _read(self, img: np.ndarray, boxes,
              cancel: threading.Event | None = None) -> tuple[list[np.ndarray], list, WordRows | None]:
        """Cut and read every word: crops, readings and ``_strip_rows`` in the order of ``boxes``."""
        # tall_words="upright": an upright crop equals the default crop for every word that is not tall, so all
        # crops are cut upright at once (no second read).
        up_cut = self.cfg.tall_words == "upright"
        crops = [crop_word(img, b.polygon, self.cfg.crop_pad, self.cfg.crop_pad_x, upright=up_cut) for b in boxes]
        if not crops:
            return [], [], None
        with self._lock:
            strips = self._strip_rows(img, boxes, cancel)
            recs = self.recognizer.recognize(crops, batch_size=self.cfg.rec_batch_size, language_model=self._lm(),
                                             partner=self.partners, cancel=cancel, extra_rows=strips,
                                             second_look=self._second_look(img, boxes, range(len(crops))))
            return crops, recs, strips

    def _likely_upright(self, boxes) -> bool:
        """Whether to read the page before its direction is known. Nearly every page is upright, and its reading then
        also gives the direction sample's score; a page that turns out to be turned is read twice. Not when most
        boxes stand on end."""
        c = self.cfg
        if (not c.detect_orientation or len(boxes) < 3 or c.orientation_candidates != "all" or c.orientation_sample < 1
                or c.word_merge_gap is not None or _standing(boxes) > 0.5 * len(boxes)):
            return False
        return c.tall_words != "upright" or not any(turned_by_crop(b.polygon) for b in
                                                    orientation_words(boxes, c.orientation_sample))

    def _score_from(self, boxes, recs: list) -> tuple[float, float]:
        """The mean score ``_sample_score`` gives an upright page, from the reading of all its words, and how far the
        two may be apart: the crops are the same, the batches are not (see ``READING_NOISE``). The sample is read
        without the language model, so a word that only this model gave a text counts as empty."""
        at = {id(b): r for b, r in zip(boxes, recs, strict=True)}
        read = [at[id(b)] for b in orientation_words(boxes, self.cfg.orientation_sample)]
        total = sum(r.score for r in read if r.seen)
        return total / len(read), max(READING_NOISE, 0.1 * (len(read) - total)) / len(read)

    def _orient(self, gray: np.ndarray, boxes, timings: dict,
                on_page: Callable[[list, int], list] = lambda found, turn: found,
                recs: list | None = None) -> tuple[int, np.ndarray, list]:
        """Choose the clockwise rotation (0/90/180/270) that makes text upright, using our own models only:
        box aspect ratios pick the axis, recognizer confidence on a sample of words picks the direction. Without
        enough confidently read letters in any turned reading the page stays as it is. ``on_page`` leaves out the
        boxes outside the page, given the boxes found after a turn and that turn. ``recs``: the readings of all words,
        when the page has been read already; the sample is then only read where its score is a close call."""
        if not self.cfg.detect_orientation or len(boxes) < 3:
            return 0, gray, boxes
        t = time.perf_counter()
        vertical = _standing(boxes)
        if self.cfg.orientation_candidates == "all":
            candidates = [0, 90, 180, 270]
        else:
            candidates = [90, 270] if vertical > 0.5 * len(boxes) else [0, 180]
        best: tuple[float, int, np.ndarray, list] | None = None
        # letters x score of the words read confidently without a turn; None = not known yet, looked up when a turn wins
        upright_text: float | None = 0.0 if 0 not in candidates else None
        noise = 0.0  # how far the upright score may be from that of the sample read on its own
        if 0 in candidates:
            if recs is not None:
                s0, noise = self._score_from(boxes, recs)
            if recs is None or min(abs(s0 - self.cfg.orientation_accept),
                                   abs(s0 + self.cfg.orientation_margin - 1.0)) < noise:
                noise = 0.0
                s0, _, upright_text = self._sample_score(gray, boxes)
            best = (s0, 0, gray, boxes)
            # A confident upright reading rules out 90/270 (sideways text reads badly), but an upside-down page
            # can still score high at 0 degrees (seen in held-out testing), so 180 is always compared.
            sure = self.cfg.orientation_accept < 1.0 and s0 >= self.cfg.orientation_accept
            candidates = [180] if sure else [k for k in candidates if k != 0]
        for k in candidates:
            # a turn must beat the upright reading clearly; between turns the higher score wins
            need = self.cfg.orientation_margin if best is not None and best[1] == 0 else 0.0
            if best is not None and best[0] + need > 1.0 + 1e-6 + noise:
                continue  # no reading scores more than 1
            img = rotate_page(gray, k)
            with self._lock:
                found = self._detect(img)
            bx = on_page(found, k)
            score, letters, text = self._sample_score(img, bx)
            if best is not None and best[1] == 0 and abs(score - best[0] - need) < noise:
                noise, best = 0.0, (self._sample_score(gray, boxes)[0], 0, gray, boxes)
            if best is not None and score <= best[0] + need:
                continue
            if self.cfg.orientation_min_letters:
                if upright_text is None:
                    upright_text = self._sample_score(gray, boxes)[2]
                if letters < self.cfg.orientation_min_letters or text < upright_text:
                    continue
            best = (score, k, img, bx)
        timings["orientation"] = (time.perf_counter() - t) * 1000
        return (0, gray, boxes) if best is None else best[1:]

    @staticmethod
    def _attach(idx: list[int], joins: list[int], words: list[Word], word_scores: list, wboxes: list[Box],
                cal) -> list[int]:
        """Join the words at positions ``joins`` of a line (word indexes ``idx``) to the word before each: text,
        per-character scores, polygon (on the page) and upright box. Returns the line's remaining word indexes."""
        for n in sorted(joins, reverse=True):
            a, b = words[idx[n - 1]], words[idx[n]]
            ka, kb = idx[n - 1], idx[n]
            na, nb = max(1, len(a.text)), max(1, len(b.text))
            pts = np.asarray([*a.polygon, *b.polygon], np.float32)
            hull = order_clockwise(cv2.boxPoints(cv2.minAreaRect(pts)))
            a.polygon = [(round(float(x), 2), round(float(y), 2)) for x, y in hull]
            parts = a.text + b.text
            a.text = normalize(parts)  # the two halves of one vowel sign can meet at the cut
            a.score = round((a.score * na + b.score * nb) / (na + nb), 4)
            a.detection_score = min(a.detection_score, b.detection_score)
            word_scores[ka] = [*word_scores[ka], *word_scores[kb]]
            if a.text != parts:
                word_scores[ka] = aligned_scores(parts, a.text, word_scores[ka])
            a.min_char_score = round(min(word_scores[ka]), 4) if word_scores[ka] else None
            a.calibrated_confidence = cal(a.score) if cal is not None else None
            wboxes[ka] = wboxes[ka].union(wboxes[kb])
            del idx[n]
        return idx

    @staticmethod
    def _split(idx: list[int], cuts: dict[int, list[tuple[int, float, float]]], words: list[Word],
               word_scores: list[list[float]], wboxes: list[Box], cal: Callable[[float], float] | None,
               to_page: Callable[[np.ndarray], np.ndarray]) -> list[int]:
        """Cut the words at the positions ``cuts`` of a line (word indexes ``idx``) into several
        (``word_spaces.missed_spaces``). Every part gets its own text, per-character scores and box; the parts after
        the first are added to the lists. Returns the line's new word indexes."""
        out: list[int] = []
        for n, k in enumerate(idx):
            out.append(k)
            if n not in cuts:
                continue
            word, scores, box = words[k], word_scores[k], wboxes[k]
            starts = [(0, box.x0), *((i, right) for i, _, right in cuts[n])]
            ends = [*((i, left) for i, left, _ in cuts[n]), (len(word.text), box.x1)]
            for (i, x0), (j, x1) in zip(starts, ends, strict=True):
                text, sc, part = word.text[i:j], scores[i:j], Box(x0, box.y0, x1, box.y1)
                score = round(float(np.mean(sc)), 4)
                new = word.model_copy(update={
                    "text": text, "polygon": _box_poly(part, to_page), "score": score, "script": dominant_script(text),
                    "min_char_score": round(min(sc), 4),
                    "calibrated_confidence": cal(score) if cal is not None else None})
                if i == 0:
                    words[k], word_scores[k], wboxes[k] = new, sc, part
                else:
                    out.append(len(words))
                    words.append(new)
                    word_scores.append(sc)
                    wboxes.append(part)
        return out

    @staticmethod
    def _part_beside(before: list[int], now: list[int], n: int, right: bool) -> int:
        """The word that a mark beside word ``n`` of a line belongs to after ``_attach`` and ``_split``. ``before`` and
        ``now``: the line's word indexes before and after them. A joined word went into one before it; the parts cut
        off a word follow it and have new, higher indexes."""
        n = next(i for i in range(n, -1, -1) if before[i] in now)
        at = now.index(before[n])
        while right and at + 1 < len(now) and now[at + 1] not in before:
            at += 1
        return now[at]

    @staticmethod
    def _add_marks(word: Word, scores: list[float], marks: str, corners: np.ndarray, right: bool = True) -> None:
        """Put ``marks`` found beside ``word`` (``corners``: their box on the page) after or before it. They were not
        read as a part of it, so they take the word's lowest character score and leave the word's own score alone."""
        hull = order_clockwise(cv2.boxPoints(cv2.minAreaRect(np.asarray([*word.polygon, *corners], np.float32))))
        word.polygon = [(round(float(x), 2), round(float(y), 2)) for x, y in hull]
        word.text = word.text + marks if right else marks + word.text
        at = len(scores) if right else 0
        scores[at:at] = [min(scores, default=word.score)] * len(marks)

    def _read_loose_marks(self, img: np.ndarray, ink: np.ndarray, blocks: list[list[int]], groups: list[LineGroup],
                          polygons: dict[int, np.ndarray], texts: list[str], wboxes: list[Box], taken: list[Box],
                          med_h: float, cancel: threading.Event | None) -> dict[int, list[tuple[LooseMark, str]]]:
        """The marks printed beside the words (``loose_marks``) of every line, with their text. ``blocks``: the lines
        (numbers of ``groups``) of each block in reading order; ``polygons``: the words' boxes on ``img``; ``taken``:
        all boxes whose ink was read."""
        assert self.cfg.loose_marks is not None
        parts = free_parts(ink_parts(ink), taken, med_h)
        found = [(li, groups[li].word_indices[m.word], m) for lines in blocks for li in lines
                 for m in find_loose_marks(parts, [wboxes[k] for k in groups[li].word_indices], med_h)]
        crops = [crop_word(img, with_mark(polygons[k], m.box), self.cfg.crop_pad, self.cfg.crop_pad_x, upright=True)
                 for _, k, m in found]
        read: dict[int, str] = {}  # by number in ``found``
        with self._lock:
            tok, readers = self.recognizer.tok, (self.recognizer, *self.partners)
            for idx, log_probs, lens in self.recognizer.log_probs(readers, crops, self.cfg.rec_batch_size, cancel):
                for b, i in enumerate(idx):
                    _, k, m = found[i]
                    read[i] = added_marks([x[: int(lens[b]), b] for x in log_probs], texts[k], m.right, tok,
                                          self.cfg.loose_marks)
        marks: dict[int, dict[int, tuple[LooseMark, str]]] = {}
        for i in only_once({i: (m.box, wboxes[k]) for i, (_, k, m) in enumerate(found) if read[i]}):
            marks.setdefault(found[i][0], {})[i] = found[i][2], read[i]
        for lines in blocks:
            before = ""  # the text since the last quote at the start of a line
            for li in lines:
                here = [texts[k] for k in groups[li].word_indices]
                first = next((i for i, (m, _) in marks.get(li, {}).items() if m.word == 0 and not m.right), None)
                for m, new in marks.get(li, {}).values():
                    here[m.word] = here[m.word] + new if m.right else new + here[m.word]
                line = " ".join(here)
                if first is not None and repeats_quote(before, marks[li][first][1]):
                    del marks[li][first]
                elif line[:1] in tuple(QUOTES):
                    before = line
                    continue
                before += " " + line
        return {li: [of[i] for i in sorted(of)] for li, of in marks.items() if of}

    def _table(self, upright, unit, groups, wboxes, lines, to_page, warnings) -> Table | None:
        """Structure recognition for a layout 'table' block; cell polygons mapped back to the original page."""
        from strataocr.core.errors import ValidationFailed
        from strataocr.tables.structure import STRUCTURE_VERSION, recognize_table

        refs, boxes, texts = [], [], []
        for line, li in zip(lines, unit.lines, strict=True):
            for k, wi in enumerate(groups[li].word_indices):
                b = wboxes[wi]
                refs.append(WordRef(line_id=line.id, word_index=k))
                boxes.append((b.x0, b.y0, b.x1, b.y1))
                texts.append(line.words[k].text)
        fn, version = recognize_table, STRUCTURE_VERSION
        if self.table_model is not None and self.cfg.table_reader != "rules":
            from strataocr.tables.learned import STRUCTURE_VERSION as LEARNED_VERSION

            hybrid = self.cfg.table_reader == "hybrid"
            fn = self.table_model.recognize_hybrid if hybrid else self.table_model.recognize
            version = f"{STRUCTURE_VERSION}+{LEARNED_VERSION}" if hybrid else LEARNED_VERSION
        try:
            with self._lock:
                st = fn(upright, (unit.box.x0, unit.box.y0, unit.box.x1, unit.box.y1), boxes, texts)
        except ValidationFailed as exc:
            warnings.append(Warning_(code="table_structure_failed", message=exc.message))
            return None
        cells = [
            TableCell(row=c.row, col=c.col, row_span=c.row_span, col_span=c.col_span, text=c.text,
                      polygon=_box_poly(Box(*c.box), to_page), words=[refs[i] for i in c.word_indices])
            for c in st.cells
        ]
        return Table(structure_version=version, n_rows=st.n_rows, n_cols=st.n_cols, ruled=st.ruled,
                     csv_valid=st.csv_valid, cells=cells, warnings=st.warnings)

    def _process_page(self, gray: np.ndarray, index: int, cancel: threading.Event | None) -> Page:
        timings: dict[str, float] = {}
        warnings: list[Warning_] = []
        h, w = gray.shape[:2]
        blur, contrast = _quality(gray)
        if blur < 50:
            warnings.append(Warning_(code="blurry_page", message=f"low sharpness (laplacian variance {blur:.1f})"))
        if contrast < 0.08:
            warnings.append(Warning_(code="low_contrast", message=f"low contrast ({contrast:.3f})"))
        dark: list[Box] = []
        if self.cfg.dark_ground_area is not None:  # before the rules for the page's edges: they leave dark areas out
            t = time.perf_counter()
            gray, dark = light_text_as_dark(gray, self.cfg.dark_ground_area)
            timings["dark_ground"] = (time.perf_counter() - t) * 1000
            if dark:
                warnings.append(Warning_(code="dark_areas_inverted", message=f"{len(dark)} dark area(s) with light "
                                         "text were inverted to read them"))
        inv: np.ndarray | None = None
        level = gray
        outside: dict[int, int] = {}  # marks left out, by the turn of the detection they were found in

        def on_page(marks: list, turn: int) -> list:
            kept = _on_page(gray, marks, self.cfg, turn, inv, (level.shape[1], level.shape[0]))
            outside[turn] = len(marks) - len(kept)
            return kept

        t = time.perf_counter()
        with self._lock:
            found = self._detect(gray)
        boxes = on_page(found, 0)
        timings["detect"] = (time.perf_counter() - t) * 1000
        # Deskew before orientation: the estimate is orientation-independent (pipeline/deskew.py), and a page skewed
        # by 15 degrees otherwise misleads the 0/90/180/270 choice.
        skew = estimate_skew([b.polygon for b in boxes], self.cfg.deskew_max_degrees) or 0.0
        rotation = 0.0
        if abs(skew) >= self.cfg.deskew_min_degrees:
            level, inv = rotate_expanded(gray, skew)
            t = time.perf_counter()
            with self._lock:
                found = self._detect(level)
            boxes = on_page(found, 0)
            timings["detect_deskewed"] = (time.perf_counter() - t) * 1000
            rotation = skew
        if cancel is not None and cancel.is_set():
            raise Cancelled("job cancelled")
        t = time.perf_counter()
        ahead = self._read(level, boxes, cancel) if self._likely_upright(boxes) else None
        timings["recognize"] = (time.perf_counter() - t) * 1000
        orient, upright, boxes = self._orient(level, boxes, timings, on_page, ahead[1] if ahead else None)
        if outside[orient]:
            warnings.append(Warning_(code="outside_page_ignored", message=f"{outside[orient]} mark(s) on the scan "
                                     "background, a dark area at the page edge or a facing page ignored"))
        if orient:
            warnings.append(Warning_(code="page_rotated", message=f"page rotated {orient} degrees clockwise to read"))
        lh, lw = level.shape[:2]

        def to_page(pts: np.ndarray) -> np.ndarray:
            """Upright (deskewed, then turned) frame -> original page pixels, clipped to the page."""
            p = unrotate_points(pts, orient, lw, lh)
            if inv is not None:
                p = cv2.transform(p.reshape(-1, 1, 2), inv).reshape(-1, 2)
                p = np.clip(p, [0.0, 0.0], [float(w), float(h)])
            return p

        work = upright
        if cancel is not None and cancel.is_set():
            raise Cancelled("job cancelled")

        if self.cfg.word_merge_gap is not None:
            boxes = merge_word_fragments(boxes, self.cfg.word_merge_gap)
        t = time.perf_counter()
        crops, recs, strips = ahead if ahead and not orient else self._read(work, boxes, cancel)
        with self._lock:
            crops, recs, up_flags = self._tall_words(work, boxes, crops, recs) if crops else (crops, recs, [])
            if crops and self.cfg.rec_tta_pads:
                crops, recs = self._tta(work, boxes, crops, recs, up_flags, cancel, strips)
            crops, recs, vertical = self._vertical(work, boxes, crops, recs) if crops else (crops, recs, [])
            look = partial(self._second_look, work, boxes, vertical=vertical, upright=up_flags)
            if strips is not None:  # a strip shows a sideways word the wrong way round
                sideways = {i for line in vertical for i in line.indices}
                strips = [None if i in sideways else row for i, row in enumerate(strips)]
            recs = self._page_script_prior(crops, recs, look, cancel, strips)
        timings["recognize"] += (time.perf_counter() - t) * 1000

        cal = self.calibration()
        words: list[Word] = []
        word_scores: list[list[float]] = []  # per code point of each word's text (raw, uncalibrated)
        upright_boxes: list[Box] = []
        word_of: dict[int, int] = {}  # detector box -> word
        noise = (noise_words([(r.text, r.score) for r in recs], self.cfg.noise_script_score,
                             self.cfg.page_script_min_letters) if self.cfg.noise_script_score is not None else set())
        if noise:
            warnings.append(Warning_(code="noise_words_dropped", message=f"{len(noise)} low-scoring word(s) in a "
                                     "script the page is not written in were dropped (ornaments or borders)"))
        for bi, (b, r) in enumerate(zip(boxes, recs, strict=True)):
            if bi in noise:
                continue
            if not r.text.strip():
                continue  # detector fired but recognizer emitted nothing: drop rather than invent text
            word_of[bi] = len(words)
            upright_boxes.append(Box.of(b.polygon))  # reading order and layout work in the deskewed upright frame
            poly = to_page(b.polygon)
            cs = word_char_scores(r.text, r.char_scores, r.score)
            word_scores.append(cs)
            words.append(
                Word(
                    polygon=[(round(float(x), 2), round(float(y), 2)) for x, y in order_clockwise(poly)],
                    text=r.text.strip(),
                    score=round(r.score, 4),
                    detection_score=round(b.score, 4),
                    script=dominant_script(r.text),
                    min_char_score=round(min(cs), 4) if cs else None,
                    calibrated_confidence=cal(r.score) if cal is not None else None,
                )
            )

        t = time.perf_counter()
        wboxes = upright_boxes  # reading order is computed in the upright frame
        # Vertical lines stay out of the horizontal reading order: a tall margin word would join every line beside it.
        turned = [([word_of[i] for i in v.indices if i in word_of], v.turn) for v in vertical]
        turned = [(ids, turn) for ids, turn in turned if ids]
        sideways = {k for ids, _ in turned for k in ids}
        flat = [k for k in range(len(wboxes)) if k not in sideways]
        if self.cfg.drawn_rule_height is not None:
            rules = drawn_rules([wboxes[k] for k in flat], [words[k].text for k in flat], self.cfg.drawn_rule_height)
            flat = [k for n, k in enumerate(flat) if n not in rules]
            if rules:
                warnings.append(Warning_(code="drawn_rules_dropped", message=f"{len(rules)} tall mark(s) without a "
                                         "letter or digit were dropped (lines of a frame or between columns)"))
        side = side_columns(dark, w, h, orient)
        column = [area_of(wd.polygon, side) for wd in words]
        in_row = wboxes  # what the rules for rows, columns and blocks see; the output has the words' own boxes
        if self.cfg.row_box_height is not None:
            in_row = [Box(b.x0, b.cy - 0.5 * self.cfg.row_box_height * b.h,
                          b.x1, b.cy + 0.5 * self.cfg.row_box_height * b.h) for b in wboxes]
        groups: list[LineGroup] = []
        for n in (None, *range(len(side))):  # a line never runs from a dark side column into the text beside it
            ids = [k for k in flat if column[k] == n]
            groups += [LineGroup([ids[k] for k in g.word_indices], g.box)
                       for g in group_lines([in_row[k] for k in ids], tall=self.cfg.row_tall_words)]
        med_h = float(np.median([wboxes[k].h for k in flat])) if flat else 1.0
        row_h = float(np.median([in_row[k].h for k in flat])) if flat else 1.0
        if self.cfg.row_tall_words is not None:
            in_row = row_boxes(groups, in_row, self.cfg.row_tall_words)
        ink: np.ndarray | None = None  # made when it is needed first
        regions = None
        if self.layout is not None and self.cfg.use_layout:
            with self._lock:
                regions = [(rg.category, rg.score, Box(*rg.box))
                           for rg in self.layout.predict(upright, min_area_px=self.cfg.layout_min_area)]
            if self.cfg.region_merge_overlap is not None:
                regions = merge_overlapping_regions(regions, self.cfg.region_merge_overlap,
                                                    MERGE_TYPES[self.cfg.region_merge_types])
        if self.cfg.row_hole_white is not None and len(groups) > 1:
            ink = ink_mask(work, med_h)
            joined = line_regions([g.box for g in groups if g.box is not None], regions)
            in_text = [ri is None or (regions is not None and regions[ri][0] in COLUMN_SPLIT_TYPES) for ri in joined]
            groups = join_over_holes(groups, in_row, ink, self.cfg.row_hole_white, in_text)
        if self.cfg.gutter_split:
            # Only lines in a paragraph region (or in none) may be split at a gutter: lists, tables and forms are
            # read row by row (ADR-0030).
            joined = line_regions([g.box for g in groups if g.box is not None], regions)
            eligible = [ri is None or (regions is not None and regions[ri][0] in COLUMN_SPLIT_TYPES) for ri in joined]
            groups = split_at_gutters(groups, in_row, eligible=eligible)
            joined = line_regions([g.box for g in groups if g.box is not None], regions)
            eligible = [ri is None or (regions is not None and regions[ri][0] in COLUMN_SPLIT_TYPES) for ri in joined]
            groups = split_at_known_gutters(groups, in_row, short_side=self.cfg.gutter_short_side, eligible=eligible)
        if self.cfg.min_line_score is not None:
            groups, dropped = drop_noise_lines(groups, [wd.score for wd in words], self.cfg.min_line_score)
            if dropped:
                warnings.append(Warning_(code="noise_lines_dropped", message=f"{dropped} line(s) with a mean score "
                                         f"below {self.cfg.min_line_score} were dropped (drawings, borders or stains)"))
        if self.cfg.edge_mark_score is not None:
            groups, trimmed = trim_edge_marks(groups, in_row, [wd.text for wd in words], [wd.score for wd in words],
                                              self.cfg.edge_mark_score)
            if trimmed:
                warnings.append(Warning_(code="edge_marks_dropped", message=f"{trimmed} mark(s) without a letter or "
                                         f"digit and scored below {self.cfg.edge_mark_score} were dropped at line "
                                         "ends"))
        if self.cfg.stray_mark_score is not None:
            joined = line_regions([g.box for g in groups if g.box is not None], regions)
            tables = [ri is not None and regions is not None and regions[ri][0] == "table" for ri in joined]
            groups, strays = drop_stray_marks(groups, in_row, [wd.text for wd in words], [wd.score for wd in words],
                                              self.cfg.stray_mark_score, tables)
            if strays:
                warnings.append(Warning_(code="stray_marks_dropped", message=f"{strays} mark(s) standing alone or "
                                         f"scored below {self.cfg.stray_mark_score} were dropped (borders, ornaments "
                                         "or dirt)"))
        lboxes = [g.box for g in groups if g.box is not None]
        if self.cfg.region_merge_line_share is not None:
            regions = merge_regions_sharing_lines(lboxes, regions, self.cfg.region_merge_line_share,
                                                  MERGE_TYPES[self.cfg.region_merge_types])
        units = assemble_blocks(lboxes, row_h, with_columns(regions, groups, column),
                                column_order=self.cfg.region_column_order,
                                col_gap=self.cfg.column_gap, topo=self.cfg.topological_order,
                                row_merge_width=self.cfg.row_merge_width)
        loose: dict[int, list[tuple[LooseMark, str]]] = {}
        if self.cfg.loose_marks is not None and flat:
            if ink is None:
                ink = ink_mask(work, med_h)
            loose = self._read_loose_marks(
                work, ink, [unit.lines for unit in units if unit.type != "table"], groups,
                {k: np.asarray(boxes[bi].polygon) for bi, k in word_of.items()}, [wd.text for wd in words], wboxes,
                [wboxes[k] for k in (*(k for g in groups for k in g.word_indices), *sideways)], med_h, cancel)
            if loose:
                warnings.append(Warning_(code="loose_marks_added", message=f"punctuation outside every word box was "
                                         f"added in {sum(map(len, loose.values()))} place(s)"))
        line_turn: dict[int, int] = {}
        for ws_idx, turn in turned:  # one block per vertical line, after the page's other text
            vbox = wboxes[ws_idx[0]]
            for k in ws_idx[1:]:
                vbox = vbox.union(wboxes[k])
            line_turn[len(groups)] = turn
            units.append(Unit("text", None, vbox, [len(groups)]))
            groups.append(LineGroup(ws_idx, vbox))
        blocks: list[Block] = []
        line_counter = 0
        low_conf = 0
        lm = self._lm()
        for bi, unit in enumerate(units):
            lines: list[Line] = []
            line_boxes: list[Box] = []
            bbox = unit.box
            for li in unit.lines:
                g = groups[li]
                if in_row is not wboxes:  # the line is as high as its words again
                    for k in g.word_indices:
                        g.box = wboxes[k] if g.box is None else g.box.union(wboxes[k])
                        bbox = bbox.union(wboxes[k])
                as_read = list(g.word_indices)
                ws = [words[k] for k in g.word_indices]
                if self.cfg.mark_cleanup:
                    line_script = dominant_script(" ".join(wd.text for wd in ws))
                    for k, wd in zip(g.word_indices, ws, strict=True):
                        fixed, word_scores[k] = clean_word(wd.text, word_scores[k], line_script)
                        if fixed != wd.text:
                            wd.text, wd.script = fixed, dominant_script(fixed)
                if (self.cfg.join_cut_words is not None and lm is not None and unit.type != "table"
                        and li not in line_turn):
                    bx = [wboxes[k] for k in g.word_indices]
                    tall = float(np.median([b.h for b in bx])) or 1.0
                    gaps = [0.0, *((b.x0 - a.x1) / tall for a, b in zip(bx, bx[1:], strict=False))]
                    joins = cut_words([wd.text for wd in ws], gaps, dominant_script(" ".join(wd.text for wd in ws)),
                                      lm.join_gain, self.cfg.join_cut_words)
                    if joins:
                        g.word_indices = self._attach(g.word_indices, joins, words, word_scores, wboxes, cal)
                        ws = [words[k] for k in g.word_indices]
                if (self.cfg.word_spaces is not None and lm is not None and lm.counts is not None
                        and unit.type != "table" and li not in line_turn):
                    if ink is None:
                        ink = ink_mask(work, med_h)
                    line = ([wboxes[k] for k in g.word_indices], [wd.text for wd in ws],
                            dominant_script(" ".join(wd.text for wd in ws)), lm.join_gain)
                    missed = missed_spaces(ink, *line, self.cfg.word_spaces)
                    joins = false_spaces(ink, *line)
                    if missed:
                        g.word_indices = self._split(g.word_indices, missed, words, word_scores, wboxes, cal, to_page)
                    if joins:
                        g.word_indices = self._attach(g.word_indices, joins, words, word_scores, wboxes, cal)
                    ws = [words[k] for k in g.word_indices]
                for m, new in loose.get(li, ()):
                    k = self._part_beside(as_read, g.word_indices, m.word, m.right)
                    self._add_marks(words[k], word_scores[k], new, np.asarray(_box_poly(m.box, to_page)), m.right)
                    wboxes[k] = wboxes[k].union(m.box)
                    g.box = m.box if g.box is None else g.box.union(m.box)
                if self.cfg.attach_dandas:
                    joins = danda_attachments([wd.text for wd in ws], dominant_script(" ".join(wd.text for wd in ws)))
                    if joins:
                        g.word_indices = self._attach(g.word_indices, joins, words, word_scores, wboxes, cal)
                        ws = [words[k] for k in g.word_indices]
                line_script = dominant_script(" ".join(wd.text for wd in ws))
                if (self.cfg.danda_strokes and unit.type != "table" and li not in line_turn
                        and line_script in DANDA_SCRIPTS):
                    if ink is None:
                        ink = ink_mask(work, med_h)
                    for n, danda, stroke in find_dandas(ink, [wboxes[k] for k in g.word_indices],
                                                        [wd.text for wd in ws], line_script, med_h):
                        k = g.word_indices[n]
                        self._add_marks(words[k], word_scores[k], danda, np.asarray(_box_poly(stroke, to_page)))
                        wboxes[k] = wboxes[k].union(stroke)
                        g.box = stroke if g.box is None else g.box.union(stroke)
                text = " ".join(wd.text for wd in ws)
                cp_scores: list[float | None] = []
                for n, k in enumerate(g.word_indices):
                    cp_scores += ([None] if n else []) + list(word_scores[k])
                min_tok, spans = low_confidence_spans(text, cp_scores, self.cfg.low_confidence)
                score = float(np.mean([wd.score for wd in ws]))
                script = dominant_script(text)
                low = score < self.cfg.low_confidence or any(wd.score < self.cfg.low_confidence for wd in ws)
                low_conf += int(low)
                lb = g.box
                assert lb is not None
                line_boxes.append(lb)
                lines.append(
                    Line(
                        id=f"p{index}-l{line_counter}",
                        reading_order=line_counter,
                        text=text,
                        words=ws,
                        polygon=_box_poly(lb, to_page),
                        script=script,
                        rotation=line_turn.get(li, 0),
                        script_score=script_share(text),
                        language_hints=SCRIPT_LANGUAGES.get(script or "", []),
                        score=round(score, 4),
                        low_confidence=low,
                        min_token_score=min_tok,
                        calibrated_confidence=(round(float(np.mean([wd.calibrated_confidence for wd in ws])), 4)
                                               if cal is not None and ws else None),
                        low_confidence_spans=[ScoreSpan(start=s, end=e, score=v) for s, e, v in spans],
                    )
                )
                line_counter += 1
            if self.cfg.join_line_ends is not None and lm is not None and unit.type in RUNNING_TEXT:
                for n, whole in line_end_words([[wd.text for wd in ln.words] for ln in lines], line_boxes, lm.join_gain,
                                               self.cfg.join_line_ends).items():
                    lines[n].whole_word = whole
            table = None
            if unit.type == "table" and unit.lines:
                table = self._table(upright, unit, groups, wboxes, lines, to_page, warnings)
            blocks.append(
                Block(
                    id=f"p{index}-b{bi}",
                    table=table,
                    type="text" if unit.type == SIDE_COLUMN else unit.type,
                    layout_score=unit.score,
                    reading_order=bi,
                    lines=lines,
                    polygon=_box_poly(bbox, to_page),
                )
            )
        for wd in words:  # the tilted box around the parts of a joined word can leave the page
            wd.polygon = [(min(max(x, 0.0), float(w)), min(max(y, 0.0), float(h))) for x, y in wd.polygon]
        timings["layout"] = (time.perf_counter() - t) * 1000
        if low_conf:
            warnings.append(
                Warning_(
                    code="low_confidence_lines",
                    message=f"{low_conf} line(s) below review threshold {self.cfg.low_confidence}",
                )
            )
        if not line_counter:  # nothing was found, or everything found was dropped as noise
            warnings.append(Warning_(code="no_text_detected", message="no text was detected on this page"))
        text = "\n\n".join(b.text for b in blocks if b.lines)
        return Page(
            index=index,
            width=w,
            height=h,
            rotation_applied=round(orient + rotation, 3),
            quality=PageQuality(blur_variance=round(blur, 2), contrast=round(contrast, 4), skew_degrees=round(skew, 3)),
            blocks=blocks,
            text=text,
            warnings=warnings,
            timings_ms={k: round(v, 2) for k, v in timings.items()},
        )
