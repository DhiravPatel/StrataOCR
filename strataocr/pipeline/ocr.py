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
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from strataocr.core.errors import Cancelled, ModelUnavailable, StrataError, TimeoutExceeded
from strataocr.core.unicode import SCRIPT_LANGUAGES, dominant_script, script_share
from strataocr.detection.geometry import order_clockwise
from strataocr.detection.inference import PREPROCESSING_VERSION as DET_PRE
from strataocr.detection.inference import Detector
from strataocr.pipeline.cleanup import clean_word, danda_attachments, noise_words
from strataocr.pipeline.confidence import low_confidence_spans, word_char_scores
from strataocr.pipeline.deskew import estimate_skew, rotate_expanded
from strataocr.pipeline.pdf_text_check import check_text_layer
from strataocr.pipeline.reading_order import (
    COLUMN_SPLIT_TYPES,
    MERGE_TYPES,
    Box,
    LineGroup,
    Unit,
    assemble_blocks,
    group_lines,
    line_regions,
    merge_overlapping_regions,
    merge_regions_sharing_lines,
    split_at_gutters,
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
    WordRef,
)
from strataocr.pipeline.vertical import VerticalLine, find_vertical
from strataocr.pipeline.word_merge import merge_word_fragments
from strataocr.preprocessing.input import InputLimits, decode_document_with_text, sniff_mime
from strataocr.preprocessing.pdf_text import PageText
from strataocr.recognition.inference import PREPROCESSING_VERSION as REC_PRE
from strataocr.recognition.inference import Recognizer
from strataocr.recognition.language_model import WordLanguageModel

REC_FAMILY = "strataocr-recognition-ctc"
DET_FAMILY = "strataocr-detection-seg"
PARTNER_FAMILY = "strataocr-recognition-partner"  # optional second recognizer (ADR-0041)
LAYOUT_FAMILY = "strataocr-layout-seg"
CLS_FAMILY = "strataocr-doc-classifier"
TABLE_FAMILY = "strataocr-table-split"
PIPELINE_VERSION = f"pipeline-v1/{DET_PRE}/{REC_PRE}"


@dataclass
class PipelineConfig:
    max_side: int = 1280
    det_threshold: float = 0.3
    det_box_threshold: float = 0.5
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
    orientation_sample: int = 24
    orientation_candidates: str = "all"  # "all" = score 0/90/180/270; "axis" = box-aspect vote first
    # Early accept: if the upright reading scores >= this, only 180 is still checked (90/270 skipped). Chosen on
    # validation (max 0-degree score of a rotated page 0.737). Skipping 180 as well failed 1/84 held-out trials.
    orientation_accept: float = 0.80
    # A page is turned only when the turned reading scores at least this much above the upright one: near-ties are
    # noise (a 1689 page read 0.4814 upright and 0.4816 upside down with rec-v18-real2). On real validation the upright
    # page beat the upside-down one by >= 0.05 (ADR-0043).
    orientation_margin: float = 0.02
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
    # Let an active partner recognizer (ADR-0041) read every word too. Needs lm_weight; no effect without a partner.
    use_partner: bool = True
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
    # Join same-line detector boxes closer than this x their height before recognition: fragments of one word
    # (ADR-0006 amendment 2). None = off: rejected on real validation (gaps inside letterpress words overlap the
    # spaces between words).
    word_merge_gap: float | None = None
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
        if default is None or isinstance(default, float):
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
    if cfg.region_merge_types not in MERGE_TYPES:
        raise ValueError(f"region_merge_types must be one of {', '.join(sorted(MERGE_TYPES))}")


class OCRPipeline:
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
    ):
        _check_config(config or PipelineConfig())
        self.table_model = table_model
        self.table_ref = _model_ref(table_model.provenance, table_status) if table_model is not None else None
        self.classifier = classifier
        self.cls_ref = _model_ref(classifier.provenance, classifier_status) if classifier is not None else None
        self.detector = detector
        self.layout = layout
        self.layout_ref = _model_ref(layout.provenance, layout_status) if layout is not None else None
        self.recognizer = recognizer
        if partner is not None:
            recognizer.check_partner(partner)
        self._partner = partner
        self._partner_ref = _model_ref(partner.provenance, partner_status) if partner is not None else None
        self.cfg = config or PipelineConfig()
        self.det_ref = _model_ref(detector.provenance, det_status)
        self.rec_ref = _model_ref(recognizer.provenance, rec_status)
        self.rec_dir = rec_dir
        self._cal_cache: tuple[str, Any] | None = None
        self.real_eval = bool(
            rec_dir and det_dir and _has_real_heldout_eval(rec_dir) and _has_real_heldout_eval(det_dir)
        )
        self._lock = threading.Lock()  # models are not re-entrant across threads on all backends

    @property
    def partner(self) -> Recognizer | None:
        """The second recognizer, when there is one and the settings use it."""
        return self._partner if self.cfg.use_partner and self.cfg.lm_weight is not None else None

    @property
    def partner_ref(self):
        return self._partner_ref if self.partner is not None else None

    def calibration(self):
        """The word calibration fitted on exactly this detector, recognizer and configuration, or None (ADR-0029)."""
        from strataocr.pipeline.calibration import config_fingerprint, load_calibration

        fp = config_fingerprint(self.cfg)
        if self._cal_cache is None or self._cal_cache[0] != fp:
            cal = load_calibration(self.rec_dir, self.det_ref.checkpoint_sha256, self.rec_ref.checkpoint_sha256, fp,
                                   self.partner_ref.checkpoint_sha256 if self.partner_ref else None)
            self._cal_cache = (fp, cal)
        return self._cal_cache[1]

    def with_config(self, config: PipelineConfig) -> OCRPipeline:
        """The same loaded models with other settings (a profile): no second copy of any model; calls on both
        pipelines share one model lock."""
        _check_config(config)
        other = copy.copy(self)
        other.cfg = config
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
        partner_ref: str | None = None,
        config: PipelineConfig | None = None,
    ) -> OCRPipeline:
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

        rec_dir, rec_status = resolve(recognizer_ref, REC_FAMILY)
        det_dir, det_status = resolve(detector_ref, DET_FAMILY)
        partner, partner_status = None, "unregistered"
        if (config is None or (config.use_partner and config.lm_weight is not None)) and (
                partner_ref or reg.active(PARTNER_FAMILY) is not None):
            partner_dir, partner_status = resolve(partner_ref, PARTNER_FAMILY)  # optional model
            partner = Recognizer.from_artifact(partner_dir, device)
        layout, layout_status = None, "unregistered"
        if (config is None or config.use_layout) and (layout_ref or reg.active(LAYOUT_FAMILY) is not None):
            from strataocr.layout.inference import LayoutModel

            lay_dir, layout_status = resolve(layout_ref, LAYOUT_FAMILY)  # optional model: absent = geometric only
            layout = LayoutModel.from_artifact(lay_dir, device)
        classifier, cls_status = None, "unregistered"
        if reg.active(CLS_FAMILY) is not None:
            from strataocr.document.classifier import DocClassifier

            cls_dir, cls_status = resolve(None, CLS_FAMILY)
            classifier = DocClassifier.from_artifact(cls_dir, device)
        table_model, table_status = None, "unregistered"
        if (config is None or config.table_reader != "rules") and (table_ref or reg.active(TABLE_FAMILY) is not None):
            from strataocr.tables.learned import TableStructureModel

            tab_dir, table_status = resolve(table_ref, TABLE_FAMILY)  # optional model: absent = rule-based reader
            table_model = TableStructureModel.from_artifact(tab_dir, device)
        return cls(
            Detector.from_artifact(det_dir, device),
            Recognizer.from_artifact(rec_dir, device),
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
            partner=partner,
            partner_status=partner_status,
        )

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
        refs = (self.det_ref, self.rec_ref, self.partner_ref, self.layout_ref, self.cls_ref, self.table_ref)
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
        result = OCRResult(
            request_id=request_id or uuid.uuid4().hex,
            document_id=document_id,
            created_at=datetime.now(UTC),
            source=source,
            models={
                "detector": self.det_ref,
                "recognizer": self.rec_ref,
                **({"recognizer_partner": self.partner_ref} if self.partner_ref else {}),
                **({"layout": self.layout_ref} if self.layout_ref else {}),
                **({"classifier": self.cls_ref} if self.cls_ref else {}),
                **({"table": self.table_ref} if self.table_ref else {}),
            },
            preprocessing_version=PIPELINE_VERSION,
            profile=self.cfg.profile,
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

    def _lm(self) -> WordLanguageModel | None:
        return None if self.cfg.lm_weight is None else WordLanguageModel(self.cfg.lm_weight)

    def _page_script_prior(self, crops: list[np.ndarray], recs: list) -> list:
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
                                          partner=self.partner)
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
             upright: list[bool] | None = None) -> tuple[list, list]:
        """Re-read every word at each ``rec_tta_pads`` padding; keep the highest-scoring reading per word (ties keep
        the earlier one, so the default padding wins a tie). Returns the chosen crops with their readings, so the
        page script prior re-reads the same crop that was kept. Call with the model lock held."""
        crops, recs = list(crops), list(recs)
        up = upright or [False] * len(boxes)
        for pad in self.cfg.rec_tta_pads:
            alt = [crop_word(img, b.polygon, pad, self.cfg.crop_pad_x, upright=u)
                   for b, u in zip(boxes, up, strict=True)]
            again = self.recognizer.recognize(alt, batch_size=self.cfg.rec_batch_size, language_model=self._lm(),
                                          partner=self.partner)
            for i, r in enumerate(again):
                if r.text.strip() and r.score > recs[i].score:
                    crops[i], recs[i] = alt[i], r
        return crops, recs

    def _detect(self, gray: np.ndarray):
        c = self.cfg
        return self.detector.detect(
            gray, max_side=c.max_side, threshold=c.det_threshold, box_threshold=c.det_box_threshold
        )

    def _sample_score(self, img: np.ndarray, boxes) -> float:
        sample = sorted(boxes, key=lambda b: -float(np.ptp(b.polygon[:, 0]) * np.ptp(b.polygon[:, 1])))
        sample = sample[: self.cfg.orientation_sample]
        if not sample:
            return 0.0
        crops = [crop_word(img, b.polygon, self.cfg.crop_pad, self.cfg.crop_pad_x) for b in sample]
        with self._lock:
            recs = self.recognizer.recognize(crops, batch_size=self.cfg.rec_batch_size)
        nonempty = [r.score for r in recs if r.text.strip()]
        return float(np.mean(nonempty)) * len(nonempty) / len(recs) if nonempty else 0.0

    def _orient(self, gray: np.ndarray, boxes, timings: dict) -> tuple[int, np.ndarray, list]:
        """Choose the clockwise rotation (0/90/180/270) that makes text upright, using our own models only:
        box aspect ratios pick the axis, recognizer confidence on a sample of words picks the direction."""
        if not self.cfg.detect_orientation or len(boxes) < 3:
            return 0, gray, boxes
        t = time.perf_counter()
        vertical = sum(
            1 for b in boxes if np.ptp(b.polygon[:, 1]) > 1.5 * np.ptp(b.polygon[:, 0])
        )
        if self.cfg.orientation_candidates == "all":
            candidates = [0, 90, 180, 270]
        else:
            candidates = [90, 270] if vertical > 0.5 * len(boxes) else [0, 180]
        best: tuple[float, int, np.ndarray, list] | None = None
        if 0 in candidates and self.cfg.orientation_accept < 1.0:
            s0 = self._sample_score(gray, boxes)
            best = (s0, 0, gray, boxes)
            # A confident upright reading rules out 90/270 (sideways text reads badly), but an upside-down page
            # can still score high at 0 degrees (seen in held-out testing), so 180 is always compared.
            candidates = [180] if s0 >= self.cfg.orientation_accept else [k for k in candidates if k != 0]
        for k in candidates:
            img = rotate_page(gray, k)
            if k == 0:
                bx = boxes
            else:
                with self._lock:
                    bx = self._detect(img)
            score = self._sample_score(img, bx)
            # a turn must beat the upright reading clearly; between turns the higher score wins
            need = self.cfg.orientation_margin if best is not None and best[1] == 0 else 0.0
            if best is None or score > best[0] + need:
                best = (score, k, img, bx)
        timings["orientation"] = (time.perf_counter() - t) * 1000
        assert best is not None
        return best[1], best[2], best[3]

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
            a.text = a.text + b.text
            a.score = round((a.score * na + b.score * nb) / (na + nb), 4)
            a.detection_score = min(a.detection_score, b.detection_score)
            word_scores[ka] = [*word_scores[ka], *word_scores[kb]]
            a.min_char_score = round(min(word_scores[ka]), 4) if word_scores[ka] else None
            a.calibrated_confidence = cal(a.score) if cal is not None else None
            wboxes[ka] = wboxes[ka].union(wboxes[kb])
            del idx[n]
        return idx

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
        t = time.perf_counter()
        with self._lock:
            boxes = self._detect(gray)
        timings["detect"] = (time.perf_counter() - t) * 1000
        # Deskew before orientation: the estimate is orientation-independent (pipeline/deskew.py), and a page skewed
        # by 15 degrees otherwise misleads the 0/90/180/270 choice.
        skew = estimate_skew([b.polygon for b in boxes], self.cfg.deskew_max_degrees) or 0.0
        rotation = 0.0
        inv = None
        level = gray
        if abs(skew) >= self.cfg.deskew_min_degrees:
            level, inv = rotate_expanded(gray, skew)
            t = time.perf_counter()
            with self._lock:
                boxes = self._detect(level)
            timings["detect_deskewed"] = (time.perf_counter() - t) * 1000
            rotation = skew
        orient, upright, boxes = self._orient(level, boxes, timings)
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
        # tall_words="upright": an upright crop equals the default crop for every word that is not tall, so all
        # crops are cut upright at once (no second read).
        up_cut = self.cfg.tall_words == "upright"
        crops = [crop_word(work, b.polygon, self.cfg.crop_pad, self.cfg.crop_pad_x, upright=up_cut) for b in boxes]
        with self._lock:
            recs = self.recognizer.recognize(crops, batch_size=self.cfg.rec_batch_size,
                                             language_model=self._lm(),
                                          partner=self.partner) if crops else []
            crops, recs, up_flags = self._tall_words(work, boxes, crops, recs) if crops else (crops, recs, [])
            if crops and self.cfg.rec_tta_pads:
                crops, recs = self._tta(work, boxes, crops, recs, up_flags)
            crops, recs, vertical = self._vertical(work, boxes, crops, recs) if crops else (crops, recs, [])
            recs = self._page_script_prior(crops, recs)
        timings["recognize"] = (time.perf_counter() - t) * 1000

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
        groups = [LineGroup([flat[k] for k in g.word_indices], g.box) for g in group_lines([wboxes[k] for k in flat])]
        med_h = float(np.median([wboxes[k].h for k in flat])) if flat else 1.0
        regions = None
        if self.layout is not None and self.cfg.use_layout:
            with self._lock:
                regions = [(rg.category, rg.score, Box(*rg.box))
                           for rg in self.layout.predict(upright, min_area_px=self.cfg.layout_min_area)]
            if self.cfg.region_merge_overlap is not None:
                regions = merge_overlapping_regions(regions, self.cfg.region_merge_overlap,
                                                    MERGE_TYPES[self.cfg.region_merge_types])
        if self.cfg.gutter_split:
            # Only lines in a paragraph region (or in none) may be split at a gutter: lists, tables and forms are
            # read row by row (ADR-0030).
            joined = line_regions([g.box for g in groups if g.box is not None], regions)
            eligible = [ri is None or (regions is not None and regions[ri][0] in COLUMN_SPLIT_TYPES) for ri in joined]
            groups = split_at_gutters(groups, wboxes, eligible=eligible)
        lboxes = [g.box for g in groups if g.box is not None]
        if self.cfg.region_merge_line_share is not None:
            regions = merge_regions_sharing_lines(lboxes, regions, self.cfg.region_merge_line_share,
                                                  MERGE_TYPES[self.cfg.region_merge_types])
        units = assemble_blocks(lboxes, med_h, regions, column_order=self.cfg.region_column_order,
                                col_gap=self.cfg.column_gap, topo=self.cfg.topological_order)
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
        for bi, unit in enumerate(units):
            lines = []
            bbox = unit.box
            for li in unit.lines:
                g = groups[li]
                ws = [words[k] for k in g.word_indices]
                if self.cfg.mark_cleanup:
                    line_script = dominant_script(" ".join(wd.text for wd in ws))
                    for k, wd in zip(g.word_indices, ws, strict=True):
                        fixed, word_scores[k] = clean_word(wd.text, word_scores[k], line_script)
                        if fixed != wd.text:
                            wd.text, wd.script = fixed, dominant_script(fixed)
                if self.cfg.attach_dandas:
                    joins = danda_attachments([wd.text for wd in ws], dominant_script(" ".join(wd.text for wd in ws)))
                    if joins:
                        g.word_indices = self._attach(g.word_indices, joins, words, word_scores, wboxes, cal)
                        ws = [words[k] for k in g.word_indices]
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
            table = None
            if unit.type == "table" and unit.lines:
                table = self._table(upright, unit, groups, wboxes, lines, to_page, warnings)
            blocks.append(
                Block(
                    id=f"p{index}-b{bi}",
                    table=table,
                    type=unit.type,
                    layout_score=unit.score,
                    reading_order=bi,
                    lines=lines,
                    polygon=_box_poly(bbox, to_page),
                )
            )
        timings["layout"] = (time.perf_counter() - t) * 1000
        if low_conf:
            warnings.append(
                Warning_(
                    code="low_confidence_lines",
                    message=f"{low_conf} line(s) below review threshold {self.cfg.low_confidence}",
                )
            )
        if not words:
            warnings.append(Warning_(code="no_text_detected", message="no text was detected on this page"))
        text = "\n\n".join("\n".join(ln.text for ln in b.lines) for b in blocks if b.lines)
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
