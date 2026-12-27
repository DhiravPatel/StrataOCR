"""Versioned OCR result contract (spec §9 "Result contract"). JSON Schema: ``OCRResult.model_json_schema()``.

Coordinates: original page pixels, origin top-left; polygons clockwise from top-left (ADR-0006).
Scores are raw model outputs, not calibrated probabilities.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

# 1.1: per-character confidence; 1.2: profile; 1.3 (2026-12-04): calibrated_confidence; 1.4 (2026-12-08): line rotation;
# 1.5 (2026-12-08): pdf_text_layer; 1.6 (2026-12-25): word_counts; 1.7 (2026-12-27): whole_word
RESULT_SCHEMA_VERSION = "1.7"

Point = tuple[float, float]


class Warning_(BaseModel):
    code: str
    message: str


class ModelRef(BaseModel):
    family: str
    version: str
    checkpoint_sha256: str
    status: str
    smoke_test: bool
    track: str


class Word(BaseModel):
    polygon: list[Point]
    text: str
    score: float = Field(description="raw recognizer score (mean max posterior), not calibrated")
    detection_score: float
    script: str | None
    min_char_score: float | None = Field(None, description="lowest raw per-character score in the word, not "
                                                           "calibrated (schema 1.1; None in older results)")
    calibrated_confidence: float | None = Field(
        None, description="probability that the word is read correctly, from a calibration fitted on real validation "
        "pages for exactly this detector, recognizer and configuration (result.calibration); null otherwise "
        "(schema 1.3)")


class ScoreSpan(BaseModel):
    start: int = Field(description="first grapheme cluster (UAX #29) of the line text, inclusive")
    end: int = Field(description="grapheme cluster offset in the line text, exclusive")
    score: float = Field(description="lowest raw per-character score in the span, not calibrated")


class Line(BaseModel):
    id: str
    polygon: list[Point]
    text: str
    words: list[Word]
    reading_order: int
    script: str | None
    script_score: float | None = Field(None, description="share of the line's script-bearing characters in `script` "
                                                         "(deterministic, not a model probability; schema 1.1)")
    language_hints: list[str] = Field(description="candidate languages for the script; not a language ID result")
    direction: Literal["ltr", "rtl"] = "ltr"
    rotation: Literal[0, 90, 270] = Field(
        0, description="clockwise turn, relative to the upright page, that makes the line horizontal: 0 for normal "
        "text, 90 for vertical text running up the page, 270 for text running down (schema 1.4)")
    score: float
    low_confidence: bool = Field(description="line or word mean raw score below the review threshold; "
                                             "`low_confidence_spans` carry the per-character detail")
    min_token_score: float | None = Field(None, description="lowest raw per-character score in the line, not "
                                                            "calibrated (schema 1.1; None in older results)")
    calibrated_confidence: float | None = Field(
        None, description="mean calibrated word confidence of the line (expected share of correctly read words); "
        "null without an applicable calibration (schema 1.3)")
    low_confidence_spans: list[ScoreSpan] = Field(
        default_factory=list, description="runs of graphemes whose raw score is below the review threshold, in "
                                          "grapheme-cluster offsets of `text` (schema 1.1)")
    whole_word: str | None = Field(
        None, description="set when the line's last word goes on in the next line of its block: the whole word, as the "
        "running text of the page has it. `text` and `words` of both lines stay as printed (schema 1.7)")


class WordRef(BaseModel):
    line_id: str
    word_index: int


class TableCell(BaseModel):
    row: int
    col: int
    row_span: int = 1
    col_span: int = 1
    polygon: list[Point]
    text: str
    words: list[WordRef] = Field(description="source words, for provenance")


class Table(BaseModel):
    structure_version: str
    n_rows: int
    n_cols: int
    ruled: bool
    csv_valid: bool = Field(description="False when merged cells or stray words would make CSV misleading")
    cells: list[TableCell]
    warnings: list[str]


class Block(BaseModel):
    id: str
    type: str = Field("text", description="layout class from the layout model (title, paragraph, table, figure, "
                      "...) or 'text' when no layout model is active / the line is outside every region")
    layout_score: float | None = Field(None, description="raw layout region score, not calibrated")
    polygon: list[Point]
    reading_order: int
    lines: list[Line]
    table: Table | None = None

    def running_lines(self) -> list[Line]:
        """The lines as running text: a word that goes on in the next line (``Line.whole_word``) stands whole in the
        line it begins in, at the place of its first part. A line that has no other word is left out. Only ``text`` and
        ``words`` are changed: scores and low-confidence spans stay those of the printed line."""
        out: list[Line] = []
        begun = False
        for line in self.lines:
            if not begun and line.whole_word is None:
                out.append(line)
                continue
            words = line.words[int(begun):]
            begun = line.whole_word is not None
            if begun and words:
                words[-1] = words[-1].model_copy(update={"text": line.whole_word})
            if words:
                out.append(line.model_copy(update={"text": " ".join(w.text for w in words), "words": words}))
        return out

    @property
    def text(self) -> str:
        """The running text. ``lines`` have what is printed."""
        return "\n".join(line.text for line in self.running_lines())


class PageQuality(BaseModel):
    blur_variance: float = Field(description="variance of Laplacian; lower = blurrier")
    contrast: float = Field(description="std of grayscale intensities in [0,1]")
    skew_degrees: float = Field(
        description="estimated page skew in degrees from detected word positions (counter-clockwise positive, "
        "image y down); the page is deskewed when |skew| >= 1"
    )


class PdfTextLayer(BaseModel):
    """Text stored in the PDF itself. Separate from the OCR result and never mixed into it (spec v2 §5.1)."""

    text: str
    reliable: bool = Field(description="every check passed; false means use the OCR text instead")
    issues: list[str] = Field(description="failed checks: truncated, unmapped_characters, invisible_text, "
                              "page_is_an_image, hidden_text, broken_syllables, legacy_font, not_verified, "
                              "script_mismatch, partial_text, disagrees_with_ocr")
    ocr_agreement: float | None = Field(None, description="letter-pair overlap with the OCR text of the page, 0 to 1; "
                                        "a plausibility check, not an accuracy")


class Page(BaseModel):
    index: int
    width: int
    height: int
    rotation_applied: float = 0.0
    quality: PageQuality
    blocks: list[Block]
    text: str
    warnings: list[Warning_]
    timings_ms: dict[str, float]
    error: Warning_ | None = None
    pdf_text_layer: PdfTextLayer | None = Field(
        None, description="the PDF page's own text with a reliability verdict; null for images and for PDF pages "
        "without text (schema 1.5)")


class SourceWords(BaseModel):
    refs: list[WordRef]
    polygons: list[list[Point]]
    min_score: float = Field(description="minimum raw recognizer score of the source words")


class KeyValue(BaseModel):
    key: str
    value: str | None
    key_source: SourceWords
    value_source: SourceWords | None
    block_id: str
    ambiguous: bool = False


class Entity(BaseModel):
    type: str
    text: str
    normalized: str | None = None
    source: SourceWords


class DocumentFields(BaseModel):
    version: str = "fields-v0.1"
    key_values: list[KeyValue]
    entities: list[Entity]
    warnings: list[str]


class DocumentClass(BaseModel):
    label: str
    score: float = Field(description="raw softmax score of a synthetic-trained classifier; not calibrated")
    alternatives: list[tuple[str, float]]
    model: ModelRef


class DocumentAnalysis(BaseModel):
    classification: DocumentClass | None = None
    fields: DocumentFields


class WordCountsRef(BaseModel):
    name: str
    sha256: str = Field(description="SHA-256 of the set's counts.json, which holds the checksums of its other files")


class OCRResult(BaseModel):
    schema_version: str = RESULT_SCHEMA_VERSION
    request_id: str
    document_id: str | None = None
    created_at: datetime
    source: dict
    models: dict[str, ModelRef]
    preprocessing_version: str
    profile: str | None = Field(None, description="pipeline profile (fast, balanced, accurate); schema 1.2")
    calibration: dict | None = Field(None, description="the calibration report behind calibrated_confidence values "
                                     "(report_id, method, target); null when none applies (schema 1.3)")
    word_counts: WordCountsRef | None = Field(None, description="the word counts from real pages the language model "
                                              "used; null when none are in use and in older results (schema 1.6)")
    pages: list[Page]
    warnings: list[Warning_]
    timings_ms: dict[str, float]
    document: DocumentAnalysis | None = None

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)
