"""Versioned OCR result contract (spec §9 "Result contract"). JSON Schema: ``OCRResult.model_json_schema()``.

Coordinates: original page pixels, origin top-left; polygons clockwise from top-left (ADR-0006).
Scores are raw model outputs, not calibrated probabilities.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

RESULT_SCHEMA_VERSION = "1.0"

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


class Line(BaseModel):
    id: str
    polygon: list[Point]
    text: str
    words: list[Word]
    reading_order: int
    script: str | None
    language_hints: list[str] = Field(description="candidate languages for the script; not a language ID result")
    direction: Literal["ltr", "rtl"] = "ltr"
    score: float
    low_confidence: bool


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


class PageQuality(BaseModel):
    blur_variance: float = Field(description="variance of Laplacian; lower = blurrier")
    contrast: float = Field(description="std of grayscale intensities in [0,1]")
    skew_degrees: float = Field(description="median detected word angle")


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


class OCRResult(BaseModel):
    schema_version: str = RESULT_SCHEMA_VERSION
    request_id: str
    document_id: str | None = None
    created_at: datetime
    source: dict
    models: dict[str, ModelRef]
    preprocessing_version: str
    pages: list[Page]
    warnings: list[Warning_]
    timings_ms: dict[str, float]
    document: DocumentAnalysis | None = None

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)
