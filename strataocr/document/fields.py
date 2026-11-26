"""Evidence-only key-value and entity extraction from an OCR result (no language model, no guessing).

- Key-value pairs: within ``form_field`` blocks (or every line when no layout model ran) a word ending in ':'
  splits key from value; in a form_field row without a colon the largest horizontal word gap splits it when that
  gap exceeds ``gap_factor`` x median word height.
- Entities: dates, currency amounts, identifiers, phone numbers and percentages found by pattern in recognized
  text. Values are copied verbatim; ``normalized`` is only filled where parsing is unambiguous.
- Every field carries references to its source words (line id + word index) and their polygons, plus the
  minimum recognizer score of those words (raw, uncalibrated). Missing values stay empty, never invented.
- The same key with different values is flagged ``ambiguous``.
"""

from __future__ import annotations

import re
from collections import defaultdict

from strataocr.pipeline.schema import DocumentFields, Entity, KeyValue, Line, OCRResult, SourceWords, WordRef

DIGITS = "0-9०-९૦-૯০-৯௦-௯౦-౯೦-೯൦-൯੦-੯"
_D = f"[{DIGITS}]"
PATTERNS: dict[str, re.Pattern] = {
    "date": re.compile(rf"^({_D}{{1,2}}[/.-]{_D}{{1,2}}[/.-]{_D}{{2,4}}|{_D}{{1,2}}-[A-Za-z]{{3}}-{_D}{{4}})$"),
    "amount": re.compile(rf"^[₹$€£]\s?{_D}{{1,3}}(,{_D}{{2,3}})*(\.{_D}{{2}})?$|^{_D}+\.{_D}{{2}}$"),
    "identifier": re.compile(r"^(INV|REF|ID|NO|GST|PO)-\d+$", re.IGNORECASE),
    "percentage": re.compile(rf"^{_D}{{1,3}}%$"),
}
PHONE = re.compile(r"^\+\d{1,3}$")


def _source(line: Line, idx: list[int]) -> SourceWords:
    return SourceWords(
        refs=[WordRef(line_id=line.id, word_index=i) for i in idx],
        polygons=[line.words[i].polygon for i in idx],
        min_score=round(min(line.words[i].score for i in idx), 4),
    )


def _split(line: Line, use_gap: bool, gap_factor: float) -> tuple[list[int], list[int]] | None:
    ws = line.words
    for k, w in enumerate(ws):
        if w.text.endswith(":") and len(w.text) > 1:
            return list(range(k + 1)), list(range(k + 1, len(ws)))
    if use_gap and len(ws) >= 2:
        xs = [(min(x for x, _ in w.polygon), max(x for x, _ in w.polygon)) for w in ws]
        hs = sorted(max(y for _, y in w.polygon) - min(y for _, y in w.polygon) for w in ws)
        med_h = hs[len(hs) // 2] or 1.0
        gaps = [(xs[i + 1][0] - xs[i][1], i) for i in range(len(ws) - 1)]
        gap, i = max(gaps)
        if gap > gap_factor * med_h:
            return list(range(i + 1)), list(range(i + 1, len(ws)))
    return None


def _normalize(kind: str, text: str) -> str | None:
    if kind == "amount" and re.fullmatch(r"[₹$€£]?\s?[\d,]+(\.\d{2})?", text):
        return text.lstrip("₹$€£ ").replace(",", "")
    if kind == "percentage" and re.fullmatch(r"\d{1,3}%", text):
        return text[:-1]
    return None


def extract_fields(result: OCRResult, gap_factor: float = 2.0) -> DocumentFields:
    kvs: list[KeyValue] = []
    entities: list[Entity] = []
    warnings: list[str] = []
    has_layout = any(b.type != "text" for p in result.pages for b in p.blocks)
    if not has_layout:
        warnings.append("no_layout_model: key-value pairs found only from 'key:' patterns")
    for page in result.pages:
        for block in page.blocks:
            is_field = block.type == "form_field"
            for line in block.lines:
                if is_field or not has_layout:
                    split = _split(line, use_gap=is_field, gap_factor=gap_factor)
                    if split:
                        kidx, vidx = split
                        key = " ".join(line.words[i].text for i in kidx).rstrip(":").strip()
                        value = " ".join(line.words[i].text for i in vidx) or None
                        if key:
                            kvs.append(
                                KeyValue(
                                    key=key,
                                    value=value,
                                    key_source=_source(line, kidx),
                                    value_source=_source(line, vidx) if vidx else None,
                                    block_id=block.id,
                                )
                            )
                for k, w in enumerate(line.words):
                    for kind, pat in PATTERNS.items():
                        if pat.match(w.text):
                            entities.append(
                                Entity(
                                    type=kind,
                                    text=w.text,
                                    normalized=_normalize(kind, w.text),
                                    source=_source(line, [k]),
                                )
                            )
                            break
                    else:
                        if PHONE.match(w.text) and k + 2 < len(line.words):
                            nxt = line.words[k + 1 : k + 3]
                            if all(re.fullmatch(r"\d{5}", x.text) for x in nxt):
                                entities.append(
                                    Entity(
                                        type="phone",
                                        text=" ".join([w.text, *(x.text for x in nxt)]),
                                        source=_source(line, [k, k + 1, k + 2]),
                                    )
                                )
    by_key: dict[str, set] = defaultdict(set)
    for kv in kvs:
        by_key[kv.key.casefold()].add(kv.value)
    for kv in kvs:
        if len(by_key[kv.key.casefold()]) > 1:
            kv.ambiguous = True
    if any(kv.ambiguous for kv in kvs):
        warnings.append("ambiguous_keys: the same key has different values; review required")
    return DocumentFields(key_values=kvs, entities=entities, warnings=warnings)
