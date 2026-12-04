"""Unicode-first text utilities: normalization, graphemes, script identification, label validation.

Policy (see docs/decisions/ADR-0004-unicode-normalization.md):
- Labels and model outputs are compared after NFC normalization.
- Code points are the tokenization unit; graphemes (extended grapheme clusters, UAX #29)
  are the user-perceived unit used for grapheme-aware metrics.
- Script is a property of characters; language is a property of a sample/document. They are
  never conflated.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass

import regex

NORMALIZATION_FORM = "NFC"

ZWJ = "‍"
ZWNJ = "‌"

# (start, end inclusive, script). Ordered; first match wins.
_SCRIPT_RANGES: list[tuple[int, int, str]] = [
    (0x0964, 0x0965, "Common"),  # danda / double danda are shared across Indic scripts
    (0x0900, 0x097F, "Devanagari"),
    (0xA8E0, 0xA8FF, "Devanagari"),
    (0x0980, 0x09FF, "Bengali"),
    (0x0A00, 0x0A7F, "Gurmukhi"),
    (0x0A80, 0x0AFF, "Gujarati"),
    (0x0B00, 0x0B7F, "Oriya"),
    (0x0B80, 0x0BFF, "Tamil"),
    (0x0C00, 0x0C7F, "Telugu"),
    (0x0C80, 0x0CFF, "Kannada"),
    (0x0D00, 0x0D7F, "Malayalam"),
    (0x0041, 0x005A, "Latin"),
    (0x0061, 0x007A, "Latin"),
    (0x00C0, 0x024F, "Latin"),
    (0x1E00, 0x1EFF, "Latin"),
]

SUPPORTED_SCRIPTS = (
    "Latin",
    "Devanagari",
    "Gujarati",
    "Bengali",
    "Tamil",
    "Telugu",
    "Kannada",
    "Malayalam",
    "Gurmukhi",
)

# Language (BCP-47 primary subtag) -> primary script. Language is NOT inferred from script alone
# (Hindi and Marathi share Devanagari); this table only states which script a language uses.
LANGUAGE_SCRIPTS: dict[str, str] = {
    "en": "Latin",
    "hi": "Devanagari",
    "mr": "Devanagari",
    "gu": "Gujarati",
    "bn": "Bengali",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
    "pa": "Gurmukhi",
}

SCRIPT_LANGUAGES: dict[str, list[str]] = {}
for _lang, _script in LANGUAGE_SCRIPTS.items():
    SCRIPT_LANGUAGES.setdefault(_script, []).append(_lang)

_GRAPHEME_RE = regex.compile(r"\X")


def normalize(text: str, form: str = NORMALIZATION_FORM) -> str:
    return unicodedata.normalize(form, text)  # type: ignore[arg-type]


def is_normalized(text: str, form: str = NORMALIZATION_FORM) -> bool:
    return unicodedata.is_normalized(form, text)  # type: ignore[arg-type]


def graphemes(text: str) -> list[str]:
    """Split into extended grapheme clusters (UAX #29) — the user-perceived characters."""
    return _GRAPHEME_RE.findall(text)


def char_script(ch: str) -> str:
    """Return the script of a single code point: a script name, "Common", "Inherited" or "Unknown"."""
    cp = ord(ch)
    for start, end, script in _SCRIPT_RANGES:
        if start <= cp <= end:
            return script
    if ch in (ZWJ, ZWNJ):
        return "Inherited"
    cat = unicodedata.category(ch)
    if cat.startswith("M"):
        return "Inherited"
    if cat[0] in "NPSZ" or ch in "\t":
        return "Common"
    if cat == "Cn":
        return "Unknown"
    return "Other"


def script_histogram(text: str) -> Counter[str]:
    """Count code points per script, excluding Common/Inherited."""
    return Counter(s for s in (char_script(c) for c in text) if s not in ("Common", "Inherited"))


def dominant_script(text: str) -> str | None:
    hist = script_histogram(text)
    if not hist:
        return None
    return hist.most_common(1)[0][0]


def script_share(text: str) -> float | None:
    """Share of the text's script-bearing code points (Common/Inherited excluded) in its dominant script, or None.
    A deterministic consistency measure, not a model probability."""
    hist = script_histogram(text)
    total = sum(hist.values())
    return round(hist.most_common(1)[0][1] / total, 4) if total else None


def scripts_in(text: str) -> list[str]:
    return sorted(script_histogram(text))


@dataclass(frozen=True)
class LabelIssue:
    code: str
    message: str
    position: int | None = None


def validate_label(text: str, *, allowed_scripts: set[str] | None = None) -> list[LabelIssue]:
    """Validate a transcription label. Returns a list of issues (empty == valid)."""
    issues: list[LabelIssue] = []
    if text == "":
        issues.append(LabelIssue("empty", "label is empty"))
        return issues
    if not is_normalized(text):
        issues.append(LabelIssue("not_nfc", "label is not NFC-normalized"))
    if text != text.strip():
        issues.append(LabelIssue("edge_whitespace", "label has leading/trailing whitespace"))
    if "  " in text:
        issues.append(LabelIssue("double_space", "label contains consecutive spaces"))
    for i, ch in enumerate(text):
        cat = unicodedata.category(ch)
        if cat == "Cs":
            issues.append(LabelIssue("surrogate", "unpaired surrogate code point", i))
        elif cat == "Cn":
            issues.append(LabelIssue("unassigned", f"unassigned code point U+{ord(ch):04X}", i))
        elif cat == "Co":
            issues.append(LabelIssue("private_use", f"private-use code point U+{ord(ch):04X}", i))
        elif cat == "Cc":
            issues.append(LabelIssue("control", f"control character U+{ord(ch):04X}", i))
        elif cat == "Cf" and ch not in (ZWJ, ZWNJ):
            issues.append(LabelIssue("format_char", f"unexpected format character U+{ord(ch):04X}", i))
    if unicodedata.category(text[0]).startswith("M"):
        issues.append(LabelIssue("leading_mark", "label starts with a combining mark", 0))
    if allowed_scripts is not None:
        for script in script_histogram(text):
            if script not in allowed_scripts:
                issues.append(LabelIssue("script_not_allowed", f"script {script} not allowed"))
    return issues
