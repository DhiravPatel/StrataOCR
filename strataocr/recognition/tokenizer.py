"""Tokenizers for CTC recognition: Unicode code points (ADR-0004, ADR-0005) and hybrid aksara (ADR-0033).

- Text is NFC-normalized before encoding.
- Index 0 is the CTC blank. There is no <unk>: encoding a code point outside the vocabulary raises,
  so training data the model cannot represent is detected instead of silently corrupted.
- The vocabulary is versioned and hashed; the hash is recorded in model provenance.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_json
from strataocr.core.io import atomic_write_json
from strataocr.core.unicode import char_script, normalize
from strataocr.synthetic.corpus import INDIC_BLOCK_BASE

BLANK = "<blank>"
VOCAB_FORMAT = 1


@dataclass(frozen=True)
class CodepointTokenizer:
    tokens: tuple[str, ...]  # tokens[0] == BLANK
    normalization: str = "NFC"
    name: str = "strata-vocab"

    def __post_init__(self) -> None:
        if not self.tokens or self.tokens[0] != BLANK:
            raise ValidationFailed("vocabulary must start with the CTC blank token")
        if len(set(self.tokens)) != len(self.tokens):
            raise ValidationFailed("vocabulary contains duplicate tokens")
        for t in self.tokens[1:]:
            if len(t) != 1:
                raise ValidationFailed(f"code-point vocabulary token must be one code point: {t!r}")
        object.__setattr__(self, "_index", {t: i for i, t in enumerate(self.tokens)})

    @property
    def blank_index(self) -> int:
        return 0

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def sha256(self) -> str:
        return sha256_json(self.to_dict())

    def unknown_chars(self, text: str) -> list[str]:
        idx: dict[str, int] = self._index  # type: ignore[attr-defined]
        return sorted({c for c in normalize(text, self.normalization) if c not in idx})

    def encode(self, text: str) -> list[int]:
        idx: dict[str, int] = self._index  # type: ignore[attr-defined]
        text = normalize(text, self.normalization)
        try:
            return [idx[c] for c in text]
        except KeyError as exc:
            raise ValidationFailed(f"code point U+{ord(exc.args[0]):04X} not in vocabulary {self.name}") from None

    def decode(self, ids: list[int]) -> str:
        return "".join(self.tokens[i] for i in ids if i != 0)

    def to_dict(self) -> dict:
        return {
            "format": VOCAB_FORMAT,
            "type": "unicode_codepoint",
            "name": self.name,
            "normalization": self.normalization,
            "blank_index": 0,
            "tokens": list(self.tokens),
        }

    @classmethod
    def from_dict(cls, d: dict) -> CodepointTokenizer:
        if d.get("format") != VOCAB_FORMAT or d.get("type") != "unicode_codepoint":
            raise ValidationFailed("unsupported vocabulary format")
        return cls(tokens=tuple(d["tokens"]), normalization=d["normalization"], name=d.get("name", "vocab"))

    def save(self, path: str | Path) -> None:
        atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> CodepointTokenizer:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_standard_vocab(name: str = "strata-vocab-v1") -> CodepointTokenizer:
    """Fixed vocabulary covering printable ASCII, selected symbols and the 8 priority Indic blocks.

    Includes every assigned, NFC-stable code point in each Indic block so the output space does not
    depend on any particular dataset. A model is not "supporting" a script just because its
    characters are in the vocabulary (see docs/models/recognition.md).
    """
    chars: list[str] = [chr(c) for c in range(0x20, 0x7F)]
    chars += list("₹€£¥°±×÷§©®™•…–—‘’“”«»¢¶·")
    chars += ["।", "॥", "‌", "‍"]
    chars += [chr(c) for c in range(0x00C0, 0x0100) if unicodedata.category(chr(c)).startswith("L")]
    for base in INDIC_BLOCK_BASE.values():
        for cp in range(base, base + 0x80):
            ch = chr(cp)
            if not unicodedata.name(ch, ""):
                continue
            if unicodedata.normalize("NFC", ch) != ch:
                continue
            chars.append(ch)
    seen: set[str] = set()
    ordered = [c for c in chars if not (c in seen or seen.add(c))]  # type: ignore[func-returns-value]
    return CodepointTokenizer(tokens=(BLANK, *ordered), name=name)


HYBRID_TYPE = "hybrid_aksara"
# Scripts whose multi-code-point aksaras may become tokens (spec v2 §3.3: aksara tokens are the Indic recognition unit).
AKSARA_SCRIPTS = frozenset(INDIC_BLOCK_BASE)


@dataclass(frozen=True)
class HybridAksaraTokenizer:
    """Spec v2 §3.3 hybrid vocabulary (ADR-0033): frequent multi-code-point Indic aksaras are single tokens; every
    other aksara is spelled with code-point tokens, so any string the code-point vocabulary covers stays
    representable and ``decode(encode(s)) == NFC(s)``.

    Encoding is deterministic: an aksara that is a token is always encoded as that token (never spelled out), so each
    target has exactly one tokenization."""

    tokens: tuple[str, ...]  # tokens[0] == BLANK; single code points first, then aksara tokens
    normalization: str = "NFC"
    name: str = "strata-vocab-hybrid"

    def __post_init__(self) -> None:
        from strataocr.core.aksara import aksaras

        if not self.tokens or self.tokens[0] != BLANK:
            raise ValidationFailed("vocabulary must start with the CTC blank token")
        if len(set(self.tokens)) != len(self.tokens):
            raise ValidationFailed("vocabulary contains duplicate tokens")
        singles = {t for t in self.tokens[1:] if len(t) == 1}
        for t in self.tokens[1:]:
            if not t:
                raise ValidationFailed("empty vocabulary token")
            if len(t) > 1:
                if aksaras(t) != [t] or char_script(t[0]) not in AKSARA_SCRIPTS:
                    raise ValidationFailed(f"multi-code-point token must be one Indic aksara: {t!r}")
                if normalize(t, self.normalization) != t:
                    raise ValidationFailed(f"token is not {self.normalization}: {t!r}")
                missing = [c for c in t if c not in singles]
                if missing:  # the code-point fallback must be able to spell every token
                    raise ValidationFailed(f"token {t!r} has code points outside the vocabulary: {missing!r}")
        object.__setattr__(self, "_index", {t: i for i, t in enumerate(self.tokens)})

    @property
    def blank_index(self) -> int:
        return 0

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def sha256(self) -> str:
        return sha256_json(self.to_dict())

    def unknown_chars(self, text: str) -> list[str]:
        idx: dict[str, int] = self._index  # type: ignore[attr-defined]
        return sorted({c for c in normalize(text, self.normalization) if c not in idx})

    def encode(self, text: str) -> list[int]:
        from strataocr.core.aksara import aksaras

        idx: dict[str, int] = self._index  # type: ignore[attr-defined]
        out: list[int] = []
        for a in aksaras(normalize(text, self.normalization)):
            k = idx.get(a) if len(a) > 1 else None
            if k is not None:
                out.append(k)
                continue
            for c in a:
                if c not in idx:
                    raise ValidationFailed(f"code point U+{ord(c):04X} not in vocabulary {self.name}")
                out.append(idx[c])
        return out

    def decode(self, ids: list[int]) -> str:
        return "".join(self.tokens[i] for i in ids if i != 0)

    def to_dict(self) -> dict:
        return {
            "format": VOCAB_FORMAT,
            "type": HYBRID_TYPE,
            "name": self.name,
            "normalization": self.normalization,
            "blank_index": 0,
            "tokens": list(self.tokens),
        }

    @classmethod
    def from_dict(cls, d: dict) -> HybridAksaraTokenizer:
        if d.get("format") != VOCAB_FORMAT or d.get("type") != HYBRID_TYPE:
            raise ValidationFailed("unsupported vocabulary format")
        return cls(tokens=tuple(d["tokens"]), normalization=d["normalization"], name=d.get("name", "vocab"))

    def save(self, path: str | Path) -> None:
        atomic_write_json(path, self.to_dict())


Tokenizer = CodepointTokenizer | HybridAksaraTokenizer


def tokenizer_from_dict(d: dict) -> Tokenizer:
    """The tokenizer a vocabulary file describes (its ``type``)."""
    if d.get("type") == HYBRID_TYPE:
        return HybridAksaraTokenizer.from_dict(d)
    return CodepointTokenizer.from_dict(d)


def load_tokenizer(path: str | Path) -> Tokenizer:
    return tokenizer_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_hybrid_vocab(base: CodepointTokenizer, texts, min_count: int,
                       name: str = "strata-vocab-hybrid") -> tuple[HybridAksaraTokenizer, dict]:
    """``base``'s code points plus every multi-code-point Indic aksara occurring >= ``min_count`` times in ``texts``
    (training labels) whose code points ``base`` covers. Token order is deterministic: script, then descending
    count, then the string. Returns the tokenizer and a report (counts and coverage per script)."""
    from collections import Counter

    from strataocr.core.aksara import aksaras

    singles = set(base.tokens[1:])
    counts: Counter[str] = Counter()
    clusters: Counter[str] = Counter()
    for text in texts:
        for a in aksaras(normalize(text, base.normalization)):
            sc = char_script(a[0])
            if sc in AKSARA_SCRIPTS:
                clusters[sc] += 1
                if len(a) > 1 and all(c in singles for c in a):
                    counts[a] += 1
    chosen = sorted((a for a, c in counts.items() if c >= min_count),
                    key=lambda a: (char_script(a[0]), -counts[a], a))
    tok = HybridAksaraTokenizer(tokens=(*base.tokens, *chosen), normalization=base.normalization, name=name)
    report: dict = {"min_count": min_count, "base": base.name, "base_sha256": base.sha256, "aksara_tokens": len(chosen),
                    "scripts": {}}
    for sc in sorted(clusters):
        multi = sum(c for a, c in counts.items() if char_script(a[0]) == sc)
        inside = sum(counts[a] for a in chosen if char_script(a[0]) == sc)
        report["scripts"][sc] = {"clusters": clusters[sc], "multi_codepoint": multi,
                                 "tokens": sum(1 for a in chosen if char_script(a[0]) == sc),
                                 "multi_codepoint_covered": round(inside / multi, 4) if multi else None}
    return tok, report
