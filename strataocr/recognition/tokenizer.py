"""Unicode code-point tokenizer for CTC recognition (ADR-0004, ADR-0005).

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
from strataocr.core.unicode import normalize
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
