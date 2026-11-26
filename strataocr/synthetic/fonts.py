"""Approved-font registry for synthetic rendering.

Only fonts listed in ``configs/fonts/inventory.yaml`` whose file SHA-256 matches the pinned value
may be used (fail closed). Glyph coverage is read from the font cmap so that we never render a
code point the font cannot display (which would produce a tofu box with a wrong label).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml
from fontTools.ttLib import TTFont
from PIL import ImageFont, features

from strataocr.core.errors import IntegrityError, LicenseRejected, ValidationFailed
from strataocr.core.hashing import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INVENTORY = REPO_ROOT / "configs" / "fonts" / "inventory.yaml"
DEFAULT_FONT_DIR = REPO_ROOT / "assets" / "fonts"
APPROVED_FONT_LICENSES = {"OFL-1.1", "Apache-2.0", "CC0-1.0", "MIT"}


@dataclass(frozen=True)
class FontSpec:
    id: str
    file: str
    family: str
    style: str
    weight: str
    scripts: tuple[str, ...]
    license: str
    sha256: str
    path: Path
    cmap: frozenset[int] = field(repr=False)

    def covers(self, text: str) -> bool:
        return all(ord(c) in self.cmap or c in "‌‍" for c in text)

    @lru_cache(maxsize=64)  # noqa: B019 - FontSpec instances are long-lived and few
    def pil_font(self, size: int) -> ImageFont.FreeTypeFont:
        return ImageFont.truetype(str(self.path), size=size, layout_engine=ImageFont.Layout.RAQM)


def require_complex_shaping() -> None:
    """Indic scripts need HarfBuzz shaping via libraqm; without it labels would not match pixels."""
    if not features.check("raqm"):
        raise ValidationFailed(
            "Pillow libraqm (complex text layout) is unavailable; Indic rendering would be incorrect. "
            "On macOS: `brew install fribidi`; on Debian/Ubuntu: `apt install libraqm0`."
        )


class FontRegistry:
    def __init__(self, fonts: list[FontSpec]):
        self.fonts = fonts
        self.by_id = {f.id: f for f in fonts}

    @classmethod
    def load(
        cls,
        inventory: str | Path = DEFAULT_INVENTORY,
        font_dir: str | Path = DEFAULT_FONT_DIR,
        verify_checksums: bool = True,
    ) -> FontRegistry:
        data = yaml.safe_load(Path(inventory).read_text(encoding="utf-8"))
        fonts: list[FontSpec] = []
        missing: list[str] = []
        for entry in data["fonts"]:
            if entry["license"] not in APPROVED_FONT_LICENSES:
                raise LicenseRejected(f"font {entry['id']} has unapproved license {entry['license']}")
            path = Path(font_dir) / entry["file"]
            if not path.is_file():
                missing.append(entry["file"])
                continue
            if verify_checksums and sha256_file(path) != entry["sha256"]:
                raise IntegrityError(f"font {entry['file']} checksum does not match inventory")
            cmap = frozenset(TTFont(str(path), lazy=True).getBestCmap().keys())
            fonts.append(
                FontSpec(
                    id=entry["id"],
                    file=entry["file"],
                    family=entry["family"],
                    style=entry["style"],
                    weight=entry["weight"],
                    scripts=tuple(entry["scripts"]),
                    license=entry["license"],
                    sha256=entry["sha256"],
                    path=path,
                    cmap=cmap,
                )
            )
        if missing:
            raise ValidationFailed(f"fonts missing from {font_dir}: {missing}. Run `make fonts`.")
        return cls(fonts)

    def for_script(self, script: str, weight: str | None = None) -> list[FontSpec]:
        out = [f for f in self.fonts if script in f.scripts]
        if weight is not None:
            weighted = [f for f in out if f.weight == weight]
            out = weighted or out
        return out
