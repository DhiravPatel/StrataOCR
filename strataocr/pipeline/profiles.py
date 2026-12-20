"""Pipeline profiles ``fast`` / ``balanced`` / ``accurate`` (spec v2 §14.2, ADR-0028).

A profile is a named set of :class:`~strataocr.pipeline.ocr.PipelineConfig` settings over the **same** active
models: StrataOCR trains one detector and one recognizer size, so the spec's "small" and "large" model columns do
not apply. Each profile was chosen and measured on the real validation split (ADR-0028); the measured page CER and
throughput are in the ADR and in ``docs/api/README.md``.

- ``fast``: fewer pipeline stages and a cheaper orientation check, for high volume.
- ``balanced`` (default): the configuration every real evaluation and release decision uses.
- ``accurate``: recognition test-time augmentation (each word read at more crop paddings, highest score kept).

Limits, timeouts and all other settings come from the base configuration; the profile's own settings win.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # the API process lists profiles without importing the model stack
    from strataocr.pipeline.ocr import PipelineConfig

DEFAULT_PROFILE = "balanced"


@dataclass(frozen=True)
class Profile:
    name: str
    description: str
    options: dict[str, Any] = field(default_factory=dict)


PROFILES: dict[str, Profile] = {
    p.name: p
    for p in (
        Profile(
            "fast",
            "High volume: no layout model (geometric reading order, rule-based tables), orientation checked only "
            "along the axis the word boxes suggest, one recognizer only.",
            {"use_layout": False, "orientation_candidates": "axis", "table_reader": "rules",
             "use_partner": False},
        ),
        Profile("balanced", "Default. The configuration used for every published evaluation.", {}),
        Profile(
            "accurate",
            "Quality-critical: every word is also read at two more crop paddings and the highest-scoring reading "
            "is kept (recognition test-time augmentation). About 3x the time of balanced.",
            {"rec_tta_pads": (0.10, 0.20)},
        ),
    )
}


def profile_config(name: str, base: PipelineConfig | None = None) -> PipelineConfig:
    """``base`` (default settings when None) with the profile's settings applied and its name recorded."""
    from strataocr.pipeline.ocr import PipelineConfig

    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; choose one of {', '.join(PROFILES)}")
    return replace(base or PipelineConfig(), profile=name, **PROFILES[name].options)


def describe() -> list[dict[str, Any]]:
    """Profiles for ``/capabilities``: name, description, settings, default flag."""
    return [
        {"name": p.name, "description": p.description, "default": p.name == DEFAULT_PROFILE,
         "settings": {k: list(v) if isinstance(v, tuple) else v for k, v in p.options.items()}}
        for p in PROFILES.values()
    ]
