"""Pipeline profiles ``fast`` / ``balanced`` / ``accurate`` (spec v2 §14.2, ADR-0028).

A profile is a named set of :class:`~strataocr.pipeline.ocr.PipelineConfig` settings over the **same** active
models: StrataOCR trains one detector and one recognizer size, so the spec's "small" and "large" model columns do
not apply. Each profile was chosen and measured on the real validation split (ADR-0028); the measured page CER and
throughput are in the ADR and in ``docs/api/README.md``.

- ``fast``: fewer pipeline stages and a cheaper orientation check, for high volume.
- ``balanced`` (default): the configuration release decisions use, and the only one with a confidence calibration.
- ``accurate``: the best reading that was measured, whatever it costs.

Two sets of settings are kept here: ``BEFORE_RC12``, served up to release candidate 12, and ``AFTER_RC12``, chosen for
the time after it (ADR-0028 amendment). **The line** ``PROFILES = ...`` **below is the only place to change** to switch
from one to the other. ``scripts/after_rc.py`` does the steps that belong to the switch.

A setting for a part that is not there is no error. Without word counts (``strataocr models word-counts``) words
are not joined over line ends (``join_line_ends``), and the language model knows only its word lists. Without an active
partner fewer recognizers have a say; strips and the second look still work. Every result names the readers and the word
counts that were used, and warns (``profile_incomplete``) when a profile lacks something it was measured with
(``Profile.partners``, ``Profile.word_counts``).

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
    partners: int = 0  # how many recognizers read along when it was measured, and whether there were word counts
    word_counts: bool = False


def _by_name(*profiles: Profile) -> dict[str, Profile]:
    return {p.name: p for p in profiles}


_FAST = Profile(
    "fast",
    "High volume: no layout model (geometric reading order, rule-based tables), orientation checked only "
    "along the axis the word boxes suggest, one recognizer only.",
    {"use_layout": False, "orientation_candidates": "axis", "table_reader": "rules", "use_partner": False},
)

BEFORE_RC12 = _by_name(
    _FAST,
    Profile("balanced", "Default. The configuration used for every published evaluation.", {}),
    Profile(
        "accurate",
        "Quality-critical: every word is also read at two more crop paddings and the highest-scoring reading "
        "is kept (recognition test-time augmentation). About 3x the time of balanced.",
        {"rec_tta_pads": (0.10, 0.20)},
    ),
)

# Real validation, page CER on references 0.3.0 (rec-v20-wide, RC11 partner, third reader rec-v19-wide, word counts
# old-books-v2): two readers 0.0470; with strips 0.0442; three readers and the second look 0.0453; these and strips
# 0.0439; and joined line ends 0.0423. Joined line ends with two readers and strips: 0.0429, worked out from the stored
# reading, not read. Not measured: ``accurate`` with two readers, and RC12's own models.
# The page rules (ADR-0045: marks that are no text, spaces, drawn lines) on top of the best setup: 0.0423 -> 0.0404,
# -0.0019 [-0.0033, -0.0010], nine languages better, none worse. Not measured with two readers.
# Marks beside a word (``loose_marks``) on top of that: 0.0404 -> 0.0398, -0.0006 [-0.0009, -0.0004], none worse.
# ``balanced`` itself (2026-12-30, rec-v22-strips, RC11 partner): 0.0394, ``accurate`` 0.0391: within noise.
_PAGE_RULES: dict[str, Any] = {"join_line_ends": 6.0, "stray_mark_score": 0.7, "word_spaces": 5.0,
                               "drawn_rule_height": 2.0, "loose_marks": 3.0}

AFTER_RC12 = _by_name(
    _FAST,  # one reader, no strips, no second look: the same work per page as before
    # Strips bring most of the gain (-0.0028) for one more pass of the main recognizer. A third reader and the second
    # look on top of them: -0.0003 [-0.0010, +0.0004], so within noise, for a lot more work.
    Profile(
        "balanced",
        "Default. The recognizer and one partner read every word, and the recognizer also reads strips of neighbouring "
        "words. Words printed over a line end are joined in the running text; borders, dirt and wrong spaces are "
        "cleaned up, and marks printed beside a word are read with it.",
        {"max_partners": 1, "strip_words": 6, **_PAGE_RULES},
        partners=1, word_counts=True,
    ),
    # The other crop paddings (rec_tta_pads) are gone: nobody measured them together with strips and more readers.
    Profile(
        "accurate",
        "Quality-critical: like balanced, but a third recognizer reads along too, and all of them read uncertain words "
        "again from a wider crop.",
        {"strip_words": 6, "second_look_pad": 0.3, "second_look_max_score": 0.9, **_PAGE_RULES},
        partners=2, word_counts=True,
    ),
)

# THE SWITCH: AFTER_RC12 here serves the new settings everywhere (API, command line, evaluations). Fit the calibration
# in the same step, it is only valid for the settings it was fitted on: scripts/after_rc.py.
PROFILES: dict[str, Profile] = BEFORE_RC12


def missing_parts(name: str, partners: int, word_counts: bool) -> list[str]:
    """What the profile ``name`` was measured with and a pipeline with ``partners`` recognizers that read along, and
    with or without ``word_counts``, does not have. Empty for unknown names."""
    p = PROFILES.get(name)
    if p is None:
        return []
    out = []
    if partners < p.partners:
        out.append(f"{p.partners - partners} of {p.partners} partner recognizer(s)")
    if p.word_counts and not word_counts:
        out.append("word counts")
    return out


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
