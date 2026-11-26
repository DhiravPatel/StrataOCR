"""Fail-closed dataset license policy (see docs/data-governance/license-policy.md).

Usage purposes:
- ``training-commercial`` (default): data may train models whose weights StrataOCR may
  redistribute for any purpose. Requires verified license, commercial use allowed and
  weight redistribution allowed.
- ``training-research``: research-only models. Requires verified license; commercial use may be
  prohibited, but never *unknown*. Resulting artifacts must be labeled research-only.
- ``evaluation``: held-out evaluation only. Requires verified license; never feeds training.

Anything UNVERIFIED, unknown, or missing evidence is rejected for every purpose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from strataocr.data.manifest import DatasetManifest, Permission

Purpose = Literal["training-commercial", "training-research", "evaluation"]

# Licenses we know how to reason about. Anything else must be reviewed and added via ADR.
KNOWN_PERMISSIVE = {
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "Apache-2.0",
    "MIT",
    "BSD-3-Clause",
    "OFL-1.1",
    "LicenseRef-StrataOCR-Synthetic",
}
KNOWN_RESTRICTED = {"CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "CC-BY-NC-ND-4.0", "LicenseRef-Research-Only"}
REJECTED_SPDX = {"", "UNVERIFIED", "UNKNOWN", "NOASSERTION", "NONE"}


@dataclass
class LicenseDecision:
    purpose: Purpose
    allowed: bool
    reasons: list[str] = field(default_factory=list)
    research_only: bool = False

    def to_dict(self) -> dict:
        return {
            "purpose": self.purpose,
            "allowed": self.allowed,
            "reasons": list(self.reasons),
            "research_only": self.research_only,
        }


def evaluate_license(manifest: DatasetManifest, purpose: Purpose = "training-commercial") -> LicenseDecision:
    lic = manifest.license
    reasons: list[str] = []
    spdx = lic.spdx.strip()

    if spdx.upper() in REJECTED_SPDX:
        reasons.append(f"license is {spdx or 'missing'}: unverified data is blocked")
    elif spdx not in KNOWN_PERMISSIVE and spdx not in KNOWN_RESTRICTED:
        reasons.append(f"license {spdx!r} is not in the reviewed license list; add it via ADR before use")
    if not lic.verified:
        reasons.append("license.verified is false")
    if not (lic.evidence or lic.license_url):
        reasons.append("no license evidence or license_url recorded")
    if lic.verified and not (lic.verified_by and lic.verified_on):
        reasons.append("verified license must record verified_by and verified_on")
    if manifest.privacy.contains_personal_data is None:
        reasons.append("privacy.contains_personal_data is unknown")
    elif manifest.privacy.contains_personal_data and manifest.privacy.consent_status != "obtained":
        reasons.append("dataset contains personal data without recorded consent")

    research_only = False
    if purpose == "training-commercial":
        if lic.commercial_use != Permission.allowed:
            reasons.append(f"commercial_use is {lic.commercial_use.value}")
        if lic.model_weights_redistribution != Permission.allowed:
            reasons.append(f"model_weights_redistribution is {lic.model_weights_redistribution.value}")
        if spdx in KNOWN_RESTRICTED:
            reasons.append(f"{spdx} is restricted (non-commercial/research-only)")
    elif purpose == "training-research":
        if lic.commercial_use == Permission.unknown:
            reasons.append("commercial_use is unknown; research training still requires known terms")
        if lic.derivatives == Permission.prohibited:
            reasons.append("derivatives prohibited: models are derivatives")
        research_only = lic.commercial_use != Permission.allowed or spdx in KNOWN_RESTRICTED
    elif purpose == "evaluation":
        pass
    else:  # pragma: no cover - guarded by Literal
        reasons.append(f"unknown purpose {purpose}")

    return LicenseDecision(purpose=purpose, allowed=not reasons, reasons=reasons, research_only=research_only)
