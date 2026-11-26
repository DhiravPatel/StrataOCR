"""Dataset card generation from a manifest plus a fresh validation report."""

from __future__ import annotations

from pathlib import Path

from strataocr.core.io import atomic_write_text
from strataocr.data.manifest import load_manifest
from strataocr.data.validate import validate_dataset


def build_dataset_card(manifest_path: str | Path) -> str:
    m = load_manifest(manifest_path)
    rep = validate_dataset(manifest_path, purpose="training-commercial", verify_images=False).to_dict()
    lic = m.license
    lines = [
        f"# Dataset card: {m.dataset.name}",
        "",
        f"- ID / version: `{m.dataset.id}` v{m.dataset.version}",
        f"- Maintainer: {m.dataset.maintainer}; collected/generated: {m.dataset.collection_date}",
        f"- Origin: {m.origin.type.value} — {m.origin.source_description}",
        f"- Tasks: {', '.join(t.value for t in m.tasks)}; languages: {', '.join(m.languages)}; "
        f"scripts: {', '.join(m.scripts)}",
        f"- Annotation format: {m.annotation.format} v{m.annotation.version}",
        "",
        "## License and permissions",
        f"- License: `{lic.spdx}` (verified: {lic.verified}, by {lic.verified_by} on {lic.verified_on})",
        f"- Evidence: {lic.evidence or lic.license_url}",
        f"- Commercial use: {lic.commercial_use.value}; redistribution: {lic.redistribution.value}; "
        f"derivatives: {lic.derivatives.value}; model weight redistribution: {lic.model_weights_redistribution.value}",
        f"- Components: {'; '.join(lic.components) or 'n/a'}",
        f"- Commercial training allowed by policy: **{rep['license'].get('allowed')}**",
        "",
        "## Privacy",
        f"- Contains personal data: {m.privacy.contains_personal_data}; consent: {m.privacy.consent_status}",
        f"- Notes: {m.privacy.notes or 'n/a'}",
        "",
        "## Splits",
        f"Policy: {m.split_policy.description} (isolate by: {', '.join(m.split_policy.isolate_by)})",
        "",
        "| split | records | code points | graphemes | languages |",
        "|---|---|---|---|---|",
    ]
    for split, s in rep["stats"].get("splits", {}).items():
        langs = ", ".join(f"{k}:{v}" for k, v in sorted(s["languages"].items()))
        lines.append(f"| {split} | {s['records']} | {s['code_points']} | {s['graphemes']} | {langs} |")
    lines += [
        "",
        f"Validation (structure-only for card): {'PASSED' if rep['passed'] else 'FAILED'}, "
        f"{rep['error_count']} errors, {rep['warning_count']} warnings.",
        "",
        "## Known limitations",
        *[f"- {x}" for x in m.known_limitations],
    ]
    return "\n".join(lines) + "\n"


def write_dataset_card(manifest_path: str | Path) -> Path:
    path = Path(manifest_path).parent / "DATASET_CARD.md"
    atomic_write_text(path, build_dataset_card(manifest_path))
    return path
