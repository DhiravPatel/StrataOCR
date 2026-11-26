"""Docs check: required project files exist and relative markdown links resolve."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "README.md", "LICENSE", "CLAUDE.md", "IMPLEMENTATION_STATUS.md", "TASKS.md", "NEXT_SESSION.md",
    "REQUIREMENTS_TRACEABILITY.md", "ARCHITECTURE.md", "SECURITY.md", "CONTRIBUTING.md",
    "docs/security/threat-model.md", "docs/data-governance/license-policy.md",
]
LINK = re.compile(r"\[[^\]]*\]\(([^)#\s]+)(?:#[^)]*)?\)")


def main() -> int:
    problems = [f"missing required file: {r}" for r in REQUIRED if not (ROOT / r).is_file()]
    adrs = sorted((ROOT / "docs/decisions").glob("ADR-*.md"))
    if len(adrs) < 14:
        problems.append(f"expected >= 14 ADRs, found {len(adrs)}")
    for md in [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md")]:
        for target in LINK.findall(md.read_text(encoding="utf-8")):
            if "://" in target or target.startswith("mailto:"):
                continue
            if not (md.parent / target).exists():
                problems.append(f"{md.relative_to(ROOT)}: broken link -> {target}")
    for p in problems:
        print(p)
    print(f"docs-check: {'OK' if not problems else f'{len(problems)} problem(s)'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
