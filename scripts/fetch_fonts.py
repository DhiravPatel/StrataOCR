"""Download the approved OFL fonts listed in configs/fonts/inventory*.yaml and verify SHA-256 pins."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    # Every inventory (inventory.yaml, inventory-v2.yaml, ...); a file listed in several must have one pin.
    fonts: dict[str, dict] = {}
    for inv_path in sorted((ROOT / "configs/fonts").glob("inventory*.yaml")):
        for f in yaml.safe_load(inv_path.read_text(encoding="utf-8"))["fonts"]:
            if f["file"] in fonts and fonts[f["file"]]["sha256"] != f["sha256"]:
                print(f"CONFLICTING PINS for {f['file']} in {inv_path.name}", file=sys.stderr)
                return 1
            fonts[f["file"]] = f
    inv = {"fonts": list(fonts.values())}
    out = ROOT / "assets/fonts"
    out.mkdir(parents=True, exist_ok=True)
    bad = 0
    for f in inv["fonts"]:
        path = out / f["file"]
        if not path.exists():
            print(f"downloading {f['file']}")
            with urllib.request.urlopen(f["source_url"], timeout=60) as r:  # noqa: S310 - pinned https URLs
                data = r.read()
            path.write_bytes(data)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != f["sha256"]:
            print(f"CHECKSUM MISMATCH {f['file']}: {digest}", file=sys.stderr)
            path.unlink()
            bad += 1
    print(f"{len(inv['fonts']) - bad}/{len(inv['fonts'])} fonts verified")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
