"""Write or check the committed OpenAPI document ``docs/api/openapi.json`` (spec v2 §16.4).

The document is generated from the FastAPI app (no server, no worker processes, no models) and written with sorted
keys, so it is byte-stable. Every committed version must have a note in ``docs/api/README.md`` under
"OpenAPI changelog" that names the first 12 hex digits of its SHA-256: an API change cannot land silently.

    python scripts/export_openapi.py            # regenerate docs/api/openapi.json, print its hash
    python scripts/export_openapi.py --check    # exit 1 if stale or without a changelog note
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "api" / "openapi.json"
README = ROOT / "docs" / "api" / "README.md"


def generate() -> bytes:
    sys.path.insert(0, str(ROOT))
    from strataocr.api.app import create_app
    from strataocr.api.settings import Settings

    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(Settings(data_dir=Path(tmp) / "var", artifacts=Path(tmp) / "artifacts", device="cpu"))
        doc = app.openapi()
    return (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def short_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


def check(data: bytes) -> list[str]:
    problems = []
    if not OUT.is_file() or OUT.read_bytes() != data:
        problems.append(f"{OUT.relative_to(ROOT)} is stale: run `make openapi` and commit it")
    note = f"`{short_hash(data)}`"
    if note not in README.read_text(encoding="utf-8"):
        problems.append(f"docs/api/README.md 'OpenAPI changelog' has no note for {note}: describe the API change")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    data = generate()
    if args.check:
        problems = check(data)
        for p in problems:
            print(f"openapi: {p}", file=sys.stderr)
        return 1 if problems else 0
    OUT.write_bytes(data)
    print(f"wrote {OUT.relative_to(ROOT)} (sha256 {short_hash(data)}…); add a changelog note in docs/api/README.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
