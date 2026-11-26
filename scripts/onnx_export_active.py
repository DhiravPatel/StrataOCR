"""Export every active registered model to ONNX and verify parity (exit 1 if any export fails parity)."""

from __future__ import annotations

import sys
from pathlib import Path

from strataocr.registry.onnx_export import export_onnx
from strataocr.registry.registry import ModelRegistry


def main() -> int:
    failed = 0
    for entry in ModelRegistry("artifacts").list():
        if not entry["active"]:
            continue
        rep = export_onnx(Path(entry["artifact_dir"]))
        print(f"{entry['family']}@{entry['version']}: parity {'PASSED' if rep['passed'] else 'FAILED'}")
        failed += int(not rep["passed"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
