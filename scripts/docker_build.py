"""Build the container image and record verifiable evidence for release gate P6."""

from __future__ import annotations

import json
import subprocess  # noqa: S404 - fixed argv
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    t0 = time.time()
    cmd = ["docker", "build", "-f", "deployment/docker/Dockerfile", "-t", "strataocr:local", "."]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)  # noqa: S603,S607
    if proc.returncode != 0:
        print(proc.stderr[-2000:], file=sys.stderr)
        return proc.returncode
    image_id = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", "strataocr:local"],  # noqa: S603,S607
                              capture_output=True, text=True, check=True).stdout.strip()
    user = subprocess.run(["docker", "image", "inspect", "-f", "{{.Config.User}}", "strataocr:local"],  # noqa: S603,S607
                          capture_output=True, text=True, check=True).stdout.strip()
    out = {"created_at": datetime.now(UTC).isoformat(), "image": "strataocr:local", "image_id": image_id,
           "runtime_user": user, "build_seconds": round(time.time() - t0, 1), "command": " ".join(cmd)}
    if user in ("", "root", "0"):
        print("image runs as root; refusing to record evidence", file=sys.stderr)
        return 1
    (ROOT / "benchmarks/reports/docker-build.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
