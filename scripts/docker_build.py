"""Build the container image, smoke-test it, and record verifiable evidence for release gate P6.

The evidence names the exact Dockerfile and dependency lock it was built from (SHA-256), so the gate can tell when the
evidence is stale. The smoke test runs the image the way it is deployed (non-root, read-only root filesystem) and checks
that it serves ``/health/live``, uses CPU-only torch, has the MFA crypto library and ships no build tools.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess  # noqa: S404 - fixed argv
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "deployment/docker/Dockerfile"
LOCK = ROOT / "deployment/docker/requirements-docker.lock"
IMAGE = "strataocr:local"
EVIDENCE = ROOT / "benchmarks/reports/docker-build.json"
CONTAINER_TMP = "/tmp"  # noqa: S108 - tmpfs mount point inside the container, not a host temp file

PROBE = r"""
import importlib.util, json, os, torch, cryptography, strataocr
print(json.dumps({
    "uid": os.getuid(),
    "torch": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "cryptography": cryptography.__version__,
    "build_tools_present": [m for m in ("wheel", "pip_tools") if importlib.util.find_spec(m)],
}))
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def docker(*args: str, check: bool = True) -> str:
    proc = subprocess.run(["docker", *args], cwd=ROOT, capture_output=True, text=True)  # noqa: S603,S607
    if check and proc.returncode != 0:
        raise RuntimeError(f"docker {args[0]} failed: {proc.stderr[-1500:]}")
    return proc.stdout.strip()


def smoke_test() -> dict:
    probe = json.loads(docker("run", "--rm", "--read-only", "--tmpfs", CONTAINER_TMP, "--network", "none", IMAGE,
                              "python", "-c", PROBE).splitlines()[-1])
    name = f"strataocr-smoke-{int(time.time())}"
    docker("run", "-d", "--name", name, "--read-only", "--tmpfs", CONTAINER_TMP, "-p", "127.0.0.1::8765", IMAGE)
    live = False
    try:
        port = docker("port", name, "8765").splitlines()[0].rsplit(":", 1)[1]
        deadline = time.time() + 60
        while time.time() < deadline and not live:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v1/health/live", timeout=3) as r:  # noqa: S310
                    live = r.status == 200
            except OSError:
                time.sleep(1)
    finally:
        docker("rm", "-f", name, check=False)
    passed = (live and probe["uid"] != 0 and probe["torch"].endswith("+cpu") and not probe["cuda_available"]
              and not probe["build_tools_present"])
    return {"passed": passed, "health_live": live, "read_only_rootfs": True, **probe}


def main() -> int:
    t0 = time.time()
    cmd = ["docker", "build", "-f", "deployment/docker/Dockerfile", "-t", IMAGE, "."]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)  # noqa: S603,S607
    if proc.returncode != 0:
        print(proc.stderr[-2000:], file=sys.stderr)
        return proc.returncode
    build_seconds = round(time.time() - t0, 1)
    image_id = docker("image", "inspect", "-f", "{{.Id}}", IMAGE)
    user = docker("image", "inspect", "-f", "{{.Config.User}}", IMAGE)
    if user in ("", "root", "0"):
        print("image runs as root; refusing to record evidence", file=sys.stderr)
        return 1
    base = re.search(r"^ARG BASE_IMAGE=(\S+)", DOCKERFILE.read_text(encoding="utf-8"), re.M)
    smoke = smoke_test()
    out = {"created_at": datetime.now(UTC).isoformat(), "image": IMAGE, "image_id": image_id, "runtime_user": user,
           "build_seconds": build_seconds, "command": " ".join(cmd), "base_image": base.group(1) if base else None,
           "dockerfile_sha256": sha256(DOCKERFILE), "lock_sha256": sha256(LOCK), "smoke": smoke}
    print(json.dumps(out, indent=2))
    if not smoke["passed"]:
        print("smoke test failed; evidence not recorded", file=sys.stderr)
        return 1
    EVIDENCE.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
