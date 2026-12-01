"""Exercise both deployment paths in real containers and record evidence (T-026, spec §11).

1. ``offline``: install an offline bundle (``scripts/offline_bundle.py``) inside the pinned base image with
   ``--network none``, then OCR the bundled sample page with the bundled models.
2. ``compose``: ``docker compose up --wait`` with the model bundle mounted read-only, create an API key in the
   container, upload a page, run a real OCR job through the worker, fetch the result, and check that ``/artifacts``
   is not writable.

Writes ``benchmarks/reports/deploy-smoke.json``. Needs a running container runtime (see CLAUDE.md: colima).
Usage: python scripts/deploy_smoke.py --offline-bundle dist/strataocr-offline-linux-aarch64 \
           --model-bundle dist/model-bundle
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import subprocess  # noqa: S404 - fixed argv
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPOSE_FILE = str(ROOT / "deployment/compose/docker-compose.yml")
COMPOSE = ["docker", "compose", "-f", COMPOSE_FILE, "-p", "strataocr-smoke"]
EVIDENCE = ROOT / "benchmarks/reports/deploy-smoke.json"
PROBE = r"""
import json, sys
d = json.load(open("/tmp/out.json")); d = d.get("data", d)
lines = [ln for p in d["pages"] for b in p.get("blocks", []) for ln in b.get("lines", [])]
chars = sum(len(ln.get("text", "")) for ln in lines)
print(json.dumps({"pages": len(d["pages"]), "lines": len(lines), "chars": chars}))
"""


def sh(cmd: list[str], env: dict | None = None, check: bool = True,
       timeout: float = 3600) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env, timeout=timeout)  # noqa: S603
    if check and p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:4])} ... failed ({p.returncode}): {p.stderr[-1500:]}")
    return p


def base_image() -> str:
    m = re.search(r"^ARG BASE_IMAGE=(\S+)", (ROOT / "deployment/docker/Dockerfile").read_text(), re.M)
    if not m:
        raise RuntimeError("BASE_IMAGE not found in the Dockerfile")
    return m.group(1)


def offline_install(bundle: Path, trusted: Path | None) -> dict:
    t0 = time.time()
    script = ("sh /bundle/install.sh /opt/strataocr > /tmp/install.log 2>&1 || { tail -30 /tmp/install.log; exit 1; }; "
              "/opt/strataocr/venv/bin/strataocr --artifacts /opt/strataocr/artifacts ocr image "
              "/bundle/smoke/sample.png --output /tmp/out.json > /dev/null && "
              "/opt/strataocr/venv/bin/python -c '" + PROBE + "'")
    keys = ["-v", f"{trusted}:/trusted:ro", "-e", "STRATAOCR_TRUSTED_KEYS=/trusted"] if trusted else []
    p = sh(["docker", "run", "--rm", "--network", "none", "-v", f"{bundle}:/bundle:ro", *keys, base_image(),
            "sh", "-c", script], check=False)
    ok = p.returncode == 0
    result = json.loads(p.stdout.strip().splitlines()[-1]) if ok else {"error": (p.stdout + p.stderr)[-1500:]}
    manifest = json.loads((bundle / "OFFLINE_MANIFEST.json").read_text())
    return {"passed": ok and result.get("lines", 0) > 0, "network": "none", "seconds": round(time.time() - t0, 1),
            "signature_required": trusted is not None,
            "bundle": {k: manifest.get(k) for k in ("platform", "source_commit", "source_dirty", "lock_sha256",
                                                    "wheels", "files", "bytes", "models_signed_by")}, "ocr": result}


def api(port: int, method: str, path: str, key: str | None = None, body: bytes | None = None,
        ctype: str | None = None) -> tuple[int, dict]:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/v1{path}", data=body, method=method)  # noqa: S310
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    if ctype:
        req.add_header("Content-Type", ctype)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def compose_smoke(model_bundle: Path, port: int, trusted: Path | None) -> dict:
    env = os.environ | {"STRATAOCR_SECRET_KEY": sh([sys.executable, "-m", "strataocr.cli.main", "admin",
                                                     "secret-keygen"]).stdout.strip().split("=", 1)[1],
                        "STRATAOCR_BUNDLE": str(model_bundle), "STRATAOCR_PORT": str(port),
                        # fit the smoke VM; production keeps the compose defaults (4 CPUs, 6 GB)
                        "STRATAOCR_CPUS": os.environ.get("STRATAOCR_CPUS", "2"),
                        "STRATAOCR_MEMORY": os.environ.get("STRATAOCR_MEMORY", "3g")}
    if trusted:
        env["STRATAOCR_TRUSTED_KEYS_DIR"] = str(trusted)
    out: dict = {"passed": False}
    t0 = time.time()
    try:
        sh([*COMPOSE, "up", "-d", "--wait", "--no-build"], env=env, timeout=600)
        out["healthy_after_s"] = round(time.time() - t0, 1)
        status, ready = api(port, "GET", "/health/ready")
        out["ready"] = {"status": status, "models": (ready.get("data") or {}).get("models"),
                        "bundle_signed_by": (ready.get("data") or {}).get("bundle_signed_by")}
        key = json.loads(sh([*COMPOSE, "exec", "-T", "strataocr", "strataocr", "--json", "admin", "create-key",
                             "--workspace", "smoke", "--role", "operator", "--name", "deploy-smoke", "--data-dir",
                             "/data"], env=env).stdout)["key"]
        boundary = secrets.token_hex(8)
        img = (ROOT / "datasets/synthetic/strata-synth-pages-smoke/images/test/test-000000.png").read_bytes()
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sample.png\"\r\n"
                f"Content-Type: application/octet-stream\r\n\r\n").encode() + img + f"\r\n--{boundary}--\r\n".encode()
        st, doc = api(port, "POST", "/documents", key, body, f"multipart/form-data; boundary={boundary}")
        st2, job = api(port, "POST", "/ocr/jobs", key, json.dumps({"document_id": doc["data"]["id"]}).encode(),
                       "application/json")
        jid, state = job["data"]["id"], None
        deadline = time.time() + 300
        while time.time() < deadline:
            state = api(port, "GET", f"/ocr/jobs/{jid}", key)[1]["data"]["status"]
            if state in ("succeeded", "failed", "cancelled"):
                break
            time.sleep(1)
        st3, res = api(port, "GET", f"/ocr/jobs/{jid}/result", key)
        data = res.get("data") or {}
        lines = [ln for p in data.get("pages", []) for b in p.get("blocks", []) for ln in b.get("lines", [])]
        ro = sh([*COMPOSE, "exec", "-T", "strataocr", "sh", "-c", "touch /artifacts/probe"], env=env, check=False)
        root_fs = sh([*COMPOSE, "exec", "-T", "strataocr", "sh", "-c", "touch /opt/strataocr/probe"], env=env,
                     check=False)
        uid = sh([*COMPOSE, "exec", "-T", "strataocr", "id", "-u"], env=env).stdout.strip()
        out.update({"upload_status": st, "job_create_status": st2, "job_status": state, "result_status": st3,
                    "lines": len(lines), "artifacts_writable": ro.returncode == 0,
                    "root_fs_writable": root_fs.returncode == 0, "uid": int(uid)})
        out["passed"] = (status == 200 and st == 201 and state == "succeeded" and len(lines) > 0
                         and ro.returncode != 0 and root_fs.returncode != 0 and int(uid) != 0
                         and (trusted is None or bool(out["ready"]["bundle_signed_by"])))
    except (RuntimeError, KeyError, ValueError, OSError) as exc:  # recorded, never lost: the report shows the stage
        out["error"] = f"{type(exc).__name__}: {str(exc)[-1500:]}"
    finally:
        sh([*COMPOSE, "down", "-v"], env=env, check=False)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline-bundle", required=True)
    ap.add_argument("--model-bundle", required=True)
    ap.add_argument("--port", type=int, default=18765)
    ap.add_argument("--trusted-keys", help="directory of trusted *.pub keys: require signed bundles in both paths")
    args = ap.parse_args()
    report = {"created_at": datetime.now(UTC).isoformat(timespec="seconds"),
              "docker": sh(["docker", "version", "--format", "{{.Server.Version}} {{.Server.Os}}/{{.Server.Arch}}"])
              .stdout.strip()}
    trusted = Path(args.trusted_keys).resolve() if args.trusted_keys else None
    report["offline_install"] = offline_install(Path(args.offline_bundle).resolve(), trusted)
    print(json.dumps({"offline_install": report["offline_install"]}, indent=2), flush=True)
    report["compose"] = compose_smoke(Path(args.model_bundle).resolve(), args.port, trusted)
    from strataocr.release.gates import DEPLOY_INPUTS

    report["inputs_sha256"] = {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in DEPLOY_INPUTS}
    report["passed"] = report["offline_install"]["passed"] and report["compose"]["passed"]
    print(json.dumps(report, indent=2))
    EVIDENCE.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
