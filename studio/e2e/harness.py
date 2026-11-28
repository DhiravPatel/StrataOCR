#!/usr/bin/env python3
"""End-to-end harness for StrataOCR Studio: real API + real (tiny, experimental) models + real browser.

Usage (from the repository root or ``studio/``)::

    .venv/bin/python studio/e2e/harness.py [--no-build] [--keep] [-- <command ...>]

The default command is ``npx playwright test`` (run in ``studio/``).

What it does:

1. Creates a temporary directory (all writes go there; the repository is only read).
2. Copies the repository's ``artifacts/registry.sqlite`` (opened read-only, via the SQLite backup API)
   and the directories of the *active* model versions into ``<tmp>/artifacts``, drops registry rows for
   non-active versions and rewrites ``artifact_dir`` to the new root.
3. Creates admin, readonly, operator and reviewer API keys in ``<tmp>/data`` with ``strataocr admin create-key``,
   and an admin user with a generated one-time password (``strataocr admin create-user --generate-password``) for the
   password sign-in journeys.
4. Starts ``strataocr serve`` on a free loopback port (CPU device) and waits for ``/health/ready``.
5. Builds Studio (``npm run build``) unless ``--no-build``, and serves ``dist/`` with ``vite preview`` on
   a free port, proxying ``/api`` to the API via ``STRATAOCR_API_URL``.
6. Writes ``<tmp>/e2e-state.json`` (mode 0600: base URL, API URL, keys, admin username/password) and runs the
   command with ``STRATAOCR_E2E_STATE`` pointing at it.
7. Stops both servers and deletes the temporary directory (kept with ``--keep`` or when the command fails).
"""
# ruff: noqa: S603, S607  (fixed local developer commands: strataocr CLI, npm/npx; no untrusted input)

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

STUDIO = Path(__file__).resolve().parent.parent
REPO = STUDIO.parent
SRC_ARTIFACTS = REPO / "artifacts"
CLI = REPO / ".venv" / "bin" / "strataocr"


def log(msg: str) -> None:
    print(f"[e2e-harness] {msg}", flush=True)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def prepare_artifacts(dst: Path) -> list[tuple[str, str]]:
    """Copy the registry and active model directories into ``dst`` (source opened read-only)."""
    src_db = SRC_ARTIFACTS / "registry.sqlite"
    if not src_db.is_file():
        raise SystemExit(f"no model registry at {src_db}; train/register models first")
    dst.mkdir(parents=True)
    dst_db = dst / "registry.sqlite"
    src = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)
    out = sqlite3.connect(dst_db)
    try:
        src.backup(out)
    finally:
        src.close()
    try:
        active = out.execute("SELECT family, version FROM active_models").fetchall()
        if not active:
            raise SystemExit("the repository registry has no active models")
        rows = out.execute("SELECT family, version, artifact_dir FROM model_versions").fetchall()
        keep = set(active)
        old_root = str(SRC_ARTIFACTS.resolve())
        new_root = str(dst.resolve())
        for family, version, artifact_dir in rows:
            if (family, version) not in keep:
                out.execute("DELETE FROM model_versions WHERE family=? AND version=?", (family, version))
                continue
            src_dir = Path(artifact_dir).resolve()
            if not src_dir.is_relative_to(old_root) or not src_dir.is_dir():
                raise SystemExit(f"active model directory missing or outside artifacts/: {family}@{version}")
            target = Path(new_root) / src_dir.relative_to(old_root)
            shutil.copytree(src_dir, target)
            out.execute(
                "UPDATE model_versions SET artifact_dir=? WHERE family=? AND version=?",
                (str(target), family, version),
            )
        out.commit()
    finally:
        out.close()
    return active


def create_key(data_dir: Path, role: str, name: str) -> str:
    res = subprocess.run(
        [str(CLI), "--json", "admin", "create-key", "--workspace", "default", "--role", role, "--name", name,
         "--data-dir", str(data_dir)],
        check=True, capture_output=True, text=True,
    )
    key = json.loads(res.stdout)["key"]
    if not key.startswith("sk_strata_"):
        raise SystemExit("unexpected create-key output")
    return key


def create_user(data_dir: Path, role: str, username: str) -> str:
    """Create a user with a server-generated password and return that password (only kept in the 0600 state file)."""
    res = subprocess.run(
        [str(CLI), "--json", "admin", "create-user", "--workspace", "default", "--username", username, "--role", role,
         "--generate-password", "--data-dir", str(data_dir)],
        check=True, capture_output=True, text=True,
    )
    out = json.loads(res.stdout)
    if out.get("username") != username or not out.get("password"):
        raise SystemExit("unexpected create-user output")
    return str(out["password"])


def wait_http(url: str, timeout_s: float, proc: subprocess.Popen, what: str) -> None:
    deadline = time.monotonic() + timeout_s
    last = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"{what} exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:  # noqa: S310 (loopback URL we built)
                if r.status == 200:
                    return
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
        except OSError as e:
            last = str(e)
        time.sleep(0.5)
    raise SystemExit(f"{what} not ready after {timeout_s}s ({last})")


def stop(proc: subprocess.Popen | None, what: str) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
    log(f"stopped {what}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-build", action="store_true", help="reuse an existing studio/dist")
    ap.add_argument("--keep", action="store_true", help="keep the temporary directory (logs, data)")
    ap.add_argument("command", nargs=argparse.REMAINDER, help="command to run (after --)")
    args = ap.parse_args()
    cmd = [c for c in args.command if c != "--"] or ["npx", "playwright", "test"]

    if not CLI.is_file():
        raise SystemExit(f"{CLI} not found; run `make install` first")
    tmp = Path(tempfile.mkdtemp(prefix="strataocr-e2e-"))
    log(f"temp dir: {tmp}")
    api_proc: subprocess.Popen | None = None
    web_proc: subprocess.Popen | None = None
    logs = []
    keep_on_failure = False
    try:
        active = prepare_artifacts(tmp / "artifacts")
        log("active models: " + ", ".join(f"{f}@{v}" for f, v in active))
        data = tmp / "data"
        admin_key = create_key(data, "admin", "e2e-admin")
        readonly_key = create_key(data, "readonly", "e2e-readonly")
        operator_key = create_key(data, "operator", "e2e-operator")  # annotation author
        reviewer_key = create_key(data, "reviewer", "e2e-reviewer")  # a different actor approves (four-eyes)
        admin_user = "e2e-root"
        admin_password = create_user(data, "admin", admin_user)

        api_port = free_port()
        env = dict(os.environ)
        env.update({
            "STRATAOCR_DEVICE": "cpu",           # leave the GPU to other work; tiny models are fast on CPU
            "STRATAOCR_WORKERS": "1",
            "STRATAOCR_RENDER_CONCURRENCY": "1",
            "STRATAOCR_RATE_LIMIT_PER_MINUTE": "1200",  # a whole suite shares one key per role
            "STRATAOCR_DATASETS_ROOT": str(tmp / "datasets"),
            "OMP_NUM_THREADS": env.get("OMP_NUM_THREADS", "2"),
            "PYTHONUNBUFFERED": "1",
        })
        env.pop("STRATAOCR_CORS_ORIGINS", None)
        api_log = open(tmp / "api.log", "w")  # noqa: SIM115
        logs.append(api_log)
        api_proc = subprocess.Popen(
            [str(CLI), "--artifacts", str(tmp / "artifacts"), "serve", "--host", "127.0.0.1", "--port", str(api_port),
             "--data-dir", str(data)],
            cwd=tmp, env=env, stdout=api_log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        api_url = f"http://127.0.0.1:{api_port}"
        wait_http(f"{api_url}/api/v1/health/ready", 120, api_proc, "API")
        log(f"API ready at {api_url}")

        if not args.no_build:
            log("building Studio (npm run build)")
            subprocess.run(["npm", "run", "build"], cwd=STUDIO, check=True, stdout=subprocess.DEVNULL)
        elif not (STUDIO / "dist" / "index.html").is_file():
            raise SystemExit("studio/dist missing; run without --no-build")

        web_port = free_port()
        web_env = dict(os.environ, STRATAOCR_API_URL=api_url)
        web_log = open(tmp / "preview.log", "w")  # noqa: SIM115
        logs.append(web_log)
        web_proc = subprocess.Popen(
            ["npx", "vite", "preview", "--host", "127.0.0.1", "--port", str(web_port), "--strictPort"],
            cwd=STUDIO, env=web_env, stdout=web_log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        base_url = f"http://127.0.0.1:{web_port}"
        wait_http(f"{base_url}/", 60, web_proc, "vite preview")
        wait_http(f"{base_url}/api/v1/health/live", 30, web_proc, "vite preview proxy")
        log(f"Studio at {base_url} (proxy /api -> {api_url})")

        state = tmp / "e2e-state.json"
        state.write_text(json.dumps({
            "baseURL": base_url,
            "apiURL": api_url,
            "adminKey": admin_key,
            "readonlyKey": readonly_key,
            "operatorKey": operator_key,
            "reviewerKey": reviewer_key,
            "adminUser": admin_user,
            "adminPassword": admin_password,
            "tmpDir": str(tmp),
        }))
        state.chmod(0o600)
        log("running: " + " ".join(cmd))
        rc = subprocess.run(cmd, cwd=STUDIO, env=dict(os.environ, STRATAOCR_E2E_STATE=str(state))).returncode
        if rc != 0:
            keep_on_failure = True
            log(f"command failed ({rc}); API log tail:")
            api_log.flush()
            print("".join((tmp / "api.log").read_text().splitlines(keepends=True)[-40:]), flush=True)
        return rc
    finally:
        stop(web_proc, "vite preview")
        stop(api_proc, "API")
        for f in logs:
            f.close()
        if args.keep or keep_on_failure:
            log(f"kept {tmp} (api.log, preview.log, playwright/ traces)")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
