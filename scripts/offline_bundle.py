"""Build an offline installation bundle for a Linux host (T-026, spec §11 "offline deployment").

The bundle contains everything needed on a machine without network access:
- ``wheelhouse/``: every Python wheel of ``deployment/docker/requirements-docker.lock`` for the target platform,
  downloaded with ``pip --require-hashes`` (so each file matches a hash in the lock);
- ``requirements.lock``: that lock, used again at install time with ``--require-hashes``;
- ``strataocr-src.tar``: the source tree (``git ls-files``; a dirty tree needs ``--allow-dirty``, which is recorded);
- ``assets/fonts/``: the SHA-pinned fonts (needed only for synthetic data generation);
- ``artifacts/``: a verified model bundle (``strataocr models bundle``: active models, relocatable registry);
- ``smoke/sample.png``: a synthetic page for the post-install OCR check;
- ``install.sh`` and ``SHA256SUMS`` + ``OFFLINE_MANIFEST.json``.

Usage: python scripts/offline_bundle.py --platform linux-aarch64 --out dist/strataocr-offline-linux-aarch64
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess  # noqa: S404 - fixed argv
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "deployment/docker/requirements-docker.lock"
SAMPLE = ROOT / "datasets/synthetic/strata-synth-pages-smoke/images/test/test-000000.png"
PLATFORMS = {  # pip --platform tags accepted for each target (manylinux generations used by the locked wheels)
    "linux-aarch64": ["manylinux_2_28_aarch64", "manylinux_2_17_aarch64", "manylinux2014_aarch64", "linux_aarch64"],
    "linux-x86_64": ["manylinux_2_28_x86_64", "manylinux_2_17_x86_64", "manylinux2014_x86_64", "linux_x86_64"],
}

INSTALL_SH = r"""#!/bin/sh
# StrataOCR offline install. Needs: python3.13 (with venv) on the target. No network access is used.
# Usage: sh install.sh [PREFIX]   (default /opt/strataocr)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
PREFIX=${1:-/opt/strataocr}
cd "$HERE"
echo "[1/6] verifying bundle checksums"
if command -v sha256sum >/dev/null 2>&1; then sha256sum -c --quiet SHA256SUMS
else shasum -a 256 -c --quiet SHA256SUMS; fi
echo "[2/6] creating virtual environment in $PREFIX/venv"
mkdir -p "$PREFIX"
python3.13 -m venv "$PREFIX/venv"
PIP="$PREFIX/venv/bin/pip"
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
echo "[3/6] installing locked dependencies (hash-checked, no index)"
"$PIP" install --find-links "$HERE/wheelhouse" --require-hashes --no-deps --only-binary=:all: \
  -r "$HERE/requirements.lock"
echo "[4/6] installing StrataOCR"
rm -rf "$PREFIX/src" && mkdir -p "$PREFIX/src"
tar -xf "$HERE/strataocr-src.tar" -C "$PREFIX/src"
"$PIP" install --no-deps --no-build-isolation "$PREFIX/src"
"$PIP" uninstall -y wheel >/dev/null
"$PIP" check
echo "[5/6] installing fonts and models"
mkdir -p "$PREFIX/assets"
rm -rf "$PREFIX/assets/fonts" "$PREFIX/artifacts"
cp -R "$HERE/assets/fonts" "$PREFIX/assets/fonts"
cp -R "$HERE/artifacts" "$PREFIX/artifacts"
echo "[6/6] verifying the model bundle"
if [ -n "${STRATAOCR_TRUSTED_KEYS:-}" ]; then
  "$PREFIX/venv/bin/strataocr" models verify-bundle "$PREFIX/artifacts" --trusted-keys "$STRATAOCR_TRUSTED_KEYS"
else
  echo "WARNING: STRATAOCR_TRUSTED_KEYS not set: the bundle signature is not checked"
  "$PREFIX/venv/bin/strataocr" models verify-bundle "$PREFIX/artifacts"
fi
echo "installed. Serve with: $PREFIX/venv/bin/strataocr --artifacts $PREFIX/artifacts serve --data-dir $PREFIX/data"
"""


def run(*cmd: str) -> str:
    return subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True).stdout  # noqa: S603


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--platform", choices=sorted(PLATFORMS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--allow-dirty", action="store_true", help="package uncommitted changes (recorded in the manifest)")
    ap.add_argument("--sign-key", help="Ed25519 private key (PEM) to sign the model bundle (ADR-0025)")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    if out.exists() and any(out.iterdir()):
        print(f"{out} is not empty", file=sys.stderr)
        return 2
    commit = run("git", "rev-parse", "HEAD").strip()
    dirty = bool(run("git", "status", "--porcelain").strip())
    if dirty and not args.allow_dirty:
        print("working tree has uncommitted changes; commit first or pass --allow-dirty", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)

    # 1. wheels for the target platform, each checked against the lock's hashes while downloading
    plat_args = [a for tag in PLATFORMS[args.platform] for a in ("--platform", tag)]
    subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "--require-hashes", "--only-binary=:all:",  # noqa: S603
                    "--python-version", "3.13", "--implementation", "cp", *plat_args,
                    "--index-url", "https://pypi.org/simple", "--extra-index-url", "https://download.pytorch.org/whl/cpu",
                    "-r", str(LOCK), "-d", str(out / "wheelhouse")], cwd=ROOT, check=True)
    shutil.copy2(LOCK, out / "requirements.lock")

    # 2. source tree (tracked files, plus untracked non-ignored ones when packaging a dirty tree)
    files = run("git", "ls-files", "-z", *(["-co", "--exclude-standard"] if dirty else [])).split("\0")
    with tarfile.open(out / "strataocr-src.tar", "w") as tar:
        keep = (f for f in files if f and (ROOT / f).is_file() and not f.startswith(("studio/", "datasets/")))
        for rel in sorted(keep):
            tar.add(ROOT / rel, arcname=rel, recursive=False)

    # 3. fonts (already SHA-pinned by configs/fonts/inventory.yaml), models, smoke sample, installer
    shutil.copytree(ROOT / "assets/fonts", out / "assets/fonts")
    from strataocr.registry.bundle import create_bundle

    models = create_bundle(ROOT / args.artifacts, out / "artifacts")["models"]
    signed_by = None
    if args.sign_key:
        from strataocr.registry.signing import sign_bundle

        signed_by = sign_bundle(out / "artifacts", args.sign_key)["key_id"]
    (out / "smoke").mkdir()
    shutil.copy2(SAMPLE, out / "smoke/sample.png")
    (out / "install.sh").write_text(INSTALL_SH, encoding="utf-8")
    (out / "install.sh").chmod(0o755)

    sums = {p.relative_to(out).as_posix(): sha256(p) for p in sorted(out.rglob("*")) if p.is_file()}
    (out / "SHA256SUMS").write_text("".join(f"{h}  {rel}\n" for rel, h in sums.items()), encoding="utf-8")
    manifest = {"created_at": datetime.now(UTC).isoformat(timespec="seconds"), "platform": args.platform,
                "python": "3.13", "source_commit": commit, "source_dirty": dirty,
                "lock_sha256": sha256(LOCK), "wheels": len(list((out / "wheelhouse").glob("*.whl"))),
                "models": models, "models_signed_by": signed_by, "files": len(sums),
                "bytes": sum(p.stat().st_size for p in out.rglob("*") if p.is_file())}
    (out / "OFFLINE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
