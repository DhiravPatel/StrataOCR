"""Capture runtime environment and source revision for provenance records."""

from __future__ import annotations

import platform
import subprocess  # noqa: S404 - fixed argv, no shell
import sys
from pathlib import Path

from strataocr import __version__


def git_commit(repo: str | Path | None = None) -> str:
    """Return the current Git commit (with ``-dirty`` suffix) or ``"unknown"``."""
    cwd = str(repo) if repo else str(Path(__file__).resolve().parents[2])
    try:
        sha = subprocess.run(  # noqa: S603,S607
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
        dirty = subprocess.run(  # noqa: S603,S607
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def runtime_versions() -> dict[str, str]:
    import numpy
    import PIL
    import torch

    versions = {
        "strataocr": __version__,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "pillow": PIL.__version__,
        "platform": platform.platform(),
    }
    try:
        import cv2

        versions["opencv"] = cv2.__version__
    except ImportError:  # pragma: no cover
        pass
    return versions
