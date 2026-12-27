"""Capture runtime environment and source revision for provenance records."""

from __future__ import annotations

import json
import os
import platform
import subprocess  # noqa: S404 - fixed argv, no shell
import sys
from pathlib import Path

from strataocr import __version__
from strataocr.core.errors import ValidationFailed

# Set by a release build for its trainings: the commit their code must be (ADR-0019).
EXPECTED_COMMIT = "STRATAOCR_EXPECTED_COMMIT"
GIT_TIMEOUT_S = 60  # on a busy host a status takes seconds, and "unknown" would make a finished training unreleasable


def git_commit(repo: str | Path | None = None) -> str:
    """Return the current Git commit (with ``-dirty`` suffix) or ``"unknown"``."""
    cwd = str(repo) if repo else str(Path(__file__).resolve().parents[2])
    try:
        sha = subprocess.run(  # noqa: S603,S607
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=GIT_TIMEOUT_S, check=True
        ).stdout.strip()
        dirty = subprocess.run(  # noqa: S603,S607
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=True,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_commits(run_dir: Path) -> list[str]:
    """The commits a training run has been worked on with: the ones its ``environment.json`` names, then today's.

    Call it when training starts or resumes. At the end of a run the checkout may already be at another commit, while
    the process still runs the code it was started with."""
    seen: list[str] = []
    try:
        env = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
        seen = env.get("git_commits") or [env["git_commit"]]
    except (OSError, ValueError, KeyError):
        pass  # a new run
    now = git_commit()
    wanted = os.environ.get(EXPECTED_COMMIT)
    if wanted and {*seen, now} != {wanted}:
        raise ValidationFailed(f"a release needs one clean commit: expected {wanted}, found {', '.join([*seen, now])}")
    return seen if now in seen else [*seen, now]


def one_commit(commits: list[str]) -> str:
    """The commit that weights come from, for provenance. Weights made with more than one version of the code cannot be
    made again from a commit, so they count as ``-dirty``."""
    if "unknown" in commits:
        return "unknown"
    return commits[0] if len(commits) == 1 else commits[0].removesuffix("-dirty") + "-dirty"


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
