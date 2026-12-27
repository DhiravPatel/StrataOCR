"""Fake pipelines that run *inside* API worker child processes (test-only).

Selected with ``Settings(worker_pipeline_factory="worker_fakes:<name>")``. They never produce OCR
results; they only hold, crash or fail a worker so supervision can be tested. The module is importable
in the spawned child because multiprocessing passes the parent's ``sys.path`` to it.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from strataocr.core.errors import Cancelled, InputRejected

HANG_S = 600  # far longer than any test waits, also on an overloaded computer
KILLED_WITHIN_S = 150  # so a job that ended by then was killed, not finished


class _Blocking:
    """Cooperative: waits until the job's cancel event is set (never returns a result)."""

    def process_bytes(self, data, *, cancel, **kw):
        cancel.wait(HANG_S)
        raise Cancelled("job cancelled")


class _Stubborn:
    """Ignores cancellation (simulates a long uninterruptible model call)."""

    def process_bytes(self, data, *, cancel, **kw):
        time.sleep(HANG_S)
        raise Cancelled("unreachable")


class _Exploding:
    def process_bytes(self, *a, **kw):
        raise RuntimeError("boom at /Users/secret/path")


class _Crashing:
    """Crashes the child for documents containing a marker; otherwise fails with a structured error."""

    def process_bytes(self, data, *, cancel, **kw):
        if b"CRASH-EXIT" in data:
            os._exit(139)
        if b"CRASH-SEGV" in data:
            os.kill(os.getpid(), signal.SIGSEGV)
            time.sleep(5)
        raise InputRejected(f"fake pipeline rejected input (pid {os.getpid()})")


class _Spinning:
    """Burns CPU without checking cancellation (exercises RLIMIT_CPU)."""

    def process_bytes(self, data, *, cancel, **kw):
        end = time.monotonic() + HANG_S
        x = 0
        while time.monotonic() < end:
            x += 1
        raise Cancelled("unreachable")


class _PageErrors:
    """Returns a schema-valid two-page result. ``failing`` pages carry a page error (per-page isolation, REQ-BAT-001);
    a document containing ``ALL-PAGES-FAIL`` fails both. It has no ``with_config``, so only "balanced" runs."""

    def __init__(self, cfg):
        self.cfg = cfg

    def process_bytes(self, data, *, cancel, request_id=None, document_id=None, **kw):
        from datetime import UTC, datetime

        from strataocr.pipeline.schema import OCRResult, Page, PageQuality, Warning_

        bad = {0, 1} if b"ALL-PAGES-FAIL" in data else {1}
        pages = [Page(index=i, width=10, height=10, quality=PageQuality(blur_variance=0, contrast=0, skew_degrees=0),
                      blocks=[], text="" if i in bad else "ok", warnings=[], timings_ms={},
                      error=Warning_(code="timeout", message="page took too long") if i in bad else None)
                 for i in range(2)]
        return OCRResult(request_id=request_id or "r", document_id=document_id, created_at=datetime.now(UTC),
                         source={}, models={}, preprocessing_version="fake", pages=pages, warnings=[],
                         timings_ms={})


def page_errors(cfg):
    return _PageErrors(cfg)


def grandchild_pid_file(api_pid: int) -> Path:
    return Path(tempfile.gettempdir()) / f"strataocr-test-grandchild-{api_pid}.pid"


class _SpawnsGrandchild:
    """Starts a long-lived grandchild (like the PDF rasterizer) and then hangs."""

    def process_bytes(self, data, *, cancel, **kw):
        p = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({HANG_S})"])
        grandchild_pid_file(os.getppid()).write_text(str(p.pid))
        time.sleep(HANG_S)
        raise Cancelled("unreachable")


def spawns_grandchild(cfg):
    return _SpawnsGrandchild()


def blocking(cfg):
    return _Blocking()


def stubborn(cfg):
    return _Stubborn()


def exploding(cfg):
    return _Exploding()


def crashing(cfg):
    return _Crashing()


def spinning(cfg):
    return _Spinning()
