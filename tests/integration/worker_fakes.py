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


class _Blocking:
    """Cooperative: waits until the job's cancel event is set (never returns a result)."""

    def process_bytes(self, data, *, cancel, **kw):
        cancel.wait(60)
        raise Cancelled("job cancelled")


class _Stubborn:
    """Ignores cancellation (simulates a long uninterruptible model call)."""

    def process_bytes(self, data, *, cancel, **kw):
        time.sleep(60)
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
        end = time.monotonic() + 60
        x = 0
        while time.monotonic() < end:
            x += 1
        raise Cancelled("unreachable")


def grandchild_pid_file(api_pid: int) -> Path:
    return Path(tempfile.gettempdir()) / f"strataocr-test-grandchild-{api_pid}.pid"


class _SpawnsGrandchild:
    """Starts a long-lived grandchild (like the PDF rasterizer) and then hangs."""

    def process_bytes(self, data, *, cancel, **kw):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        grandchild_pid_file(os.getppid()).write_text(str(p.pid))
        time.sleep(60)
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
