"""OCR worker child processes (ADR-0011, T-032).

The API process never decodes untrusted documents or runs models for OCR jobs or previews. Each
worker slot owns one child process started with the ``spawn`` context. The child loads the pipeline
once (lazily, on its first job; ``ModelUnavailable`` is not cached so a later activation works) and
then serves jobs sent over a duplex pipe:

parent -> child   ``("job", token, payload)``, ``("cancel", token)``, ``("stop",)``
child  -> parent  ``("ok", token, result)`` or ``("error", token, code, message)``

``payload["task"]`` selects the work: ``"ocr"`` (default; ``result`` is the OCR result JSON ``str``),
``"page_image"`` (``result`` is PNG ``bytes`` of one page) or ``"searchable_pdf"`` (``result`` is PDF
``bytes`` built from a stored OCR result JSON plus the upload). Render tasks (T-041) decode the upload
with the same limits as OCR jobs but never load the OCR pipeline or models.

Supervision lives in the parent (:class:`WorkerProcess`): hard wall-clock timeout (SIGKILL of the
child's process group, then a fresh child), cooperative cancellation with a grace period before the
kill, and crash detection (any unexpected exit => ``worker_crashed``).

Limits applied inside the child (POSIX only, best effort):

* own process group (``setpgrp``) so a kill also reaches the PDF rasterizer grandchild;
* ``RLIMIT_CORE = 0`` (no core dumps of untrusted content);
* ``RLIMIT_CPU`` soft limit per job (CPU seconds; the kernel sends SIGXCPU when exceeded). This is a
  backstop for a stuck supervisor, not the primary timeout.
* the child exits if the parent's end of the pipe closes (parent died).

Memory (``RLIMIT_AS``) is not enforced: it is unreliable on macOS and breaks large virtual
reservations made by PyTorch on Linux. See ADR-0011 for what is and is not enforced.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import math
import multiprocessing as mp
import os
import queue
import re
import signal
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("strataocr.api.worker")

_CODE_RE = re.compile(r"^[a-z][a-z_]{0,47}$")


# ============================================================================ configuration
@dataclass(frozen=True)
class WorkerConfig:
    """Everything a child needs; must be picklable (sent to the spawned process)."""

    artifacts: str
    device: str
    limits: Any  # strataocr.preprocessing.input.InputLimits
    document_timeout_s: float
    cpu_limit_s: float = 0.0  # per-job RLIMIT_CPU budget in CPU seconds; 0 disables
    pipeline_factory: str | None = None  # TEST ONLY: "module:callable"; never set from env or requests
    render_hook: str | None = None  # TEST ONLY: "module:callable" run before render tasks; never from env/requests


# ============================================================================ child side
def _apply_static_limits() -> None:
    if os.name != "posix":
        return
    with contextlib.suppress(OSError):
        os.setpgrp()  # own process group: the supervisor kills the group (incl. PDF rasterizer)
    try:
        import resource

        _, hard = resource.getrlimit(resource.RLIMIT_CORE)
        resource.setrlimit(resource.RLIMIT_CORE, (0, hard))
    except (ImportError, OSError, ValueError):
        pass


def _set_cpu_limit(budget_s: float) -> None:
    """Set the RLIMIT_CPU soft limit to (CPU used so far + budget); budget <= 0 restores the hard limit."""
    if os.name != "posix":
        return
    try:
        import resource

        _, hard = resource.getrlimit(resource.RLIMIT_CPU)
        if budget_s <= 0:
            soft = hard
        else:
            ru = resource.getrusage(resource.RUSAGE_SELF)
            soft = int(math.ceil(ru.ru_utime + ru.ru_stime + budget_s))
            if hard != resource.RLIM_INFINITY:
                soft = min(soft, hard)
        resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))
    except (ImportError, OSError, ValueError):
        pass


def _die() -> None:
    """Parent is gone: take down this process group (incl. grandchildren) without cleanup."""
    if os.name == "posix":
        with contextlib.suppress(OSError):
            os.killpg(os.getpgrp(), signal.SIGKILL)
    os._exit(1)


class _ChildState:
    def __init__(self, cfg: WorkerConfig):
        self.cfg = cfg
        self.pipeline: Any = None
        self.profiled: dict[str, Any] = {}  # profile name -> the same models with that profile's settings
        self.active_fingerprint: tuple | None = None

    def _active_fingerprint(self) -> tuple | None:
        """Active (family, version) pairs from the registry and the active word counts (ADR-0047): one small SQLite read
        and one small file per job."""
        db = Path(self.cfg.artifacts) / "registry.sqlite"
        if not db.is_file():
            return None
        import sqlite3

        with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)) as c:
            models = tuple(sorted(c.execute("SELECT family, version FROM active_models").fetchall()))
        try:
            counts = (Path(self.cfg.artifacts) / "word-counts" / "active.json").read_bytes()
        except FileNotFoundError:
            counts = b""
        return models, counts

    def get_pipeline(self, profile: str = "balanced"):
        """The pipeline for ``profile`` (spec v2 §14.2). Models are loaded once; each profile is the same models
        with that profile's settings (``OCRPipeline.with_config``)."""
        from strataocr.core.errors import ValidationFailed
        from strataocr.pipeline.profiles import PROFILES, profile_config

        if profile not in PROFILES:
            raise ValidationFailed(f"profile must be one of {', '.join(PROFILES)}")
        base = self._base_pipeline()
        if profile not in self.profiled:
            if not hasattr(base, "with_config"):  # a test factory without profile support
                if profile != "balanced":
                    raise ValidationFailed(f"profile {profile!r} is not available in this worker")
                self.profiled[profile] = base
            else:
                self.profiled[profile] = base.with_config(profile_config(profile, base.cfg))
        return self.profiled[profile]

    def _base_pipeline(self):
        # Hot reload after `models activate|promote|rollback` or a change of the active word counts: the next job uses
        # what is active now.
        if (not self.cfg.pipeline_factory and self.pipeline is not None
                and self._active_fingerprint() != self.active_fingerprint):
            self.pipeline = None
            self.profiled = {}
        if self.pipeline is None:
            if self.cfg.pipeline_factory:
                mod, _, attr = self.cfg.pipeline_factory.partition(":")
                self.pipeline = getattr(importlib.import_module(mod), attr)(self.cfg)
            else:
                from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig

                pc = PipelineConfig(limits=self.cfg.limits, document_timeout_s=self.cfg.document_timeout_s)
                # read before loading: an activation while the models load must cause another reload
                active = self._active_fingerprint()
                self.pipeline = OCRPipeline.from_registry(Path(self.cfg.artifacts), device=self.cfg.device,
                                                          config=pc)
                self.active_fingerprint = active
        return self.pipeline

    def process(self, payload: dict, cancel: threading.Event) -> str | bytes:
        from strataocr.core.errors import NotFound

        if "path" in payload:
            try:
                data = Path(payload["path"]).read_bytes()
            except FileNotFoundError:
                raise NotFound("document not found") from None
        else:
            data = payload["data"]
        task = payload.get("task", "ocr")
        if task != "ocr":
            return self.render(task, payload, data)
        pipe = self.get_pipeline(payload.get("profile") or "balanced")
        result = pipe.process_bytes(data, filename=payload.get("filename"), document_id=payload.get("document_id"),
                                    cancel=cancel, request_id=payload.get("request_id"))
        return result.model_dump_json()

    def _pages(self, data: bytes) -> list:
        """Decode the upload exactly like the OCR pipeline input (same limits => same page geometry)."""
        from strataocr.preprocessing.input import decode_document

        return decode_document(data, self.cfg.limits)

    def render(self, task: str, payload: dict, data: bytes) -> bytes:
        """Render tasks (no pipeline/models): one page as PNG, or a searchable PDF."""
        from strataocr.core.errors import InputRejected, NotFound, ValidationFailed

        if self.cfg.render_hook:
            mod, _, attr = self.cfg.render_hook.partition(":")
            getattr(importlib.import_module(mod), attr)(task, payload, data)
        if task == "page_image":
            import cv2

            idx = payload.get("page_index")
            if not isinstance(idx, int) or idx < 0:
                raise NotFound("page not found")
            pages = self._pages(data)
            if idx >= len(pages):
                raise NotFound("page not found")
            ok, buf = cv2.imencode(".png", pages[idx])
            if not ok:
                raise ValidationFailed("could not encode page image")
            return buf.tobytes()
        if task == "searchable_pdf":
            from strataocr.pipeline.schema import OCRResult
            from strataocr.pipeline.searchable_pdf import build_searchable_pdf

            result = OCRResult.model_validate_json(payload["result_json"])
            return bytes(build_searchable_pdf(result, self._pages(data)))
        raise InputRejected("unknown worker task")


def worker_main(conn, cfg: WorkerConfig) -> None:  # pragma: no cover - runs in the child process
    """Child entry point (``spawn``)."""
    _apply_static_limits()
    inbox: queue.Queue = queue.Queue()
    events: dict[str, threading.Event] = {}
    lock = threading.Lock()

    def reader() -> None:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                _die()
                return
            kind = msg[0]
            if kind == "job":
                with lock:
                    events[msg[1]] = threading.Event()
                inbox.put(msg)
            elif kind == "cancel":
                with lock:
                    ev = events.get(msg[1])
                if ev is not None:
                    ev.set()
            elif kind == "stop":
                inbox.put(None)
                return

    threading.Thread(target=reader, name="strataocr-worker-reader", daemon=True).start()
    state = _ChildState(cfg)
    from strataocr.core.errors import Cancelled, StrataError

    while True:
        msg = inbox.get()
        if msg is None:
            break
        _, token, payload = msg
        with lock:
            ev = events[token]
        _set_cpu_limit(cfg.cpu_limit_s)
        try:
            out = state.process(payload, ev)
            reply = ("error", token, Cancelled.code, "job cancelled") if ev.is_set() else ("ok", token, out)
        except StrataError as exc:
            reply = ("error", token, exc.code, str(exc.message))
        except Exception as exc:  # noqa: BLE001 - never let a job kill the worker loop
            print(f"strataocr worker: job failed: {type(exc).__name__}", file=sys.stderr)
            reply = ("error", token, "internal_error", "internal error while processing the job")
        finally:
            _set_cpu_limit(0)
            with lock:
                events.pop(token, None)
        try:
            conn.send(reply)
        except (OSError, ValueError):
            _die()
    with contextlib.suppress(OSError):
        conn.close()


# ============================================================================ parent side
@dataclass
class Outcome:
    kind: str  # ok | error | timeout | cancelled | crashed
    result_json: str | None = None
    data: bytes | None = None  # render tasks: PNG/PDF bytes
    code: str | None = None
    message: str | None = None
    exitcode: int | None = None


@dataclass
class WorkerProcess:
    """Supervisor handle for one child. Not thread-safe: one caller runs jobs on a handle at a time."""

    name: str
    cfg: WorkerConfig
    proc: Any = None
    conn: Any = None
    restarts: int = 0
    closed: bool = False  # set by stop(); a closed handle never starts a new child
    _lock: threading.Lock = field(default_factory=threading.Lock)

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        with self._lock:
            if self.closed or (self.proc is not None and self.proc.is_alive()):
                return
            self._reap()
            ctx = mp.get_context("spawn")
            parent_conn, child_conn = ctx.Pipe(duplex=True)
            # non-daemonic: the child must be able to spawn the PDF rasterizer; we always join it
            proc = ctx.Process(target=worker_main, args=(child_conn, self.cfg), name=self.name, daemon=False)
            proc.start()
            child_conn.close()
            self.proc, self.conn = proc, parent_conn
            log.info('{"event": "worker_started", "worker": "%s", "pid": %d}', self.name, proc.pid)

    def is_alive(self) -> bool:
        p = self.proc
        return p is not None and p.is_alive()

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc is not None else None

    def _reap(self) -> None:
        if self.conn is not None:
            with contextlib.suppress(OSError):
                self.conn.close()
            self.conn = None
        if self.proc is not None:
            self.proc.join(5)
            if self.proc.is_alive():  # pragma: no cover - defensive
                self._kill_proc(self.proc)
                self.proc.join(5)
            with contextlib.suppress(ValueError):
                self.proc.close()
            self.proc = None

    @staticmethod
    def _kill_proc(proc) -> None:
        if proc.pid is None:
            return
        if os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGKILL)  # child is its own group leader (setpgrp)
                return
            except (ProcessLookupError, PermissionError, OSError):
                pass
        with contextlib.suppress(Exception):
            proc.kill()

    def kill(self) -> None:
        """SIGKILL the child (and its process group) and reap it."""
        with self._lock:
            if self.proc is not None:
                self._kill_proc(self.proc)
            self._reap()

    def restart(self) -> None:
        if self.proc is not None:
            self.kill()
            self.restarts += 1
        self.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Ask the child to exit, join it, kill it if it does not exit in time. Idempotent."""
        with self._lock:
            self.closed = True
            if self.proc is None:
                return
            if self.proc.is_alive() and self.conn is not None:
                with contextlib.suppress(OSError, ValueError):
                    self.conn.send(("stop",))
                self.proc.join(timeout)
            if self.proc.is_alive():
                self._kill_proc(self.proc)
            self._reap()

    # ------------------------------------------------------------------ jobs
    def run(self, payload: dict, *, timeout_s: float, cancel: threading.Event | None = None,
            grace_s: float = 2.0, poll_s: float = 0.05) -> Outcome:
        """Run one job in the child. Kills and restarts the child on timeout, unacknowledged cancel or crash."""
        if not self.is_alive():
            self.restart()
        if self.closed or self.conn is None:
            return Outcome("error", code="not_ready", message="worker is shut down")
        token = uuid.uuid4().hex
        try:
            self.conn.send(("job", token, payload))
        except (OSError, ValueError, AttributeError):
            return self._crashed()
        t0 = time.monotonic()
        cancel_sent: float | None = None
        while True:
            conn = self.conn
            try:
                ready = conn.poll(poll_s)
            except (OSError, ValueError, AttributeError):  # closed concurrently by stop()/kill()
                return self._crashed()
            if ready:
                try:
                    msg = conn.recv()
                except (EOFError, OSError, ValueError):
                    return self._crashed()
                if not isinstance(msg, tuple) or len(msg) < 2 or msg[1] != token:
                    continue  # stale reply from an earlier job; ignore
                if msg[0] == "ok" and len(msg) == 3 and isinstance(msg[2], str):
                    return Outcome("ok", result_json=msg[2])
                if msg[0] == "ok" and len(msg) == 3 and isinstance(msg[2], bytes):
                    return Outcome("ok", data=msg[2])
                if msg[0] == "error" and len(msg) == 4:
                    code = msg[2] if isinstance(msg[2], str) and _CODE_RE.match(msg[2]) else "internal_error"
                    return Outcome("error", code=code, message=str(msg[3])[:2000])
                return Outcome("error", code="internal_error", message="malformed worker reply")
            if not self.is_alive():
                return self._crashed()
            now = time.monotonic()
            if now - t0 >= timeout_s:
                self.restart()
                return Outcome("timeout")
            if cancel is not None and cancel.is_set():
                if cancel_sent is None:
                    cancel_sent = now
                    with contextlib.suppress(OSError, ValueError, AttributeError):
                        conn.send(("cancel", token))
                elif now - cancel_sent >= grace_s:
                    self.restart()
                    return Outcome("cancelled")

    def _crashed(self) -> Outcome:
        code = None
        proc = self.proc
        if proc is not None:
            try:
                proc.join(2)
                code = proc.exitcode
            except (ValueError, AssertionError):  # already reaped/closed by a concurrent stop()
                pass
        log.warning('{"event": "worker_crashed", "worker": "%s", "exitcode": %s}', self.name,
                    "null" if code is None else code)
        self.restart()
        return Outcome("crashed", exitcode=code)


def describe_exit(exitcode: int | None) -> str:
    if exitcode is None:
        return "worker process exited unexpectedly"
    if exitcode < 0:
        try:
            return f"worker process was terminated by signal {signal.Signals(-exitcode).name}"
        except ValueError:
            return f"worker process was terminated by signal {-exitcode}"
    return f"worker process exited unexpectedly (exit code {exitcode})"


def cpu_exceeded(exitcode: int | None) -> bool:
    sigxcpu = getattr(signal, "SIGXCPU", None)
    return sigxcpu is not None and exitcode == -int(sigxcpu)
