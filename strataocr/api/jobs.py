"""Bounded job queue supervised by API threads; OCR runs in worker child processes (ADR-0011, T-032).

- ``queue.Queue(maxsize=max_queue)``; a full queue raises ``QueueFull`` (503) instead of growing.
- ``workers`` slots. Each slot is a supervisor thread in the API process that owns one spawned child
  process (:mod:`strataocr.api.worker`). The child loads the pipeline once and does all decoding and
  model execution; the API process only moves metadata, file paths and result JSON.
- Hard timeout: the child is SIGKILLed (process group) after ``job_timeout_s`` and replaced.
- Cancellation: cooperative message first, SIGKILL + fresh child after ``cancel_grace_s``.
- A child crash (signal, ``os._exit``, OOM kill) fails only that job with ``worker_crashed``.
- ``/ocr/preview`` uses a separate pool of ``preview_concurrency`` children with ``preview_timeout_s``.
- Page images and searchable-PDF export (T-041) use a third pool of ``render_concurrency`` children with
  ``render_timeout_s``; render children decode the upload but never load the OCR pipeline.
- If no active models exist the job fails with ``model_unavailable``; results are never fabricated.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from multiprocessing import util as mp_util

from strataocr.api.settings import Settings
from strataocr.api.storage import Store
from strataocr.api.worker import Outcome, WorkerConfig, WorkerProcess, cpu_exceeded, describe_exit
from strataocr.core.errors import Cancelled, QueueFull, StrataError, TimeoutExceeded

log = logging.getLogger("strataocr.api.jobs")

_PATHISH = re.compile(r"(?<![\w.<>-])(?:[A-Za-z]:)?[\\/][^\s'\"]+")


def safe_message(msg: str) -> str:
    """Strip anything that looks like a filesystem path from an error message."""
    return _PATHISH.sub("<path>", msg)[:500]


class WorkerCrashed(StrataError):
    code = "worker_crashed"
    http_status = 500


def _all_error_classes() -> dict[str, type[StrataError]]:
    out: dict[str, type[StrataError]] = {}
    stack = list(StrataError.__subclasses__())
    while stack:
        cls = stack.pop()
        out.setdefault(cls.code, cls)
        stack.extend(cls.__subclasses__())
    return out


def error_from_code(code: str, message: str) -> StrataError:
    """Rebuild a ``StrataError`` from a child's structured ``{code, message}`` (unknown codes keep the code)."""
    cls = _all_error_classes().get(code)
    if cls is not None:
        return cls(message)
    exc = StrataError(message)
    exc.code = code
    return exc


@dataclass
class _Running:
    cancel: threading.Event = field(default_factory=threading.Event)
    shutdown: bool = False


def _kill_all(handles: list[WorkerProcess]) -> None:  # atexit safety net: never leave children behind
    for h in handles:
        with contextlib.suppress(Exception):
            h.kill()


class JobManager:
    def __init__(self, settings: Settings, store: Store):
        self.settings = settings
        self.store = store
        self.queue: queue.Queue[tuple[str, str] | None] = queue.Queue(maxsize=settings.max_queue)
        self._threads: list[threading.Thread] = []
        self._controls: dict[str, _Running] = {}
        self._controls_lock = threading.Lock()
        self.accepting = False
        self._started = False
        job_cfg = self._worker_config(settings.limits, settings.job_timeout_s)
        preview_cfg = self._worker_config(settings.preview_limits, settings.preview_timeout_s)
        self.job_workers = [WorkerProcess(f"strataocr-ocr-{i}", job_cfg) for i in range(settings.workers)]
        self.preview_workers = [WorkerProcess(f"strataocr-preview-{i}", preview_cfg)
                                for i in range(settings.preview_concurrency)]
        self._idle_preview: queue.Queue[WorkerProcess] = queue.Queue()
        render_cfg = self._worker_config(settings.limits, settings.render_timeout_s)
        self.render_workers = [WorkerProcess(f"strataocr-render-{i}", render_cfg)
                               for i in range(settings.render_concurrency)]
        self._idle_render: queue.Queue[WorkerProcess] = queue.Queue()
        self._finalizer: mp_util.Finalize | None = None

    def _worker_config(self, limits, timeout_s: float) -> WorkerConfig:
        s = self.settings
        # auto: the wall-clock budget on every core, plus model-load headroom
        auto = timeout_s * (os.cpu_count() or 1) + 30.0
        cpu = auto if s.worker_cpu_limit_s is None else float(s.worker_cpu_limit_s)
        return WorkerConfig(artifacts=str(s.artifacts), device=s.device, limits=limits,
                            document_timeout_s=timeout_s, cpu_limit_s=cpu,
                            pipeline_factory=s.worker_pipeline_factory, render_hook=s.worker_render_hook)

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._started:
            return
        n = self.store.interrupt_stale_jobs()
        if n:
            log.warning('{"event": "jobs_interrupted", "count": %d}', n)
        handles = [*self.job_workers, *self.preview_workers, *self.render_workers]
        for h in handles:
            h.closed = False
        for h in self.job_workers:  # preview/render children start on first use (WorkerProcess.run)
            h.start()
        # runs on GC or at interpreter exit *before* multiprocessing joins non-daemonic children
        self._finalizer = mp_util.Finalize(self, _kill_all, args=(list(handles),), exitpriority=10)
        for h in self.preview_workers:
            self._idle_preview.put(h)
        for h in self.render_workers:
            self._idle_render.put(h)
        for i, h in enumerate(self.job_workers):
            t = threading.Thread(target=self._slot, args=(h,), name=f"strataocr-worker-{i}", daemon=True)
            t.start()
            self._threads.append(t)
        self.accepting = True
        self._started = True

    def shutdown(self, grace_s: float | None = None) -> None:
        """Stop accepting, let running jobs finish within ``grace_s``, then cancel/kill and join all children."""
        grace = self.settings.shutdown_grace_s if grace_s is None else grace_s
        self.accepting = False
        # drain queued (not yet started) jobs: they are failed as interrupted
        while True:
            try:
                item = self.queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                ws, jid = item
                self.store.finish_job(ws, jid, "failed", error_code="interrupted",
                                      error_message="server shut down before the job started", only_from=("queued",))
            self.queue.task_done()
        for _ in self._threads:
            with contextlib.suppress(queue.Full):
                self.queue.put(None, timeout=1.0)
        deadline = time.monotonic() + grace
        for t in self._threads:
            t.join(timeout=max(0.0, deadline - time.monotonic()))
        if any(t.is_alive() for t in self._threads):
            with self._controls_lock:
                for ctl in self._controls.values():
                    ctl.shutdown = True
                    ctl.cancel.set()
            for t in self._threads:
                t.join(timeout=self.settings.cancel_grace_s + 5.0)
        # preview/render requests still running get the remaining grace, then their children are killed
        for h in [*self.job_workers, *self.preview_workers, *self.render_workers]:
            h.stop(timeout=max(0.5, deadline - time.monotonic()))
        self._threads = [t for t in self._threads if t.is_alive()]
        if self._finalizer is not None:
            self._finalizer.cancel()
            self._finalizer = None
        self._started = False

    def alive_workers(self) -> int:
        """Number of live job slots (supervisor thread running)."""
        return sum(t.is_alive() for t in self._threads)

    def worker_processes(self) -> dict:
        return {
            "jobs": [{"alive": h.is_alive(), "restarts": h.restarts} for h in self.job_workers],
            "preview": [{"alive": h.is_alive(), "restarts": h.restarts} for h in self.preview_workers],
            "render": [{"alive": h.is_alive(), "restarts": h.restarts} for h in self.render_workers],
        }

    # ------------------------------------------------------------------ submission / cancellation
    def submit(self, workspace_id: str, job_id: str) -> None:
        if not self.accepting:
            raise QueueFull("server is not accepting jobs (shutting down)")
        with self._controls_lock:
            self._controls[job_id] = _Running()
        try:
            self.queue.put_nowait((workspace_id, job_id))
        except queue.Full:
            with self._controls_lock:
                self._controls.pop(job_id, None)
            raise QueueFull(f"job queue is full ({self.settings.max_queue}); retry later") from None

    def cancel(self, workspace_id: str, job_id: str) -> dict:
        """Cancel a queued job immediately or signal a running one. Returns the current job row."""
        job = self.store.get_job(workspace_id, job_id)
        if job["status"] == "queued":
            self.store.finish_job(workspace_id, job_id, "cancelled", error_code="cancelled",
                                  error_message="cancelled by request", only_from=("queued",))
        with self._controls_lock:
            ctl = self._controls.get(job_id)
        if ctl is not None:
            ctl.cancel.set()
        return self.store.get_job(workspace_id, job_id)

    def cancel_requested(self, job_id: str) -> bool:
        with self._controls_lock:
            ctl = self._controls.get(job_id)
        return bool(ctl and ctl.cancel.is_set())

    def signal_document_deleted(self, job_ids: list[str]) -> None:
        with self._controls_lock:
            for jid in job_ids:
                ctl = self._controls.get(jid)
                if ctl is not None:
                    ctl.cancel.set()

    # ------------------------------------------------------------------ preview (synchronous)
    def run_preview(self, data: bytes, *, filename: str | None, request_id: str | None,
                    profile: str = "balanced") -> dict:
        """Run a single-image preview in a preview child. Blocking; call from a worker thread."""
        try:
            h = self._idle_preview.get_nowait()
        except queue.Empty:
            raise QueueFull("preview capacity is busy; retry later or use /ocr/jobs") from None
        try:
            out = h.run({"data": data, "filename": filename, "document_id": None, "request_id": request_id,
                         "profile": profile},
                        timeout_s=self.settings.preview_timeout_s, grace_s=self.settings.cancel_grace_s)
        finally:
            self._idle_preview.put(h)
        if out.kind == "ok":
            return self._validated(out.result_json or "")
        if out.kind == "timeout":
            raise TimeoutExceeded(f"preview exceeded {self.settings.preview_timeout_s:g}s")
        if out.kind == "crashed":
            if cpu_exceeded(out.exitcode):
                raise TimeoutExceeded("preview exceeded its CPU time limit")
            raise WorkerCrashed("preview worker process crashed; the input was not processed")
        raise error_from_code(out.code or "internal_error", safe_message(out.message or ""))

    # ------------------------------------------------------------------ render (synchronous)
    _RENDER_MAGIC = {"page_image": (b"\x89PNG\r\n\x1a\n", "image"), "searchable_pdf": (b"%PDF-", "PDF")}

    def run_render(self, task: str, path: str, **extra) -> bytes:
        """Render in a render child (PNG of one page or searchable PDF). Blocking; call from a worker thread.

        ``path`` is the server-generated upload path. Waits up to ``render_timeout_s`` for a free child,
        then raises ``queue_full``.
        """
        if task not in self._RENDER_MAGIC:
            raise ValueError(f"unknown render task {task!r}")
        if not self.accepting:
            raise QueueFull("server is not accepting render requests (shutting down)")
        try:
            h = self._idle_render.get(timeout=self.settings.render_timeout_s)
        except queue.Empty:
            raise QueueFull("render capacity is busy; retry later") from None
        try:
            if not self.accepting:
                raise QueueFull("server is not accepting render requests (shutting down)")
            out = h.run({"task": task, "path": path, **extra}, timeout_s=self.settings.render_timeout_s,
                        grace_s=self.settings.cancel_grace_s)
        finally:
            self._idle_render.put(h)
        if out.kind == "ok":
            magic, what = self._RENDER_MAGIC[task]
            if out.data is None or not out.data.startswith(magic):
                raise StrataError(f"render worker returned an invalid {what}")  # internal_error (500)
            return out.data
        if out.kind == "timeout":
            raise TimeoutExceeded(f"rendering exceeded {self.settings.render_timeout_s:g}s")
        if out.kind == "crashed":
            if cpu_exceeded(out.exitcode):
                raise TimeoutExceeded("rendering exceeded its CPU time limit")
            raise WorkerCrashed("render worker process crashed; the input was not rendered")
        raise error_from_code(out.code or "internal_error", safe_message(out.message or ""))

    @staticmethod
    def _validated(result_json: str) -> dict:
        """Parse the child's result through the public schema before it is stored or returned."""
        from strataocr.pipeline.schema import OCRResult

        return json.loads(OCRResult.model_validate_json(result_json).model_dump_json())

    # ------------------------------------------------------------------ job slots
    def _slot(self, handle: WorkerProcess) -> None:
        while True:
            item = self.queue.get()
            try:
                if item is None:
                    return
                ws, jid = item
                try:
                    self._run(handle, ws, jid)
                except Exception:  # noqa: BLE001 - supervisor must survive: fail the job, keep the slot
                    log.exception('{"event": "job_supervisor_error", "job_id": "%s"}', jid)
                    try:
                        self.store.finish_job(ws, jid, "failed", error_code="internal_error",
                                              error_message="internal error while processing the job")
                    except Exception:  # noqa: BLE001
                        log.exception('{"event": "job_state_update_failed", "job_id": "%s"}', jid)
                finally:
                    with self._controls_lock:
                        self._controls.pop(jid, None)
            finally:
                self.queue.task_done()

    def _finish_cancelled(self, ws: str, jid: str, ctl: _Running) -> str:
        if ctl.shutdown:
            self.store.finish_job(ws, jid, "failed", error_code="interrupted",
                                  error_message="server shut down while the job was running")
            return "interrupted"
        self.store.finish_job(ws, jid, "cancelled", error_code="cancelled", error_message="cancelled by request")
        return "cancelled"

    def _run(self, handle: WorkerProcess, ws: str, jid: str) -> None:
        with self._controls_lock:
            ctl = self._controls.setdefault(jid, _Running())
        if ctl.cancel.is_set() or not self.store.mark_running(ws, jid):
            return  # cancelled (or otherwise finalized) while queued
        t0 = time.perf_counter()
        try:
            job = self.store.get_job(ws, jid)
            doc = self.store.get_document(ws, job["document_id"])
            payload = {"path": str(self.store.upload_path(ws, doc["id"])), "filename": doc["original_filename"],
                       "document_id": doc["id"], "request_id": job.get("request_id") or jid,
                       "profile": job.get("profile") or "balanced"}
        except StrataError as exc:
            self.store.finish_job(ws, jid, "failed", error_code=exc.code, error_message=safe_message(exc.message))
            return
        out: Outcome = handle.run(payload, timeout_s=self.settings.job_timeout_s, cancel=ctl.cancel,
                                  grace_s=self.settings.cancel_grace_s)
        status = out.kind
        if out.kind == "ok" and ctl.cancel.is_set():
            out = Outcome("cancelled")
        if out.kind == "ok":
            try:
                result = self._validated(out.result_json or "")
            except ValueError:
                self.store.finish_job(ws, jid, "failed", error_code="internal_error",
                                      error_message="worker returned an invalid result")
                status = "invalid_result"
            else:
                pages = result.get("pages") or []
                errors = [pg["error"] for pg in pages if pg.get("error")]
                self.store.set_document_pages(ws, doc["id"], len(pages))
                if pages and len(errors) == len(pages):
                    # Nothing was read: a failed job (retryable), with the first page's error. No result is kept.
                    self.store.finish_job(ws, jid, "failed", error_code=errors[0].get("code") or "internal_error",
                                          error_message=safe_message(f"all {len(pages)} page(s) failed; first: "
                                                                     f"{errors[0].get('message') or ''}"),
                                          only_from=("running",))
                    status = "failed"
                else:
                    # Page-level failure isolation (REQ-BAT-001): failed pages carry their error in the result.
                    status = "partial" if errors else "succeeded"
                    rel = self.store.write_result(ws, jid, result)
                    if not self.store.finish_job(ws, jid, status, result_path=rel, only_from=("running",)):
                        self.store.result_path(ws, jid).unlink(missing_ok=True)
        elif out.kind == "cancelled" or (out.kind == "error" and out.code == Cancelled.code):
            status = self._finish_cancelled(ws, jid, ctl)
        elif out.kind == "timeout":
            self.store.finish_job(ws, jid, "failed", error_code=TimeoutExceeded.code,
                                  error_message=f"job exceeded {self.settings.job_timeout_s:g}s time limit")
        elif out.kind == "crashed":
            if cpu_exceeded(out.exitcode):
                self.store.finish_job(ws, jid, "failed", error_code=TimeoutExceeded.code,
                                      error_message="job exceeded its CPU time limit")
                status = "timeout"
            elif ctl.shutdown:
                status = self._finish_cancelled(ws, jid, ctl)
            else:
                self.store.finish_job(ws, jid, "failed", error_code=WorkerCrashed.code,
                                      error_message=describe_exit(out.exitcode))
        else:
            self.store.finish_job(ws, jid, "failed", error_code=out.code or "internal_error",
                                  error_message=safe_message(out.message or "job failed"))
            status = "failed"
        log.info('{"event": "job_finished", "job_id": "%s", "status": "%s", "duration_ms": %.1f}',
                 jid, status, (time.perf_counter() - t0) * 1000)
