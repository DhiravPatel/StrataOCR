# ADR-0011: Worker isolation and resource limits

## Status
Accepted and implemented for OCR jobs and previews (T-032, 2026-11-25); see "Amendment (T-032)" below for
what is enforced and what is not. The original proposal text is kept below for context.

## Context
Inputs are untrusted images and PDFs (specification sections 7 and 11). A malformed file must not take down the API or leak into other jobs.

## Alternatives
1. Process inputs in the API process.
2. Thread pool in the API process.
3. Separate worker process(es) with bounded queue and per-job limits (proposed).
4. Container-per-job (heavier; deferred).

## Decision (proposed)
- Inference runs in a separate worker process behind a bounded queue; a full queue yields `queue_full`.
- Limits: maximum upload bytes, pages, pixels and per-job timeout; cancellation support; failure of one page does not fail other pages.
- PDF rasterization uses `pypdfium2` in a separate, constrained process, never in the API process. (`pypdfium2` is already a declared dependency; it is not used yet.)
- MIME type is verified from content, not extension; uploads are stored outside the web root under generated IDs.
- Training runs in a separate process with separate privileges from public inference.

## Rationale
Process isolation bounds the blast radius of parser bugs and memory exhaustion; a bounded queue turns overload into a visible error.

## Consequences
- Adds inter-process communication, job state persistence and crash recovery work.
- Limits need defaults that fit laptop hardware and be configurable.

## Risks
- Process isolation is not a sandbox; OS-level sandboxing (seccomp, containers) is not decided.
- Rasterization memory can still spike before limits trigger; limits must be checked before rasterization where the format allows.
- Cancellation of running model inference may only take effect between batches.

## Amendment (T-032): what is implemented

Code: `strataocr/api/worker.py` (child entry point and supervisor handle), `strataocr/api/jobs.py`
(queue, job slots, preview pool), `strataocr/api/app.py` (`/ocr/preview`), `strataocr/api/settings.py`.
Tests: `tests/integration/test_api.py` (queue_full/cancel, timeout, unresponsive-cancel kill, `os._exit`
and SIGSEGV crash isolation for jobs and previews, preview timeout, RLIMIT_CPU, process-group kill of a
grandchild, shutdown reaping),
`tests/integration/test_sdk.py`, fake pipelines in `tests/integration/worker_fakes.py`.

- **Process model.** `workers` job slots, each a supervisor thread in the API process that owns one child
  started with `multiprocessing` `spawn`. A separate pool of `preview_concurrency` children serves the
  synchronous `/ocr/preview` (job children start with the server, preview children on first use).
  Children are non-daemonic (so they can spawn the PDF rasterizer) and are
  always joined. Each child loads the pipeline once, lazily on its first job (`ModelUnavailable` is not
  cached, so activating a model later works without a restart).
- **IPC.** Duplex pipe. Parent sends `("job", token, payload)` where the payload is the server-generated
  upload path (jobs) or the image bytes (preview) plus filename/document id/request id; `("cancel",
  token)`; `("stop",)`. Child replies `("ok", token, result_json)` or `("error", token, code, message)`.
  The parent validates result JSON against `OCRResult` before storing/returning it, checks the error code
  format and strips paths from messages. The API process does not decode documents or run models for
  jobs/previews.
- **Hard timeout.** After `job_timeout_s` (`preview_timeout_s` for previews) the parent SIGKILLs the
  child's process group (the child calls `setpgrp`, so grandchildren such as the PDF rasterizer die too;
  tested with a subprocess grandchild), marks the job `failed`/`timeout` (preview: 504 `timeout`) and starts a fresh child.
- **Cancellation.** Cooperative first (cancel message sets the pipeline's cancel event, effective between
  stages/pages); if the job has not ended after `cancel_grace_s` (default 2 s) the child is killed and
  restarted. The job ends `cancelled` (or `interrupted` during shutdown).
- **Crash isolation.** Child death (signal, `os._exit`, OOM kill, broken pipe) fails only that job with
  `worker_crashed` (message names the exit code/signal, no paths); a fresh child is started.
- **Resource limits in the child (POSIX).** `RLIMIT_CORE=0`; per-job `RLIMIT_CPU` soft limit = CPU used
  so far + budget (`worker_cpu_limit_s`, default `timeout x cpu_count + 30` s, 0 disables), reset after the
  job. SIGXCPU ends the job as `timeout` ("CPU time limit"). Tested on macOS only.
- **Parent death.** The child's pipe reader exits (killing its own process group) when the API process's
  end of the pipe closes. Checked manually on macOS (SIGKILL of the parent); no automated test.
- **Shutdown.** Stop accepting; queued jobs fail `interrupted`; running jobs get `shutdown_grace_s`,
  then are cancelled (kill after `cancel_grace_s`) and fail `interrupted`; every child is stopped and
  joined. A `multiprocessing.util.Finalize` kills leftover children at interpreter exit before
  multiprocessing joins non-daemonic children. Startup still marks stale `queued`/`running` jobs
  `interrupted`.
- **Test hook.** `Settings.worker_pipeline_factory` ("module:callable") builds a fake pipeline inside the
  child. It defaults to `None`, is not read from the environment and cannot be set by any request.

### What is not enforced / remaining limitations
- **Memory:** no per-job memory limit. `RLIMIT_AS` is unreliable on macOS and conflicts with PyTorch's
  large virtual reservations on Linux; rely on container/cgroup limits (OOM kill => `worker_crashed`).
- **Windows:** no `setpgrp`/`killpg`/`resource`; kill falls back to `Process.kill()` of the child only
  (a PDF rasterizer grandchild may outlive it until its own timeout); no CPU or core-dump limits. Untested.
- **Not a sandbox:** children run as the same user with the same filesystem and network access; no
  seccomp, namespaces or privilege drop. Container-per-job remains deferred.
- **Page image and searchable-PDF export** endpoints still decode the stored upload in the API process
  (`_document_pages` in `strataocr/api/app.py`; PDFs via the short-lived rasterizer subprocess).
- A preview whose HTTP client disconnects keeps running in its child until it finishes or hits
  `preview_timeout_s`.
- Each child holds its own copy of the models (memory grows with `workers + preview_concurrency`); the
  first job in each child pays the model-load time, which counts toward that job's timeout.
- The CPU budget is per child process and includes all of its threads; on many-core machines the
  wall-clock timeout normally fires first, so RLIMIT_CPU is a backstop, not the primary limit.
