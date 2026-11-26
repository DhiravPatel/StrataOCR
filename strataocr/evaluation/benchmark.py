"""End-to-end performance benchmark (spec §6 "End-to-end and operations").

Measures, for the full pipeline as configured (detector, recognizer, orientation, layout, tables, fields):
- per-page wall-clock latency (p50/p95/p99, mean) after warm-up pages that are excluded,
- pages per second (sequential, batch size 1 page),
- per-stage timings reported by the pipeline,
- peak resident memory of this process (sampled every 50 ms) and accelerator memory where available,
- average process CPU utilisation, model artifact sizes, hardware/OS/runtime versions, git commit.
Accuracy is NOT measured here; use the evaluation reports for that.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import psutil
import torch

from strataocr.core.device import detect_device
from strataocr.core.env import git_commit, runtime_versions
from strataocr.core.io import atomic_write_json, safe_join
from strataocr.preprocessing.input import read_gray
from strataocr.training.detection import load_page_records

BENCHMARK_VERSION = 1


class _MemorySampler(threading.Thread):
    def __init__(self, interval: float = 0.05):
        super().__init__(daemon=True)
        self.proc = psutil.Process()
        self.interval = interval
        self.peak_rss = 0
        self.stop_event = threading.Event()

    def run(self) -> None:
        while not self.stop_event.is_set():
            self.peak_rss = max(self.peak_rss, self.proc.memory_info().rss)
            time.sleep(self.interval)


def _pct(values: list[float]) -> dict:
    if not values:
        return {}
    a = np.asarray(values)
    return {"p50": round(float(np.percentile(a, 50)), 2), "p95": round(float(np.percentile(a, 95)), 2),
            "p99": round(float(np.percentile(a, 99)), 2), "mean": round(float(a.mean()), 2),
            "max": round(float(a.max()), 2)}


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def run_benchmark(pipe, manifest: str | Path, split: str = "test", *, max_pages: int | None = 40,
                  warmup: int = 2, artifacts: str | Path = "artifacts", out_file: Path | None = None) -> dict:
    root, recs = load_page_records(Path(manifest), split, (max_pages or 0) + warmup or None)
    pages = [read_gray(safe_join(root, r.image)) for r in recs]
    if len(pages) <= warmup:
        raise ValueError("not enough pages for warm-up plus measurement")
    device = pipe.detector.device
    proc = psutil.Process()
    for g in pages[:warmup]:
        pipe.process_pages([g], source={})
    if device == "mps":
        torch.mps.synchronize()
    sampler = _MemorySampler()
    sampler.start()
    cpu_t0 = proc.cpu_times()
    wall0 = time.perf_counter()
    latencies: list[float] = []
    stages: dict[str, list[float]] = defaultdict(list)
    words = 0
    sizes = []
    for g in pages[warmup:]:
        t = time.perf_counter()
        res = pipe.process_pages([g], source={})
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t) * 1000)
        page = res.pages[0]
        for k, v in page.timings_ms.items():
            stages[k].append(v)
        words += sum(len(ln.words) for b in page.blocks for ln in b.lines)
        sizes.append((page.width, page.height))
    wall = time.perf_counter() - wall0
    cpu_t1 = proc.cpu_times()
    sampler.stop_event.set()
    sampler.join()
    cpu_used = (cpu_t1.user - cpu_t0.user) + (cpu_t1.system - cpu_t0.system)
    accel = {}
    if device == "mps":
        accel = {"mps_driver_allocated_gb": round(torch.mps.driver_allocated_memory() / 1e9, 3)}
    elif device == "cuda":
        accel = {"cuda_max_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3)}
    refs = pipe.process_pages([], source={}).models
    model_sizes = {}
    for name, ref in refs.items():
        d = Path(artifacts) / "models" / ref.family / ref.version
        if d.is_dir():
            model_sizes[name] = {"version": ref.version, "bytes": _dir_size(d)}
    n = len(latencies)
    out = {
        "benchmark_version": BENCHMARK_VERSION, "created_at": datetime.now(UTC).isoformat(),
        "dataset": {"manifest": str(manifest), "split": split}, "pages_measured": n, "warmup_pages": warmup,
        "page_size_px": {"median_width": int(np.median([s[0] for s in sizes])),
                         "median_height": int(np.median([s[1] for s in sizes]))},
        "throughput": {"pages_per_second": round(n / wall, 3), "words_per_second": round(words / wall, 1),
                       "wall_seconds": round(wall, 2)},
        "latency_ms": _pct(latencies),
        "stage_latency_ms": {k: _pct(v) for k, v in sorted(stages.items())},
        "resources": {"peak_rss_gb": round(sampler.peak_rss / 1e9, 3),
                      "avg_cpu_percent_of_one_core": round(100 * cpu_used / wall, 1), **accel},
        "models": {k: v.model_dump() for k, v in refs.items()}, "model_artifact_sizes": model_sizes,
        "pipeline_config": {k: (v if isinstance(v, int | float | str | bool) else str(v))
                            for k, v in vars(pipe.cfg).items()},
        "hardware": detect_device(device).to_dict(), "runtime": runtime_versions(), "git_commit": git_commit(),
        "methodology": "sequential single-page process_pages() calls on pre-decoded grayscale pages (decode time "
                       "excluded); accelerator synchronized after each page; warm-up pages excluded; RSS sampled "
                       "every 50 ms in-process. Other machine load is not controlled — record it alongside.",
        "machine_load_avg_1m_at_end": round(psutil.getloadavg()[0], 2),
    }
    if out_file:
        atomic_write_json(out_file, out)
    return out
