"""Minimal in-process Prometheus text-format metrics (no client library, no external service)."""

from __future__ import annotations

import threading
from collections import defaultdict

BUCKETS_MS = (10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000)


def _esc(v: str) -> str:
    return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests: dict[tuple[str, str, int], int] = defaultdict(int)
        self.duration_sum: dict[str, float] = defaultdict(float)
        self.duration_count: dict[str, int] = defaultdict(int)
        self.duration_buckets: dict[tuple[str, float], int] = defaultdict(int)

    def observe(self, method: str, route: str, status: int, duration_ms: float) -> None:
        with self._lock:
            self.requests[(method, route, status)] += 1
            self.duration_sum[route] += duration_ms
            self.duration_count[route] += 1
            for b in BUCKETS_MS:
                if duration_ms <= b:
                    self.duration_buckets[(route, b)] += 1

    def render(self, gauges: dict[str, list[tuple[dict, float]]]) -> str:
        lines = ["# HELP strataocr_http_requests_total HTTP requests by method, route template and status",
                 "# TYPE strataocr_http_requests_total counter"]
        with self._lock:
            for (m, r, s), n in sorted(self.requests.items()):
                lines.append(f'strataocr_http_requests_total{{method="{_esc(m)}",route="{_esc(r)}",status="{s}"}} {n}')
            lines += ["# HELP strataocr_http_request_duration_ms Request latency (ms)",
                      "# TYPE strataocr_http_request_duration_ms histogram"]
            for route in sorted(self.duration_count):
                for b in BUCKETS_MS:
                    lines.append(f'strataocr_http_request_duration_ms_bucket{{route="{_esc(route)}",le="{b}"}} '
                                 f"{self.duration_buckets[(route, b)]}")
                lines.append(f'strataocr_http_request_duration_ms_bucket{{route="{_esc(route)}",le="+Inf"}} '
                             f"{self.duration_count[route]}")
                lines.append(f'strataocr_http_request_duration_ms_sum{{route="{_esc(route)}"}} '
                             f"{round(self.duration_sum[route], 3)}")
                lines.append(f'strataocr_http_request_duration_ms_count{{route="{_esc(route)}"}} '
                             f"{self.duration_count[route]}")
        for name, samples in sorted(gauges.items()):
            lines.append(f"# TYPE {name} gauge")
            for labels, value in samples:
                lab = ",".join(f'{k}="{_esc(v)}"' for k, v in sorted(labels.items()))
                lines.append(f"{name}{{{lab}}} {value}" if lab else f"{name} {value}")
        return "\n".join(lines) + "\n"
