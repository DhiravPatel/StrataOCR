"""Interleaved, paired latency A/B of two recognizer versions on the same line batches (T-042).

Latency figures inside evaluation reports are taken once, under whatever load the host had at the time, so two reports
cannot be compared for speed. This benchmark runs both versions on the *same* batches, alternating which version
goes first in every round (A,B / B,A / ...), so slow drifts in host load affect both sides. Per batch it takes the
median over rounds; the result is the median over batches of the time ratio B/A with a seeded bootstrap 95% CI over
batches.

It refuses to call itself valid when the host load average exceeds the CPU count at the start or the end: on an
overloaded machine latency measures the other workloads, not the models.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from strataocr.core.errors import ValidationFailed

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261128


def host_state() -> dict:
    load1, load5, load15 = os.getloadavg()
    return {
        "load_1m": round(load1, 2),
        "load_5m": round(load5, 2),
        "load_15m": round(load15, 2),
        "cpu_count": os.cpu_count() or 1,
    }


def host_valid(before: dict, after: dict) -> tuple[bool, str | None]:
    worst = max(before["load_1m"], after["load_1m"])
    cpus = before["cpu_count"]
    if worst > cpus:
        return False, f"host 1-minute load average reached {worst} on {cpus} CPUs; latency is not reliable"
    return True, None


def run_interleaved(
    models: Mapping[str, Callable[[Any], object]],
    batches: Sequence[object],
    rounds: int,
    sync: Callable[[], None] = lambda: None,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Time every model on every batch for ``rounds`` rounds; even rounds run A then B, odd rounds B then A.
    Returns per-model arrays (rounds, batches) of seconds and the execution order (for auditing)."""
    names = list(models)
    if len(names) != 2:
        raise ValueError("exactly two models are compared")
    times = {n: np.zeros((rounds, len(batches))) for n in names}
    order_log: list[str] = []
    for r in range(rounds):
        order = names if r % 2 == 0 else names[::-1]
        for k, batch in enumerate(batches):
            for n in order:
                sync()
                t0 = clock()
                models[n](batch)
                sync()
                times[n][r, k] = clock() - t0
                order_log.append(f"{r}:{k}:{n}")
    return times, order_log


def summarize_ab(
    t_a: np.ndarray, t_b: np.ndarray, *, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> dict:
    """t_a, t_b: (rounds, batches) seconds. Ratio B/A per batch (medians over rounds), median over batches, and a
    percentile bootstrap CI over batches. ``faster``/``slower`` only when the CI excludes 1."""
    med_a, med_b = np.median(t_a, axis=0), np.median(t_b, axis=0)
    if np.any(med_a <= 0):
        raise ValidationFailed("non-positive timing for A; cannot form ratios")
    ratios = med_b / med_a
    point = float(np.median(ratios))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ratios), size=(resamples, len(ratios)))
    boot = np.median(ratios[idx], axis=1)
    lo, hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
    verdict = "faster" if hi < 1 else "slower" if lo > 1 else "no_difference"
    return {
        "ratio_b_over_a": round(point, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "verdict": verdict,
        "median_batch_seconds": {"a": round(float(np.median(med_a)), 5), "b": round(float(np.median(med_b)), 5)},
        "batches": int(len(ratios)),
        "rounds": int(t_a.shape[0]),
        "resamples": resamples,
        "seed": seed,
    }


def recognizer_latency_ab(
    art_a: str | Path,
    art_b: str | Path,
    manifest: str | Path,
    split: str = "test",
    *,
    device: str = "auto",
    batch_size: int = 32,
    rounds: int = 5,
    max_batches: int = 20,
    out_file: Path | None = None,
) -> dict:
    import cv2
    import torch

    from strataocr.core.io import atomic_write_json, safe_join
    from strataocr.data.validate import validate_dataset
    from strataocr.recognition.inference import Recognizer
    from strataocr.training.data import load_line_records

    if rounds < 2 or max_batches < 2:
        raise ValidationFailed("need at least 2 rounds and 2 batches")
    if not validate_dataset(Path(manifest), purpose="evaluation").passed:
        raise ValidationFailed("benchmark dataset failed validation")
    root, records = load_line_records(Path(manifest), split, batch_size * max_batches)
    images = []
    for r in records:
        img = cv2.imread(str(safe_join(root, r.image)), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValidationFailed(f"cannot decode {r.id}")
        images.append(img)
    batches = [images[i : i + batch_size] for i in range(0, len(images), batch_size)]
    batches = [b for b in batches if len(b) == batch_size] or batches  # equal-sized batches when possible
    rec_a, rec_b = Recognizer.from_artifact(art_a, device), Recognizer.from_artifact(art_b, device)
    dev = rec_a.device

    def sync() -> None:
        if dev == "mps":
            torch.mps.synchronize()
        elif dev == "cuda":
            torch.cuda.synchronize()

    models = {
        "a": lambda b: rec_a.recognize(b, batch_size=len(b)),
        "b": lambda b: rec_b.recognize(b, batch_size=len(b)),
    }
    for fn in models.values():  # warm-up (kernels, allocator), excluded
        fn(batches[0])
        fn(batches[0])
    before = host_state()
    times, order = run_interleaved(models, batches, rounds, sync)
    after = host_state()
    valid, reason = host_valid(before, after)
    summary = summarize_ab(times["a"], times["b"])
    if not valid:
        summary["verdict"] = "unreliable"
    out = {
        "task": "recognizer_latency_ab",
        "created_at": datetime.now(UTC).isoformat(),
        "a": {"version": rec_a.provenance.model_version, "parameters": rec_a.provenance.parameter_count},
        "b": {"version": rec_b.provenance.model_version, "parameters": rec_b.provenance.parameter_count},
        "dataset_split": f"{Path(manifest).parent.name}:{split}",
        "lines": len(images),
        "batch_size": batch_size,
        "device": dev,
        "host": {"before": before, "after": after},
        "valid": valid,
        "invalid_reason": reason,
        **summary,
        "methodology": "same batches for both versions; order alternates per round (A,B / B,A); per-batch median over "
        "rounds; ratio B/A median over batches; seeded percentile bootstrap over batches; accelerator "
        "synchronized around each call; 2 warm-up calls per version excluded",
        "execution_order_sample": order[:8],
    }
    if out_file:
        atomic_write_json(out_file, out)
    return out
