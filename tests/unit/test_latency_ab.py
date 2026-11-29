"""T-042: interleaved paired latency A/B (deterministic parts: order, statistics, host validity)."""

from __future__ import annotations

import numpy as np
import pytest

from strataocr.evaluation.latency_ab import host_valid, run_interleaved, summarize_ab


def test_order_alternates_per_round_and_every_pair_is_timed():
    calls: list[str] = []
    ticks = iter(range(10_000))
    times, order = run_interleaved(
        {"a": lambda b: calls.append(f"a{b}"), "b": lambda b: calls.append(f"b{b}")},
        batches=[0, 1],
        rounds=3,
        clock=lambda: float(next(ticks)),
    )
    assert order[:4] == ["0:0:a", "0:0:b", "0:1:a", "0:1:b"]  # round 0: A first
    assert order[4:8] == ["1:0:b", "1:0:a", "1:1:b", "1:1:a"]  # round 1: B first
    assert calls.count("a0") == calls.count("b0") == 3
    assert times["a"].shape == (3, 2) and np.all(times["a"] == 1.0)
    with pytest.raises(ValueError):
        run_interleaved({"a": print}, [0], 2)


def test_summary_detects_a_real_speedup_and_reports_no_difference_for_equal_models():
    rng = np.random.default_rng(0)
    t_a = 0.10 + rng.normal(0, 0.005, size=(5, 20))
    fast = summarize_ab(t_a, t_a * 0.6)
    assert fast["verdict"] == "faster" and fast["ratio_b_over_a"] == pytest.approx(0.6, abs=1e-6)
    assert fast["ci95"][1] < 1
    same = summarize_ab(t_a, t_a * rng.normal(1.0, 0.03, size=t_a.shape))
    assert same["verdict"] == "no_difference" and same["ci95"][0] <= 1 <= same["ci95"][1]
    slow = summarize_ab(t_a, t_a * 1.5)
    assert slow["verdict"] == "slower"
    assert summarize_ab(t_a, t_a * 0.6) == fast  # seeded: reproducible


def test_overloaded_host_makes_the_result_unreliable():
    calm = {"load_1m": 3.0, "cpu_count": 10}
    busy = {"load_1m": 56.5, "cpu_count": 10}
    assert host_valid(calm, calm) == (True, None)
    ok, why = host_valid(calm, busy)
    assert not ok and "not reliable" in why
