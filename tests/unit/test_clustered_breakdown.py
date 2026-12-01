"""Page-clustered uncertainty for per-language/per-script recognition rates (T-036 finding)."""

from __future__ import annotations

from strataocr.evaluation.metrics import clustered_breakdown


def rows(group: str, pages: list[tuple[int, int]]) -> list[dict]:
    return [{"group": group, "cluster": f"{group}-p{i}", "char_err": e, "chars": c, "graph_err": e, "graphs": c}
            for i, (e, c) in enumerate(pages)]


def test_few_pages_are_not_comparable_and_intervals_are_wide():
    # Hindi-like: 5 pages, two of them carry almost all errors
    hi = rows("hi", [(40, 100), (30, 100), (1, 100), (0, 100), (1, 100)])
    mr = rows("mr", [(5, 100)] * 12)
    out = clustered_breakdown(hi + mr)
    assert out["hi"]["clusters"] == 5 and out["hi"]["comparable"] is False
    assert out["mr"]["clusters"] == 12 and out["mr"]["comparable"] is True
    lo, hi_ = out["hi"]["cer_ci95"]
    assert lo <= out["hi"]["cer"] <= hi_ and hi_ - lo > 0.2  # concentrated errors -> wide interval
    assert out["mr"]["cer_ci95"] == [0.05, 0.05]  # identical pages -> no spread


def test_deterministic_and_ratio_of_totals():
    data = rows("bn", [(3, 50), (1, 80), (7, 40), (0, 60)] * 3)
    a, b = clustered_breakdown(data), clustered_breakdown(data)
    assert a == b
    assert a["bn"]["cer"] == round(33 / 690, 6)  # ratio of totals, not mean of page rates
