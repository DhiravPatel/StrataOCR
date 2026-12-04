"""Compare two versions of a model family on the *same* held-out data (T-021, ADR-0023).

Only evaluation reports written by ``strataocr evaluate`` are used (no recomputation, no fabricated numbers).
Two reports are paired only when they were computed on byte-identical split annotations
(``dataset.split_annotations_sha256``) of the same dataset id and split. A pair is *comparable* only when the
evaluation methodology also matches (decoder, matching rule, preprocessing, structure version...; batch size and
timing notes are ignored).

Noise: reports carry aggregate counts, not per-sample results, so no paired significance test is possible. For
metrics that are proportions over ``n`` units (accuracy, recall, character error rate...) a change is reported as
``within_noise`` when ``|delta| <= 1.96 * sqrt(pa(1-pa)/na + pb(1-pb)/nb)``. This unpaired normal approximation is
conservative for paired data and only approximate for F-scores and error rates; it is labelled as such.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from strataocr.core.errors import NotFound

IGNORED_METHODOLOGY = frozenset({"batch_size", "timing"})
COLLAPSE_MIN_SUPPORT = 20  # groups smaller than this are too noisy to flag
Getter = Callable[[dict], Any]


def _get(path: tuple[str, ...]) -> Getter:
    def g(r: dict) -> Any:
        cur: Any = r
        for k in path:
            if not isinstance(cur, dict) or k not in cur:
                return None
            cur = cur[k]
        return cur

    return g


def _sum(r: dict, path: tuple[str, ...], keys: tuple[str, ...]) -> int | None:
    groups = _get(path)(r)
    if not isinstance(groups, dict):
        return None
    try:
        return int(sum(sum(int(v.get(k, 0)) for k in keys) for v in groups.values()))
    except (TypeError, ValueError, AttributeError):
        return None


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


# task -> [(name, value getter, higher_is_better, n getter | None)]
_RS = ("metrics", "strict", "overall")
_RN = ("metrics", "normalized", "overall")
METRICS: dict[str, list[tuple[str, Getter, bool, Getter | None]]] = {
    "recognition": [
        ("cer", _get((*_RS, "cer")), False, _get((*_RS, "chars"))),
        ("ger", _get((*_RS, "ger")), False, _get((*_RS, "graphemes"))),
        ("aer", _get((*_RS, "aer")), False, _get((*_RS, "aksaras"))),
        ("wer", _get((*_RS, "wer")), False, _get((*_RS, "words"))),
        ("exact_line_accuracy", _get((*_RS, "exact_line_accuracy")), True, _get((*_RS, "samples"))),
        ("normalized_cer", _get((*_RN, "cer")), False, _get((*_RN, "chars"))),
    ],
    "detection": [
        ("f_score", _get(("metrics", "f_score")), True,
         lambda r: _n_pair(r, ("metrics",), ("true_positives", "false_negatives"))),
        ("precision", _get(("metrics", "precision")), True,
         lambda r: _n_pair(r, ("metrics",), ("true_positives", "false_positives"))),
        ("recall", _get(("metrics", "recall")), True,
         lambda r: _n_pair(r, ("metrics",), ("true_positives", "false_negatives"))),
        ("small_text_recall", _get(("metrics", "small_text_recall")), True, _get(("metrics", "small_text_gt"))),
    ],
    "layout": [
        ("f_score", _get(("metrics", "f_score")), True,
         lambda r: _sum(r, ("metrics", "per_class"), ("true_positives", "false_negatives"))),
        ("precision", _get(("metrics", "precision")), True,
         lambda r: _sum(r, ("metrics", "per_class"), ("true_positives", "false_positives"))),
        ("recall", _get(("metrics", "recall")), True,
         lambda r: _sum(r, ("metrics", "per_class"), ("true_positives", "false_negatives"))),
        ("macro_f_score", _get(("metrics", "macro_f_score")), True, None),
        ("class_agnostic_f_score", _get(("metrics", "class_agnostic_f_score")), True, None),
    ],
    "classification": [
        ("accuracy", _get(("metrics", "accuracy")), True, _get(("metrics", "pages"))),
    ],
    "table": [
        ("hybrid_cell_structure_f1", _get(("hybrid", "metrics", "cell_structure_f1")), True,
         _get(("hybrid", "metrics", "cells"))),
        ("hybrid_table_structure_exact_accuracy", _get(("hybrid", "metrics", "table_structure_exact_accuracy")), True,
         _get(("hybrid", "metrics", "tables"))),
        ("hybrid_span_cell_recall", _get(("hybrid", "metrics", "span_cell_recall")), True,
         _get(("hybrid", "metrics", "gt_span_cells"))),
        ("learned_cell_structure_f1", _get(("metrics", "cell_structure_f1")), True, _get(("metrics", "cells"))),
        ("learned_table_structure_exact_accuracy", _get(("metrics", "table_structure_exact_accuracy")), True,
         _get(("metrics", "tables"))),
    ],
}
# The metric the release-candidate replacement rule uses (strataocr/release/candidate.py PRIMARY_METRIC).
PRIMARY = {"recognition": "cer", "detection": "f_score", "layout": "f_score", "classification": "accuracy",
           "table": "hybrid_cell_structure_f1"}
# task -> (label, groups getter, metric key, higher_is_better, n keys summed inside each group)
BREAKDOWNS: dict[str, tuple[str, Getter, str, bool, tuple[str, ...]]] = {
    "recognition": ("by_language", _get(("metrics", "strict", "by_language")), "cer", False, ("chars",)),
    "detection": ("by_layout", _get(("by_layout",)), "f_score", True, ("true_positives", "false_negatives")),
    "layout": ("per_class", _get(("metrics", "per_class")), "f_score", True, ("true_positives", "false_negatives")),
    "classification": ("per_class", _get(("metrics", "per_class")), "recall", True, ("support",)),
    "table": ("breakdown", _get(("hybrid", "metrics", "breakdown")), "table_structure_exact_accuracy", True,
              ("tables",)),
}


def _n_pair(r: dict, path: tuple[str, ...], keys: tuple[str, ...]) -> int | None:
    g = _get(path)(r)
    if not isinstance(g, dict):
        return None
    vals = [g.get(k) for k in keys]
    ints = [v for v in vals if isinstance(v, int) and not isinstance(v, bool)]
    return sum(ints) if len(ints) == len(vals) else None


def noise_band(pa: float, na: int | None, pb: float, nb: int | None) -> float | None:
    if not na or not nb or not (0.0 <= pa <= 1.0 and 0.0 <= pb <= 1.0):
        return None
    return 1.96 * math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)


def _change(a: float | None, b: float | None, higher: bool, noise: float | None) -> str | None:
    if a is None or b is None:
        return None
    d = b - a
    if d == 0:
        return "equal"
    if noise is None:
        return "untested"  # no uncertainty estimate: show the difference, claim nothing
    if abs(d) <= noise:
        return "within_noise"
    return "better" if (d > 0) == higher else "worse"


def _row(name: str, a: float | None, b: float | None, higher: bool, na: Any, nb: Any) -> dict:
    noise = noise_band(a, na, b, nb) if a is not None and b is not None else None
    return {"metric": name, "a": a, "b": b, "delta": None if a is None or b is None else round(b - a, 6),
            "higher_is_better": higher, "n_a": na, "n_b": nb,
            "noise_95": None if noise is None else round(noise, 6), "change": _change(a, b, higher, noise)}


def methodology_differences(ra: dict, rb: dict) -> list[str]:
    ma, mb = ra.get("methodology") or {}, rb.get("methodology") or {}
    if not isinstance(ma, dict) or not isinstance(mb, dict):
        return [] if ma == mb else ["methodology"]
    keys = (set(ma) | set(mb)) - IGNORED_METHODOLOGY
    return sorted(k for k in keys if ma.get(k) != mb.get(k))


def _paired_change(row: dict, boot: dict | None) -> dict:
    """Decide better/worse from a paired bootstrap interval (excludes 0) instead of the unpaired band."""
    if boot is None:
        return row | {"test": "unpaired_normal_approx" if row.get("noise_95") is not None else None}
    lo, hi = boot["ci95"]
    if row["a"] == row["b"]:
        change = "equal"
    elif lo > 0 or hi < 0:
        change = "better" if (hi < 0) != row["higher_is_better"] else "worse"
    else:
        change = "within_noise"
    return row | {"test": "paired_bootstrap", "paired": boot, "change": change}


def compare_reports(ra: dict, rb: dict, samples: tuple[list[dict], list[dict]] | None = None) -> dict:
    """Compare two reports already known to be on the same split annotations. ``samples``: aligned per-sample
    rows of both versions (same ids) -> paired bootstrap decides; otherwise the unpaired band is used."""
    from strataocr.evaluation.samples import GROUP_STAT, STATS, group_rows, paired_bootstrap

    task = ra.get("task") or rb.get("task")
    ds = ra.get("dataset") or {}
    reasons, warnings = [], []
    if ra.get("task") != rb.get("task"):
        reasons.append(f"different tasks ({ra.get('task')} vs {rb.get('task')})")
    diffs = methodology_differences(ra, rb)
    if diffs:
        reasons.append("evaluation methodology differs: " + ", ".join(diffs))
    if task not in METRICS:
        reasons.append(f"no comparison spec for task {task!r}")
    if ds.get("origin") == "synthetic":
        warnings.append("synthetic data: says nothing about accuracy on real documents")
    if (ds.get("manifest_sha256") != (rb.get("dataset") or {}).get("manifest_sha256")):
        warnings.append("manifest files differ (same split annotations): check license/metadata changes")
    if ra.get("evaluator_git_commit") != rb.get("evaluator_git_commit"):
        warnings.append("reports were produced by different evaluator code versions")
    if ra.get("samples") != rb.get("samples"):
        reasons.append(f"different sample counts ({ra.get('samples')} vs {rb.get('samples')})")
    out: dict = {
        "task": task,
        "dataset": {"id": ds.get("id"), "version": ds.get("version"), "origin": ds.get("origin"),
                    "split": ra.get("split"), "split_annotations_sha256": ds.get("split_annotations_sha256"),
                    "samples": ra.get("samples")},
        "evaluated_at": {"a": ra.get("created_at"), "b": rb.get("created_at")},
        "comparable": not reasons, "reasons": reasons, "warnings": warnings,
        "metrics": [], "primary": None, "breakdown": None,
    }
    if task not in METRICS:
        return out
    paired = samples is not None and not reasons
    out["statistics"] = ("paired bootstrap over per-sample results (same sample ids)" if paired else
                         "unpaired normal approximation from aggregate counts (no per-sample results on both sides)")
    for name, get, higher, nget in METRICS[task]:
        a, b = _num(get(ra)), _num(get(rb))
        if a is None and b is None:
            continue
        row = _row(name, a, b, higher, nget(ra) if nget else None, nget(rb) if nget else None)
        stat = STATS.get(task, {}).get(name)
        boot = paired_bootstrap(stat, *samples) if paired and stat and samples else None
        out["metrics"].append(_paired_change(row, boot))
    prim = next((m for m in out["metrics"] if m["metric"] == PRIMARY.get(task)), None)
    if prim is not None and prim["delta"] is not None:
        ok = prim["delta"] >= 0 if prim["higher_is_better"] else prim["delta"] <= 0
        out["primary"] = prim | {"b_at_least_as_good": bool(ok and out["comparable"]),
                                 "rule": "same rule as release-candidate replacement: at least as good, no tolerance"}
    label, gget, key, higher, nkeys = BREAKDOWNS[task]
    ga, gb = gget(ra), gget(rb)
    if isinstance(ga, dict) or isinstance(gb, dict):
        ga, gb = ga if isinstance(ga, dict) else {}, gb if isinstance(gb, dict) else {}
        rows = []
        for k in sorted(set(ga) | set(gb)):
            va, vb = ga.get(k) or {}, gb.get(k) or {}
            na = sum(int(va.get(x, 0) or 0) for x in nkeys) if isinstance(va, dict) else None
            nb = sum(int(vb.get(x, 0) or 0) for x in nkeys) if isinstance(vb, dict) else None
            row = _row(key, _num(va.get(key)) if isinstance(va, dict) else None,
                       _num(vb.get(key)) if isinstance(vb, dict) else None, higher, na or None, nb or None)
            boot = None
            if paired and samples and row["a"] is not None and row["b"] is not None:
                boot = paired_bootstrap(GROUP_STAT[task], group_rows(task, samples[0], k),
                                        group_rows(task, samples[1], k))
            rows.append({"group": k, **_paired_change(row, boot)})
        out["breakdown"] = {"by": label, "metric": key, "rows": rows}
        for r in rows:  # an aggregate "within noise" can hide one collapsed group (found: RC1 layout page_number)
            a_v, b_v, n = r["a"], r["b"], min(r["n_a"] or 0, r["n_b"] or 0)
            if r["change"] == "worse" and r.get("test") == "paired_bootstrap" and a_v is not None and b_v is not None \
                    and n >= COLLAPSE_MIN_SUPPORT:
                lost = (a_v - b_v) / a_v if higher and a_v > 0 else (b_v - a_v) / max(b_v, 1e-9) if not higher else 0
                if lost > 0.5:
                    out["warnings"].append(f"{label} {r['group']}: {key} {a_v:.4f} -> {b_v:.4f} (significantly worse, "
                                           f"n={n}); the aggregate metric can hide this")
    return out


def load_reports(artifact_dir: str | Path) -> list[dict]:
    """Held-out evaluation reports of an artifact (JSON written by `strataocr evaluate`)."""
    d = Path(artifact_dir) / "evaluations"
    if not d.is_dir():
        return []
    out = []
    for f in sorted(d.glob("*.json")):
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # an unreadable report is skipped, never guessed
        if isinstance(r, dict) and isinstance(r.get("dataset"), dict):
            out.append(r | {"_dir": str(d)})  # internal: where its per-sample file lives
    return out


def _key(r: dict) -> tuple:
    ds = r["dataset"]
    return (ds.get("id"), ds.get("version"), r.get("split"), ds.get("split_annotations_sha256"))


def report_summary(r: dict) -> dict:
    """Public summary of one report: dataset identity + headline metrics. No samples, no error examples."""
    task = r.get("task")
    ds = r["dataset"]
    metrics = {}
    for name, get, _higher, _n in METRICS.get(task or "", []):
        v = _num(get(r))
        if v is not None:
            metrics[name] = v
    return {"task": task, "dataset": {"id": ds.get("id"), "version": ds.get("version"), "origin": ds.get("origin"),
                                      "license": ds.get("license"),
                                      "split_annotations_sha256": ds.get("split_annotations_sha256")},
            "split": r.get("split"), "samples": r.get("samples"), "created_at": r.get("created_at"),
            "evaluator_git_commit": r.get("evaluator_git_commit"), "metrics": metrics,
            "primary_metric": PRIMARY.get(task or "")}


def compare_artifacts(art_a: str | Path, art_b: str | Path) -> dict:
    ra, rb = load_reports(art_a), load_reports(art_b)
    if not ra and not rb:
        raise NotFound("neither version has a held-out evaluation report; run `strataocr evaluate`")
    from strataocr.evaluation.samples import align, load_samples

    by_a, by_b = {_key(r): r for r in ra}, {_key(r): r for r in rb}
    shared = sorted(set(by_a) & set(by_b), key=lambda k: tuple(str(x) for x in k))
    comparisons = []
    for k in shared:
        sa, sb = load_samples(by_a[k]["_dir"], by_a[k]), load_samples(by_b[k]["_dir"], by_b[k])
        aligned = align(sa, sb) if sa is not None and sb is not None else None
        comparisons.append(compare_reports(by_a[k], by_b[k], aligned))
    return {
        "comparisons": comparisons,
        "only_a": [report_summary(by_a[k]) for k in sorted(set(by_a) - set(by_b), key=str)],
        "only_b": [report_summary(by_b[k]) for k in sorted(set(by_b) - set(by_a), key=str)],
        "methodology": "Reports are paired by identical split annotations (SHA-256). When both reports have "
                       "per-sample results for the same samples (report_version 2), better/worse is decided by a "
                       "paired percentile bootstrap (95% CI of the difference excludes 0; fixed seed). Otherwise "
                       "noise_95 is an approximate, unpaired 95% band from the reported counts.",
    }
