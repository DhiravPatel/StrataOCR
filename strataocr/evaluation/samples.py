"""Per-sample evaluation results and paired statistics (report_version 2, ADR-0023 amendment).

Every evaluator also writes ``evaluations/<report>.samples.jsonl.gz`` next to its report: one row per evaluated
sample (line, page or table) holding **counts only**, never text or image content. Its SHA-256 is recorded in
the report (``per_sample``) and verified before use.

Every headline metric is a ratio of summed counts (CER = sum char_err / sum chars, F = 2TP / (2TP+FP+FN), ...),
so the paired bootstrap resamples *sample indices* once and evaluates both versions on the same resamples:
``delta* = stat_B(idx) - stat_A(idx)``. The 95% percentile interval of ``delta*`` decides better/worse; an
interval that contains 0 is ``within_noise``. Resamples use a fixed seed, so results are reproducible.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from strataocr.core.errors import IntegrityError
from strataocr.core.io import atomic_write_bytes

SAMPLES_VERSION = 1
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261126
Stat = Callable[[dict[str, np.ndarray]], np.ndarray]


def _ratio(num: Callable, den: Callable) -> Stat:
    def f(s: dict[str, np.ndarray]) -> np.ndarray:
        n, d = num(s), den(s)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(d > 0, n / np.where(d > 0, d, 1), np.nan)

    return f


def _col(s: dict[str, np.ndarray], key: str) -> np.ndarray:
    """A count column, or NaN when the rows predate it (e.g. aksara counts in reports written before AER)."""
    if key in s:
        return s[key]
    return np.full(len(next(iter(s.values()))), np.nan) if s else np.array([np.nan])


def _f1(tp: str, fp: str, fn: str) -> Stat:
    return _ratio(lambda s: 2 * s[tp], lambda s: 2 * s[tp] + s[fp] + s[fn])


# task -> metric name (as in compare.METRICS) -> statistic over summed count columns
STATS: dict[str, dict[str, Stat]] = {
    "recognition": {
        "cer": _ratio(lambda s: s["char_err"], lambda s: s["chars"]),
        "ger": _ratio(lambda s: s["graph_err"], lambda s: s["graphs"]),
        "aer": _ratio(lambda s: _col(s, "aks_err"), lambda s: _col(s, "aks")),
        "wer": _ratio(lambda s: s["word_err"], lambda s: s["words"]),
        "exact_line_accuracy": _ratio(lambda s: s["exact"], lambda s: s["n"]),
        "normalized_cer": _ratio(lambda s: s["n_char_err"], lambda s: s["n_chars"]),
    },
    "detection": {
        "f_score": _f1("tp", "fp", "fn"),
        "precision": _ratio(lambda s: s["tp"], lambda s: s["tp"] + s["fp"]),
        "recall": _ratio(lambda s: s["tp"], lambda s: s["tp"] + s["fn"]),
        "small_text_recall": _ratio(lambda s: s["small_tp"], lambda s: s["small_gt"]),
    },
    "layout": {
        "f_score": _f1("tp", "fp", "fn"),
        "precision": _ratio(lambda s: s["tp"], lambda s: s["tp"] + s["fp"]),
        "recall": _ratio(lambda s: s["tp"], lambda s: s["tp"] + s["fn"]),
        "class_agnostic_f_score": _f1("ag_tp", "ag_fp", "ag_fn"),
    },
    "classification": {"accuracy": _ratio(lambda s: s["correct"], lambda s: s["n"])},
    "table": {
        "hybrid_cell_structure_f1": _ratio(lambda s: 2 * s["h_ok"], lambda s: s["h_pred"] + s["h_gt"]),
        "hybrid_table_structure_exact_accuracy": _ratio(lambda s: s["h_exact"], lambda s: s["n"]),
        "hybrid_span_cell_recall": _ratio(lambda s: s["h_span_ok"], lambda s: s["h_gt_span"]),
        "learned_cell_structure_f1": _ratio(lambda s: 2 * s["l_ok"], lambda s: s["l_pred"] + s["l_gt"]),
        "learned_table_structure_exact_accuracy": _ratio(lambda s: s["l_exact"], lambda s: s["n"]),
    },
}
# Breakdown metric per task (as in compare.BREAKDOWNS) and how one row contributes counts to each group.
GROUP_STAT: dict[str, Stat] = {
    "recognition": STATS["recognition"]["cer"],
    "detection": STATS["detection"]["f_score"],
    "layout": _f1("tp", "fp", "fn"),
    "classification": _ratio(lambda s: s["correct"], lambda s: s["n"]),  # per-class recall
    "table": STATS["table"]["hybrid_table_structure_exact_accuracy"],
}


def _row_groups(task: str, row: dict) -> dict[str, dict]:
    if task == "recognition":
        return {row["language"]: row} if row.get("language") else {}
    if task == "detection":
        return {row["layout"]: row} if row.get("layout") else {}
    if task == "layout":
        return {c: {"tp": v[0], "fp": v[1], "fn": v[2]} for c, v in (row.get("per_class") or {}).items()}
    if task == "classification":
        return {row["label"]: row}
    if task == "table":
        return {g: row for g in row.get("groups") or []}
    return {}


# ----------------------------------------------------------------------------- storage
def samples_name(report_name: str) -> str:
    return report_name.removesuffix(".json") + ".samples.jsonl.gz"


def write_samples(artifact_dir: str | Path, report_name: str, task: str, rows: list[dict]) -> dict:
    """Write rows (sorted by id, deterministic gzip) and return the report's ``per_sample`` reference."""
    rows = sorted(rows, key=lambda r: str(r["id"]))
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("per-sample ids must be unique")
    raw = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        gz.write(raw)
    data = buf.getvalue()
    name = samples_name(report_name)
    atomic_write_bytes(Path(artifact_dir) / "evaluations" / name, data)
    return {"version": SAMPLES_VERSION, "file": name, "sha256": hashlib.sha256(data).hexdigest(), "count": len(rows),
            "content": "counts only (no text or image content)"}


def load_samples(report_dir: str | Path, report: dict) -> list[dict] | None:
    """Rows for a report, or None when the report has none (report_version 1). Checksum-verified."""
    ref = report.get("per_sample")
    if not isinstance(ref, dict) or not isinstance(ref.get("file"), str) or "/" in ref["file"] or "\\" in ref["file"]:
        return None
    path = Path(report_dir) / ref["file"]
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data).hexdigest() != ref.get("sha256"):
        raise IntegrityError(f"per-sample file {ref['file']} does not match the checksum in its report")
    return [json.loads(line) for line in gzip.decompress(data).decode("utf-8").splitlines() if line]


# ----------------------------------------------------------------------------- statistics
def _num(v) -> float:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else float(v is True)


def _columns(rows: list[dict], keys: set[str]) -> dict[str, np.ndarray]:
    """Numeric count columns only (labels and group names are not counts)."""
    numeric = {k for k in keys if any(isinstance(r.get(k), (int, float)) for r in rows)}
    return {k: np.array([_num(r.get(k, 0)) for r in rows]) for k in numeric}


def paired_bootstrap(stat: Stat, a_rows: list[dict], b_rows: list[dict], *, resamples: int = BOOTSTRAP_RESAMPLES,
                     seed: int = BOOTSTRAP_SEED) -> dict | None:
    """Paired percentile bootstrap of stat(B) - stat(A); rows are aligned by position (same sample ids)."""
    n = len(a_rows)
    if n == 0 or n != len(b_rows):
        return None
    keys = set().union(*(r.keys() for r in a_rows), *(r.keys() for r in b_rows)) - {"id", "language", "layout",
                                                                                       "label", "groups", "per_class"}
    ca, cb = _columns(a_rows, keys), _columns(b_rows, keys)
    for k in set(ca) ^ set(cb):  # a count present on one side only is zero on the other
        (cb if k in ca else ca)[k] = np.zeros(n)
    point = float(stat({k: v.sum(keepdims=True) for k, v in cb.items()})[0]
                  - stat({k: v.sum(keepdims=True) for k, v in ca.items()})[0])
    if not np.isfinite(point):
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))
    sa = {k: v[idx].sum(axis=1) for k, v in ca.items()}
    sb = {k: v[idx].sum(axis=1) for k, v in cb.items()}
    deltas = stat(sb) - stat(sa)
    deltas = deltas[np.isfinite(deltas)]
    if len(deltas) < resamples // 2:
        return None
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    # two-sided bootstrap p-value for H0: delta = 0 (share of resampled deltas on the other side of 0), bounded
    p = min(1.0, 2 * min(float(np.mean(deltas <= 0)), float(np.mean(deltas >= 0))))
    return {"delta": round(point, 6), "ci95": [round(float(lo), 6), round(float(hi), 6)],
            "p_value": round(max(p, 1 / len(deltas)), 4), "resamples": int(len(deltas)), "seed": seed, "n": n}


def align(a_rows: list[dict], b_rows: list[dict]) -> tuple[list[dict], list[dict]] | None:
    """Align two row lists by sample id; None unless both cover exactly the same samples."""
    ma, mb = {r["id"]: r for r in a_rows}, {r["id"]: r for r in b_rows}
    if set(ma) != set(mb) or len(ma) != len(a_rows) or len(mb) != len(b_rows):
        return None
    ids = sorted(ma, key=str)
    return [ma[i] for i in ids], [mb[i] for i in ids]


def group_rows(task: str, rows: list[dict], group: str) -> list[dict]:
    """Per-row counts for one breakdown group (rows outside the group contribute zeros)."""
    out = []
    for r in rows:
        g = _row_groups(task, r).get(group)
        if task == "classification":
            out.append({"correct": r["correct"], "n": 1} if g is not None else {"correct": 0, "n": 0})
        else:
            out.append(dict(g) if g is not None else {})
    return out
