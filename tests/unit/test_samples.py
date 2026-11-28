"""Per-sample results (report_version 2) and the paired bootstrap used by model comparisons."""

from __future__ import annotations

import gzip
import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from strataocr.core.errors import IntegrityError
from strataocr.evaluation.compare import compare_reports
from strataocr.evaluation.metrics import evaluate_pairs, sample_row
from strataocr.evaluation.samples import STATS, align, load_samples, paired_bootstrap, write_samples

text = st.text(alphabet="abc दि ", max_size=12)


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(text, text, st.sampled_from(["en", "hi"])), min_size=1, max_size=20))
def test_sample_rows_sum_to_the_report_totals(pairs):
    """Rows and totals come from the same counting code: the bootstrap's point estimate equals the report."""
    rows = [sample_row(str(i), r, h, lang) for i, (r, h, lang) in enumerate(pairs)]
    o = evaluate_pairs(pairs)["strict"]["overall"]
    assert sum(r["char_err"] for r in rows) == o["char_errors"] and sum(r["chars"] for r in rows) == o["chars"]
    assert (
        sum(r["graph_err"] for r in rows) == o["grapheme_errors"]
        and sum(r["word_err"] for r in rows) == o["word_errors"]
    )
    n = evaluate_pairs(pairs)["normalized"]["overall"]
    assert sum(r["n_char_err"] for r in rows) == n["char_errors"]


def test_sidecar_is_deterministic_checksummed_and_contains_no_text(tmp_path):
    rows = [sample_row("b", "secret text", "secret texx", "en"), sample_row("a", "x", "x", "en")]
    ref = write_samples(tmp_path, "r.json", "recognition", rows)
    data = (tmp_path / "evaluations" / ref["file"]).read_bytes()
    assert b"secret" not in gzip.decompress(data)
    assert write_samples(tmp_path, "r.json", "recognition", list(reversed(rows)))["sha256"] == ref["sha256"]
    loaded = load_samples(tmp_path / "evaluations", {"per_sample": ref})
    assert [r["id"] for r in loaded] == ["a", "b"]
    (tmp_path / "evaluations" / ref["file"]).write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(IntegrityError):
        load_samples(tmp_path / "evaluations", {"per_sample": ref})
    assert load_samples(tmp_path, {"per_sample": {**ref, "file": "../evaluations/" + ref["file"]}}) is None
    assert load_samples(tmp_path, {}) is None  # report_version 1
    with pytest.raises(ValueError):
        write_samples(tmp_path, "r.json", "recognition", [rows[0], rows[0]])


def rec_rows(errors: list[int], chars: int = 20) -> list[dict]:
    return [{"id": str(i), "char_err": e, "chars": chars, "n": 1} for i, e in enumerate(errors)]


def test_paired_bootstrap_identity_improvement_and_reproducibility():
    cer = STATS["recognition"]["cer"]
    same = paired_bootstrap(cer, rec_rows([1, 2, 0, 3] * 50), rec_rows([1, 2, 0, 3] * 50))
    assert same["delta"] == 0 and same["ci95"] == [0.0, 0.0]
    a, b = rec_rows([2] * 300), rec_rows([1] * 300)
    better = paired_bootstrap(cer, a, b)
    assert better["delta"] == pytest.approx(-0.05) and better["ci95"][1] < 0 and better["p_value"] <= 0.001
    assert paired_bootstrap(cer, a, b) == better  # fixed seed
    assert paired_bootstrap(cer, a, b[:10]) is None


def report(cer: float, chars: int, n: int) -> dict:
    return {
        "task": "recognition",
        "split": "test",
        "samples": n,
        "dataset": {"id": "d", "origin": "public", "split_annotations_sha256": "x"},
        "methodology": {"decoder": "greedy"},
        "metrics": {"strict": {"overall": {"cer": cer, "chars": chars, "samples": n}, "by_language": {}}},
    }


def test_pairing_detects_consistent_small_improvements_the_unpaired_band_misses():
    """Same 200 lines: B fixes one error on every 4th line. Unpaired band: noise; paired bootstrap: better."""
    ea = [3, 2, 4, 3] * 50
    eb = [e - 1 if i % 4 == 0 else e for i, e in enumerate(ea)]
    ra, rb = rec_rows(ea, chars=40), rec_rows(eb, chars=40)
    cer_a, cer_b = sum(ea) / 8000, sum(eb) / 8000
    unpaired = compare_reports(report(cer_a, 8000, 200), report(cer_b, 8000, 200))
    assert unpaired["primary"]["change"] == "within_noise" and unpaired["primary"]["test"] == "unpaired_normal_approx"
    paired = compare_reports(report(cer_a, 8000, 200), report(cer_b, 8000, 200), align(ra, rb))
    assert paired["primary"]["change"] == "better" and paired["primary"]["test"] == "paired_bootstrap"
    assert paired["statistics"].startswith("paired bootstrap")
    assert align(ra, rb[:-1]) is None and align(ra, [{**r, "id": "z" + r["id"]} for r in rb]) is None


def test_bootstrap_ignores_label_fields(tmp_path):
    acc = STATS["classification"]["accuracy"]
    a = [{"id": str(i), "label": "invoice", "pred": "letter", "correct": 0, "n": 1} for i in range(50)]
    b = [{**r, "pred": "invoice", "correct": 1} for r in a]
    res = paired_bootstrap(acc, a, b)
    assert res["delta"] == 1.0 and json.dumps(res)


def test_group_collapse_is_flagged_even_when_the_aggregate_is_within_noise():
    """Regression for the RC1 layout finding: one class lost entirely while overall F looked fine."""

    def rows(ok_page_numbers: bool) -> list[dict]:
        out = []
        for i in range(80):
            pc = {"paragraph": [5, 0, 0]}
            if i < 27:
                pc["page_number"] = [1, 0, 0] if ok_page_numbers else [0, 0, 1]
            tp = sum(v[0] for v in pc.values())
            out.append(
                {
                    "id": str(i),
                    "tp": tp,
                    "fp": 0,
                    "fn": sum(v[2] for v in pc.values()),
                    "ag_tp": tp,
                    "ag_fp": 0,
                    "ag_fn": 0,
                    "per_class": pc,
                }
            )
        return out

    def rep(pn_f: float, f: float) -> dict:
        per = {
            "paragraph": {"f_score": 1.0, "true_positives": 400, "false_negatives": 0, "false_positives": 0},
            "page_number": {
                "f_score": pn_f,
                "true_positives": 27 if pn_f else 0,
                "false_negatives": 0 if pn_f else 27,
                "false_positives": 0,
            },
        }
        return {
            "task": "layout",
            "split": "test",
            "samples": 80,
            "methodology": {"matching": "m"},
            "dataset": {"id": "d", "origin": "public", "split_annotations_sha256": "x"},
            "metrics": {"f_score": f, "precision": 1.0, "recall": f, "per_class": per},
        }

    c = compare_reports(rep(1.0, 1.0), rep(0.0, 0.967), align(rows(True), rows(False)))
    assert any("page_number" in w and "hide" in w for w in c["warnings"])
