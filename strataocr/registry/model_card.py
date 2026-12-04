"""Generate a model card from provenance and evaluation reports (facts only, no invented claims)."""

from __future__ import annotations

import json
from pathlib import Path

from strataocr.core.io import atomic_write_text
from strataocr.registry.checkpoint import read_provenance


def _fmt(v) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def build_model_card(artifact_dir: str | Path) -> str:
    d = Path(artifact_dir)
    p = read_provenance(d)
    lines = [
        f"# Model card: {p.model_family} {p.model_version}",
        "",
        "> Generated from `provenance.json` and `evaluations/*.json`. Do not edit numbers by hand.",
        "",
        "## Summary",
        f"- Task: {p.task}",
        f"- Track: **{p.track}** (initialization: `{p.initialization_method}`, "
        f"pretrained weights used: `{str(p.pretrained_weights_used).lower()}`)",
        f"- Architecture: {p.architecture} v{p.architecture_version}, {p.parameter_count:,} parameters",
        f"- Smoke test: **{p.smoke_test}**"
        + (" — proves the pipeline only; not for production use." if p.smoke_test else ""),
        f"- Research only: {p.research_only}",
        f"- Checkpoint SHA-256: `{p.checkpoint_sha256}`",
        f"- Source commit: `{p.git_commit}`; seed {p.seed}",
        f"- Trained on: {p.device.get('selected')} ({p.device.get('machine')}, {p.device.get('platform')})",
        "",
        "## Training data",
    ]
    for ds in p.datasets:
        lines.append(
            f"- `{ds.id}` v{ds.version} (manifest `{ds.manifest_sha256[:12]}…`), splits "
            f"{sorted(ds.splits_used)}, license purpose `{ds.license_purpose}`"
        )
    ts = p.training_summary
    lines += [
        "",
        "## Training summary",
        f"- Steps: {ts.get('steps')}, duration: {ts.get('duration_seconds')} s, best step: {ts.get('best_step')}",
        f"- Training samples: {ts.get('train_samples')}; non-finite events: {ts.get('nonfinite_events')}",
        "",
        "## Evaluation",
    ]
    evals = sorted((d / "evaluations").glob("*.json")) if (d / "evaluations").is_dir() else []
    if not evals:
        lines.append("No held-out evaluation has been run. Validation metrics below are NOT a test result.")
    for e in evals:
        r = json.loads(e.read_text(encoding="utf-8"))
        header = (
            f"### {r['dataset']['id']} v{r['dataset']['version']} — split `{r['split']}` ({r['samples']} samples, "
            f"origin: {r['dataset']['origin']})"
        )
        if r.get("task") == "classification":
            m = r["metrics"]
            lines += [header, f"Accuracy {_fmt(m['accuracy'])} over {m['pages']} pages; per class: "
                      + ", ".join(f"{c}: P {v['precision']} R {v['recall']}" for c, v in m["per_class"].items()), ""]
            continue
        if r.get("task") == "layout":
            m = r["metrics"]
            lines += [header, f"Class-aware P {_fmt(m['precision'])}, R {_fmt(m['recall'])}, F {_fmt(m['f_score'])}, "
                      f"macro F {_fmt(m['macro_f_score'])} at IoU {m['iou_threshold']}; per class F: "
                      + ", ".join(f"{c}={_fmt(v['f_score'])}" for c, v in m["per_class"].items()), ""]
            continue
        if r.get("task") == "table":
            m, b = r["metrics"], r["baseline"]["metrics"]
            hy = r.get("hybrid", {}).get("metrics", {})
            lines += [header, "| metric | learned | hybrid | rule-based baseline |", "|---|---|---|---|"]
            lines += [f"| {k} | {_fmt(m.get(k))} | {_fmt(hy.get(k))} | {_fmt(b.get(k))} |"
                      for k in ("cell_structure_f1", "shape_accuracy", "table_structure_exact_accuracy",
                                "span_cell_recall")]
            lines.append("")
            continue
        if r.get("task") == "detection":
            m = r["metrics"]
            lines += [
                header,
                f"P {_fmt(m['precision'])}, R {_fmt(m['recall'])}, F {_fmt(m['f_score'])} at IoU "
                f"{m['iou_threshold']}; small-text recall {_fmt(m.get('small_text_recall'))}",
                "",
            ]
            continue
        o = r["metrics"]["strict"]["overall"]
        lines += [
            header,
            "| metric | strict |",
            "|---|---|",
            f"| CER | {_fmt(o['cer'])} |",
            f"| GER (grapheme) | {_fmt(o['ger'])} |",
            f"| AER (aksara) | {_fmt(o.get('aer'))} |",
            f"| WER | {_fmt(o['wer'])} |",
            f"| Exact line accuracy | {_fmt(o['exact_line_accuracy'])} |",
            "",
            "Per language (CER): "
            + ", ".join(f"{k}={_fmt(v['cer'])}" for k, v in r["metrics"]["strict"]["by_language"].items()),
            "",
            f"Throughput: {r['performance']['lines_per_second']} lines/s on {r['hardware']['selected']} "
            f"(batch {r['methodology']['batch_size']}, {r['methodology']['decoder']}).",
            "",
        ]
    val = p.evaluation.get("validation")
    if val and "strict" in val:
        o = val["strict"]["overall"]
        lines += [
            "### Validation split (used for model selection)",
            f"CER {_fmt(o['cer'])}, WER {_fmt(o['wer'])}, exact {_fmt(o['exact_line_accuracy'])}",
            "",
        ]
    elif val:
        lines += [
            "### Validation split (used for model selection)",
            f"P {_fmt(val.get('precision'))}, R {_fmt(val.get('recall'))}, F {_fmt(val.get('f_score'))}",
            "",
        ]
    lines += [
        "## Language support statement",
        "A language is only *supported* once it has real (non-synthetic) held-out evaluation evidence and documented "
        "limitations. Characters being present in the vocabulary does not imply support.",
        "",
        "## Known limitations",
        "- Trained on synthetic data only unless listed otherwise above; accuracy on real scans is unmeasured.",
        "- Scores are raw posteriors, not calibrated probabilities.",
    ]
    lines.append(_TASK_LIMITATION.get(p.task, ""))
    return "\n".join(lines) + "\n"


_TASK_LIMITATION = {
    "recognition": "- Line-level recognizer: requires a detector to produce line crops for full pages.",
    "detection": "- Word-level detector: boxes only; reading order and lines come from the pipeline.",
    "layout": "- Region classes are those of the synthetic generator; real layouts may need new classes.",
    "classification": "- Synthetic template types only; real document types are unmeasured.",
    "table": "- Table structure only, given a table region and word boxes; validation metrics recorded at training "
             "time use the postprocessing version of that time (see the test-split report for the current one). "
             "In the pipeline it runs as the hybrid reader: rule-based for full ruling grids, learned otherwise.",
}


def write_model_card(artifact_dir: str | Path) -> Path:
    path = Path(artifact_dir) / "model_card.md"
    atomic_write_text(path, build_model_card(artifact_dir))
    return path
