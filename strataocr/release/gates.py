"""Release gates (spec §12 "Release gates"): a mechanical, evidence-based production-readiness check.

Every gate reports ``pass`` / ``fail`` / ``not_run`` with the evidence it used. ``production_ready`` is true only
when every *required* gate passes. Nothing here can be overridden by configuration: the way to pass a gate is
to produce the evidence (real held-out evaluation, stable promotion, clean commit, test run, audit, ...).
"""

from __future__ import annotations

import json
import math
import subprocess  # noqa: S404 - fixed argv
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from strataocr import __version__
from strataocr.core.env import git_commit
from strataocr.release.candidate import PARTNER_FAMILY_NAMES

REQUIRED_FAMILIES = ("strataocr-recognition-ctc", "strataocr-detection-seg")
OPTIONAL_FAMILIES = ("strataocr-layout-seg", "strataocr-doc-classifier", "strataocr-table-split",
                     *PARTNER_FAMILY_NAMES)
MAX_EVIDENCE_AGE_DAYS = 30
TESTS_TIMEOUT_S = 5400  # below the two hours a release build waits for the whole check


@dataclass
class Gate:
    id: str
    scope: str
    description: str
    status: str  # pass | fail | not_run
    required: bool = True
    evidence: list[str] = field(default_factory=list)
    detail: str = ""


def _age_days(path: Path) -> float:
    return (time.time() - path.stat().st_mtime) / 86400


def _model_gates(entry: dict) -> list[Gate]:
    from strataocr.registry.checkpoint import load_artifact

    fam, ver = entry["family"], entry["version"]
    scope = f"model:{fam}@{ver}"
    art = Path(entry["artifact_dir"])
    gates: list[Gate] = []
    try:
        _, _, prov = load_artifact(art)
        gates.append(Gate("M1", scope, "artifact checksum and provenance verify", "pass", evidence=[str(art)]))
    except Exception as exc:  # noqa: BLE001 - any failure fails the gate
        return [Gate("M1", scope, "artifact checksum and provenance verify", "fail", detail=str(exc))]
    gates.append(
        Gate(
            "M2",
            scope,
            "Track A: own architecture, random init, no pretrained weights",
            "pass"
            if prov.track == "strataocr-scratch"
            and prov.initialization_method == "random"
            and not prov.pretrained_weights_used
            else "fail",
        )
    )
    rights = all(
        d.license_allowed and d.license_purpose == "training-commercial" and not d.research_only for d in prov.datasets
    )
    gates.append(
        Gate(
            "M3",
            scope,
            "all training data licensed for commercial training and weight redistribution",
            "pass" if rights and not prov.research_only else "fail",
            detail=", ".join(f"{d.id}:{d.license_purpose}" for d in prov.datasets),
        )
    )
    evals = (
        [json.loads(p.read_text(encoding="utf-8")) for p in sorted((art / "evaluations").glob("*.json"))]
        if (art / "evaluations").is_dir()
        else []
    )
    held = [e for e in evals if e.get("split") == "test"]
    # page-level end-to-end reports on real documents (ADR-0026) count for the detector and recognizer they used
    real = [e for e in [*held, *_e2e_reports(art)]
            if e.get("split") == "test" and e.get("dataset", {}).get("origin") != "synthetic"]
    gates.append(
        Gate(
            "M4",
            scope,
            "held-out (test split) evaluation report exists",
            "pass" if held else "fail",
            evidence=[e["dataset"]["id"] for e in held],
        )
    )
    gates.append(
        Gate(
            "M5",
            scope,
            "held-out evaluation on REAL (non-synthetic) documents",
            "pass" if real else "fail",
            detail="" if real else "only synthetic evaluations exist; real legally usable data needed",
        )
    )
    gates.append(Gate("M6", scope, "not a smoke-test model", "fail" if prov.smoke_test else "pass"))
    gates.append(
        Gate(
            "M7",
            scope,
            "registry status is stable (explicit promotion)",
            "pass" if entry["status"] == "stable" else "fail",
            detail=f"status={entry['status']}",
        )
    )
    commit = prov.git_commit
    gates.append(
        Gate(
            "M8",
            scope,
            "trained from a clean, known source commit",
            "pass" if commit != "unknown" and not commit.endswith("-dirty") else "fail",
            detail=f"git_commit={commit}",
        )
    )
    gates.append(Gate("M9", scope, "model card present", "pass" if (art / "model_card.md").is_file() else "fail"))
    parity = art / "onnx_parity.json"
    if parity.is_file():
        ok = json.loads(parity.read_text(encoding="utf-8")).get("passed")
        gates.append(
            Gate(
                "M10",
                scope,
                "ONNX export parity (optional deployment format)",
                "pass" if ok else "fail",
                required=False,
                evidence=[str(parity)],
            )
        )
    else:
        gates.append(Gate("M10", scope, "ONNX export parity (optional deployment format)", "not_run", required=False))
    return gates


def _run_tests(repo: Path) -> Gate:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "tests/unit",
        "tests/property",
        "tests/security",
        "tests/integration",
    ]
    try:
        proc = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=TESTS_TIMEOUT_S)  # noqa: S603
        passed, tail = proc.returncode == 0, (proc.stdout.strip().splitlines() or ["(no output)"])[-1]
    except subprocess.TimeoutExpired:  # a busy host: the other gates still count
        passed, tail = False, f"not finished after {TESTS_TIMEOUT_S / 60:.0f} minutes; run it on a quiet host"
    return Gate(
        "P1",
        "product",
        "unit, property, security and integration test suites pass",
        "pass" if passed else "fail",
        detail=tail,
    )


def container_evidence(repo: Path) -> tuple[str, str]:
    """P6: the recorded build must come from the *current* Dockerfile and container lock, run non-root, and have
    passed the smoke test (``scripts/docker_build.py``). Edited files make the evidence stale."""
    import hashlib

    ev_path = repo / "benchmarks/reports/docker-build.json"
    if not ev_path.is_file():
        return "fail", "no evidence: run `make docker-build` with a container runtime"
    try:
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
    except ValueError:
        return "fail", "evidence is not valid JSON"
    stale = []
    for key, rel in (("dockerfile_sha256", "deployment/docker/Dockerfile"),
                     ("lock_sha256", "deployment/docker/requirements-docker.lock")):
        f = repo / rel
        if not f.is_file() or ev.get(key) != hashlib.sha256(f.read_bytes()).hexdigest():
            stale.append(rel)
    if stale:
        return "fail", f"stale evidence: {', '.join(stale)} changed since the last verified build; rebuild"
    if ev.get("runtime_user") in (None, "", "root", "0"):
        return "fail", "image runs as root"
    if not (ev.get("smoke") or {}).get("passed"):
        return "fail", "smoke test did not pass"
    return "pass", f"image {str(ev.get('image_id', ''))[:19]} built {str(ev.get('created_at', ''))[:10]}"


MIN_REAL_CLUSTERS = 10  # books (independent documents) per language for a real held-out claim


def _e2e_reports(art: Path) -> list[dict]:
    d = art / "evaluations" / "e2e"
    out = []
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except ValueError:
            continue
    return out


def language_evidence(reg) -> tuple[set[str], set[str], set[str]]:
    """(languages the active recognizer is evaluated for, languages with comparable real test evidence, languages
    with real evidence on too few books). A language is claimed when any of the recognizer's test reports breaks
    results down by it; real evidence must come from a real (non-synthetic) test split with >= MIN_REAL_CLUSTERS
    independent documents."""
    claimed: set[str] = set()
    ok: set[str] = set()
    thin: set[str] = set()
    rec = reg.active("strataocr-recognition-ctc")
    if not rec:
        return claimed, ok, thin
    art = Path(rec["artifact_dir"])
    ev = art / "evaluations"
    for p in sorted(ev.glob("*.json")) if ev.is_dir() else []:
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("split") != "test":
            continue
        by_lang = r.get("metrics", {}).get("strict", {}).get("by_language", {})
        claimed |= set(by_lang)
        if r.get("dataset", {}).get("origin") != "synthetic":
            unc = r.get("metrics", {}).get("uncertainty", {}).get("by_language", {})
            for lang in by_lang:
                (ok if unc.get(lang, {}).get("clusters", 0) >= MIN_REAL_CLUSTERS else thin).add(lang)
    for r in _e2e_reports(art):
        if r.get("split") == "test" and r.get("dataset", {}).get("origin") != "synthetic":
            for lang, m in r.get("metrics", {}).get("by_language", {}).items():
                claimed.add(lang)  # reporting real results for a language counts as evaluating it
                (ok if m.get("clusters", 0) >= MIN_REAL_CLUSTERS else thin).add(lang)
    return claimed, ok, thin - ok


QUALITY_TARGETS = "configs/release/quality-targets.yaml"


def _real_test_bounds(rec: dict, det: dict) -> dict[str, float]:
    """Upper 95% bound of the page CER per language, from real test reports of this detector and recognizer together on
    at least MIN_REAL_CLUSTERS books. Versions of a test set are not equally hard (ADR-0049): the lowest bound within a
    version counts, and of several versions the one with the highest."""
    by_set: dict[tuple[str, str, str], float] = {}
    for r in _e2e_reports(Path(rec["artifact_dir"])):
        models, data = r.get("models", {}), r.get("dataset", {})
        if (r.get("split") != "test" or data.get("origin") == "synthetic"
                or models.get("detector", {}).get("version") != det["version"]
                or models.get("recognizer", {}).get("version") != rec["version"]):
            continue
        for lang, m in r.get("metrics", {}).get("by_language", {}).items():
            ci = m.get("cer_ci95") or []
            if m.get("clusters", 0) >= MIN_REAL_CLUSTERS and len(ci) == 2:
                key = (lang, str(data.get("id")), str(data.get("version")))
                by_set[key] = min(by_set.get(key, math.inf), float(ci[1]))
    bounds: dict[str, float] = {}
    for (lang, *_), upper in by_set.items():
        bounds[lang] = max(bounds.get(lang, 0.0), upper)
    return bounds


def quality_evidence(reg, repo: Path) -> tuple[str, str]:
    """P10: real-data quality meets the owner's declared per-language targets (ADR-0026).

    Evidence existing (P8) is not quality. The served pipeline's page CER on a real, book-clustered test split must
    be at most the declared ``max_page_cer`` for every claimed language, judged on the **upper** 95% bound, and
    measured with the currently active detector and recognizer together (``_real_test_bounds``). Targets are a product
    decision: with no targets file this gate fails, so readiness can never follow from evidence alone."""
    import yaml

    claimed, _, _ = language_evidence(reg)
    if not claimed:
        return "fail", "no evaluated languages"
    path = repo / QUALITY_TARGETS
    if not path.is_file():
        return "fail", f"no quality targets declared ({QUALITY_TARGETS}; an owner decision)"
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        targets = {str(k): float(v) for k, v in (doc.get("max_page_cer") or {}).items()}
    except (ValueError, TypeError, AttributeError, yaml.YAMLError) as exc:
        return "fail", f"{QUALITY_TARGETS} is malformed: {exc}"
    rec, det = reg.active("strataocr-recognition-ctc"), reg.active("strataocr-detection-seg")
    if not rec or not det:
        return "fail", "no active detector/recognizer"
    best = _real_test_bounds(rec, det)
    problems = []
    for lang in sorted(claimed):
        target = targets.get(lang, targets.get("default"))
        if target is None:
            problems.append(f"{lang}: no target")
        elif lang not in best:
            problems.append(f"{lang}: no real test evaluation of the active detector+recognizer")
        elif best[lang] > target:
            problems.append(f"{lang}: CER upper95 {best[lang]:.3f} > {target}")
    if problems:
        return "fail", "; ".join(problems)
    return "pass", ", ".join(f"{k} {best[k]:.3f}<={targets.get(k, targets.get('default'))}" for k in sorted(claimed))


DEPLOY_INPUTS = ("deployment/compose/docker-compose.yml", "deployment/docker/Dockerfile",
                 "deployment/docker/requirements-docker.lock", "scripts/offline_bundle.py")


def deployment_evidence(repo: Path) -> tuple[str, str]:
    """P9: ``scripts/deploy_smoke.py`` installed an offline bundle in a network-less container and served a real OCR
    job through compose with read-only models, from the *current* deployment files (edits make it stale)."""
    import hashlib

    ev_path = repo / "benchmarks/reports/deploy-smoke.json"
    if not ev_path.is_file():
        return "fail", "no evidence: run scripts/deploy_smoke.py with a container runtime"
    try:
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
    except ValueError:
        return "fail", "evidence is not valid JSON"
    recorded = ev.get("inputs_sha256") or {}
    stale = [rel for rel in DEPLOY_INPUTS if (repo / rel).is_file()
             and recorded.get(rel) != hashlib.sha256((repo / rel).read_bytes()).hexdigest()]
    if stale:
        return "fail", f"stale evidence: {', '.join(stale)} changed since the last deployment smoke test"
    if not ev.get("passed"):
        return "fail", "deployment smoke test did not pass"
    dirty = ((ev.get("offline_install") or {}).get("bundle") or {}).get("source_dirty")
    note = "; offline bundle built from an uncommitted tree (rebuild from a commit for release)" if dirty else ""
    signed = ((ev.get("compose") or {}).get("ready") or {}).get("bundle_signed_by")
    note += f"; signed bundles enforced (key {signed})" if signed else "; bundle signatures NOT enforced in the run"
    return "pass", f"offline install (network none) + compose OCR job, {str(ev.get('created_at', ''))[:10]}{note}"


def check_release(repo: str | Path = ".", artifacts: str | Path = "artifacts", run_tests: bool = False) -> dict:
    from strataocr.registry.registry import ModelRegistry

    repo, artifacts = Path(repo), Path(artifacts)
    gates: list[Gate] = []
    reg = ModelRegistry(artifacts)
    for fam in (*REQUIRED_FAMILIES, *OPTIONAL_FAMILIES):
        entry = reg.active(fam)
        if entry is None:  # an optional model that is not there is nothing to check, not a failure
            needed = fam in REQUIRED_FAMILIES
            gates.append(Gate("M0", f"model:{fam}", "an active model exists", "fail" if needed else "not_run",
                              required=needed))
            continue
        for g in _model_gates(entry):
            # Optional models (layout, classifier, partners) must still be safe and licensed; quality gates are
            # advisory.
            if fam not in REQUIRED_FAMILIES and g.id not in ("M1", "M2", "M3"):
                g.required = False
            gates.append(g)
    gates.append(
        _run_tests(repo)
        if run_tests
        else Gate(
            "P1",
            "product",
            "unit, property, security and integration test suites pass",
            "not_run",
            detail="run with --run-tests",
        )
    )
    audit = repo / "benchmarks/reports/security/pip-audit.json"
    if audit.is_file():
        data = json.loads(audit.read_text(encoding="utf-8"))
        vulns = [d["name"] for d in data.get("dependencies", []) if d.get("vulns")]
        fresh = _age_days(audit) <= MAX_EVIDENCE_AGE_DAYS
        gates.append(
            Gate(
                "P2",
                "product",
                f"dependency audit clean and < {MAX_EVIDENCE_AGE_DAYS} days old",
                "pass" if not vulns and fresh else "fail",
                evidence=[str(audit)],
                detail=f"vulnerable={vulns}; age_days={_age_days(audit):.1f}",
            )
        )
    else:
        gates.append(Gate("P2", "product", "dependency audit clean", "fail", detail="run `make audit`"))
    lock = repo / "requirements.lock"
    gates.append(
        Gate(
            "P3",
            "product",
            "hash-pinned dependency lockfile present",
            "pass" if lock.is_file() and "--hash=sha256:" in lock.read_text(encoding="utf-8") else "fail",
        )
    )
    sbom = repo / "benchmarks/reports/security/sbom.cdx.json"
    gates.append(Gate("P4", "product", "SBOM (CycloneDX) present", "pass" if sbom.is_file() else "fail"))
    bench = sorted((repo / "benchmarks/reports").glob("benchmark-*.json"))
    gates.append(
        Gate(
            "P5",
            "product",
            "performance benchmark report present and recent",
            "pass" if bench and _age_days(bench[-1]) <= MAX_EVIDENCE_AGE_DAYS else "fail",
            evidence=[str(b) for b in bench[-3:]],
        )
    )
    status, detail = container_evidence(repo)
    gates.append(Gate("P6", "product", "container image build verified", status, detail=detail))
    docs = subprocess.run(
        [sys.executable, "scripts/docs_check.py"],
        cwd=repo,
        capture_output=True,  # noqa: S603
        text=True,
        timeout=120,
    )
    gates.append(
        Gate(
            "P7",
            "product",
            "required documentation present, links resolve",
            "pass" if docs.returncode == 0 else "fail",
            detail=docs.stdout.strip()[-200:],
        )
    )
    claimed, real_ok, real_thin = language_evidence(reg)
    missing = sorted(claimed - real_ok)
    gates.append(
        Gate(
            "P8",
            "product",
            "every supported language has real held-out evaluation evidence",
            "pass" if claimed and not missing else "fail",
            detail=(f"evaluated languages {sorted(claimed)}; real evidence (>= {MIN_REAL_CLUSTERS} books): "
                    f"{sorted(real_ok) or 'none'}" + (f"; too few books: {sorted(real_thin)}" if real_thin else "")
                    + (f"; missing: {missing}" if missing else "")),
        )
    )
    status, detail = deployment_evidence(repo)
    gates.append(Gate("P9", "product", "offline install and compose deployment verified end to end", status,
                      detail=detail))
    status, detail = quality_evidence(reg, repo)
    gates.append(Gate("P10", "product", "real-data quality meets the owner's declared per-language targets",
                      status, detail=detail))
    required = [g for g in gates if g.required]
    ready = all(g.status == "pass" for g in required)
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "strataocr": __version__,
        "git_commit": git_commit(),
        "production_ready": ready,
        "summary": {
            "required": len(required),
            "required_passed": sum(g.status == "pass" for g in required),
            "blocking": [f"{g.id} {g.scope}: {g.description}" for g in required if g.status != "pass"],
        },
        "gates": [asdict(g) for g in gates],
        "policy": "production_ready requires every required gate to pass; gates cannot be waived by configuration",
    }


def language_status(reg, repo: Path) -> dict[str, dict]:
    """Per-language status for ``/capabilities`` (spec v2 §16.1, §24), from evidence only.

    - ``maturity``: ``alpha`` when the served detector+recognizer pair has a real (non-synthetic) held-out **test**
      report for the language on at least MIN_REAL_CLUSTERS books (spec §24: "measured"), otherwise
      ``experimental``. Higher levels need a robustness report, a model card review and the release gates.
    - ``status``: ``supported`` only when the owner's quality target (QUALITY_TARGETS, the P10 rule: CER upper 95%
      bound <= target, on every version of the test set) is met for that language; otherwise ``experimental``.
      No targets file = never supported.
    - ``real_test``: the numbers behind it (latest such report), or None."""
    import yaml

    from strataocr.core.unicode import LANGUAGE_SCRIPTS

    targets: dict[str, float] = {}
    path = repo / QUALITY_TARGETS
    if path.is_file():
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            targets = {str(k): float(v) for k, v in (doc.get("max_page_cer") or {}).items()}
        except (ValueError, TypeError, AttributeError, yaml.YAMLError):
            targets = {}  # malformed targets support nothing (P10 reports the error)
    rec, det = reg.active("strataocr-recognition-ctc"), reg.active("strataocr-detection-seg")
    latest: dict | None = None
    bounds = _real_test_bounds(rec, det) if rec and det else {}
    if rec and det:
        for r in _e2e_reports(Path(rec["artifact_dir"])):
            models = r.get("models", {})
            if (r.get("split") == "test" and r.get("dataset", {}).get("origin") != "synthetic"
                    and models.get("detector", {}).get("version") == det["version"]
                    and models.get("recognizer", {}).get("version") == rec["version"]
                    and (latest is None or str(r.get("created_at", "")) > str(latest.get("created_at", "")))):
                latest = r
    out: dict[str, dict] = {}
    for lang, script in LANGUAGE_SCRIPTS.items():
        m = ((latest or {}).get("metrics", {}).get("by_language", {}) or {}).get(lang)
        real = None
        comparable = False
        if m:
            comparable = m.get("clusters", 0) >= MIN_REAL_CLUSTERS and len(m.get("cer_ci95") or []) == 2
            ds = latest["dataset"] if latest else {}
            real = {"dataset": f"{ds.get('id')}-{ds.get('version')}", "split": "test",
                    "page_cer": m.get("cer"), "page_cer_ci95": m.get("cer_ci95"), "page_aer": m.get("aer"),
                    "books": m.get("clusters"), "pages": m.get("pages"), "comparable": comparable,
                    "report_created_at": latest.get("created_at") if latest else None,
                    "scope": "real scanned books (mostly older typography); not forms, receipts or photos"}
        target = targets.get(lang, targets.get("default"))
        supported = bool(comparable and target is not None and real and real["page_cer_ci95"][1] <= target
                         and bounds.get(lang, math.inf) <= target)
        out[lang] = {"code": lang, "script": script, "maturity": "alpha" if comparable else "experimental",
                     "status": "supported" if supported else "experimental", "real_test": real,
                     "quality_target_max_page_cer": target}
    return out
