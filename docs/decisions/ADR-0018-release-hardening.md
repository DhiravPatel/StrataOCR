# ADR-0018: Release hardening — gates, benchmarks, ONNX parity, supply chain, operations

## Status
Accepted. Implemented in session 3: `strataocr/release/gates.py`, `strataocr/evaluation/benchmark.py`,
`strataocr/registry/onnx_export.py`, `strataocr/api/metrics.py`, `requirements.lock`, `.github/workflows/ci.yml`,
`docs/operations/production.md`.

## Context
Phase 18 asks for performance optimisation and release hardening, and the spec (§12) forbids claiming
production readiness before release gates pass. Readiness must therefore be decided by evidence, not by prose.

## Decision
- **Release gates as code** (`strataocr release check`). These are per active model (M1–M10) and product-wide (P1–P8).
  Required gates cannot be waived by configuration, and the command exits 5 unless all required gates pass.
  Optional models (layout, classifier, table, both partner recognizers) must still pass safety and rights gates M1–M3 when
  one is active. Without an active model, their gate M0 is shown as not run and does not count.
- **Benchmark** (`strataocr benchmark`). Full-pipeline pages/s, latency percentiles, per-stage latency, peak RSS and
  model sizes, with hardware and runtime metadata and the machine load average. Decode time is excluded and
  documented.
- **Performance change: orientation early accept.** If the upright reading scores ≥ 0.80, the 90° and 270°
  candidates are skipped, but 180° is always compared, because skipping it failed 1 of 84 held-out trials. The
  threshold was chosen on validation: the maximum 0° score of a rotated page was 0.737.
- **ONNX export** as an optional deployment format, written only together with a parity report (max abs difference and
  decision agreement on several input shapes). The recognizer is exported without sequence packing, which is exact
  for unpadded inputs.
- **Supply chain.** Hash-pinned `requirements.lock` (pip-tools), `pip-audit` report less than 30 days old (gate P2),
  and a CycloneDX SBOM.
- **Operations.** Admin `/metrics` in Prometheus text format, periodic retention and page-cache maintenance, a
  page-cache size cap, and model hot reload in worker processes on activation or rollback.

## Consequences
The current smoke models are reported **not production ready**. The gates name exactly what is missing: real-data
evaluation, stable promotion, a clean training commit, and container build evidence.

## Risks
- Gates check that evidence exists, not how good it is (for example, real data could be unrepresentative). Human
  review of evaluation reports remains part of promotion.
- The CI workflow has not run on GitHub yet.

## Amendment (2026-12-26): the code version of a training run
The trainers noted the git commit when a run **ended**. If the owner commits during a run, the checkout is clean by then and the model would name a
commit whose code it was not trained with. Now the commit is taken when training starts or resumes (`run_commits`), `environment.json` lists all
of them, and weights made with more than one version count as `-dirty`, so gate M6 refuses them. Release builds are not affected: they train
in a worktree of one commit. `rec-v20-wide` was started before this change; its provenance must be compared with its `environment.json`
(`af079a2...-dirty`) when it is done.

A training step of a release build may now run 72 hours instead of 24: the wide recognizer needs 17 to 29 on a busy host. A stopped build
resumes from its last checkpoint.
