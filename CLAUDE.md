# CLAUDE.md — working agreement for StrataOCR

The product contract is `docs/StrataOCR_Master_Engineering_Specification.md`. Read it before large changes.

## Session protocol
1. Start: read this file, `IMPLEMENTATION_STATUS.md`, `TASKS.md`, `NEXT_SESSION.md`; run `git status`;
   run `make test-unit` as the baseline.
2. Pick the next dependency-ready task from `TASKS.md`.
3. End: run relevant tests and record exact commands and results. Update `IMPLEMENTATION_STATUS.md`,
   `TASKS.md`, `REQUIREMENTS_TRACEABILITY.md`, `NEXT_SESSION.md`. Never claim tests passed without running them.

## Non-negotiable rules
- **Model ownership.** Track A models (`strataocr-scratch`) are architectures in this repo, randomly initialized.
  Never load pretrained/external OCR weights into them. Never call Tesseract/PaddleOCR/EasyOCR/docTR/TrOCR/
  cloud OCR from the default path. Research comparisons go in a separate, labeled `research-external` track.
- **No fabricated output or metrics.** Missing models raise `ModelUnavailable`. Metrics come only from
  evaluation reports written by `strataocr evaluate`.
- **Data fails closed.** Every dataset needs a manifest that passes `strataocr dataset validate`. Unknown or
  unverified licenses are blocked. Don't mark a license verified without evidence.
- **Language support claims** need real (non-synthetic) held-out evaluation. Vocabulary coverage is not support.
- **No paid/hosted dependency, no telemetry, no runtime network access.**
- **Safe artifacts.** Release weights use safetensors with SHA-256 checked against provenance. Resume state is
  loaded only with `torch.load(weights_only=True)`.
- **Untrusted input.** Sniff content, enforce limits, use generated IDs for storage, never use client paths.
- **Ask first** before git commits/pushes, deleting user data, or adding datasets with unclear terms.

## Environment facts (verified 2026-11-25)
- Apple M4, 10 cores, 24 GB RAM, macOS; MPS available; no CUDA.
- Docker (2026-11-30): Docker Desktop is gone, so use **colima** (`brew install colima docker docker-buildx`). `~/.docker/config.json`
  still names Docker Desktop's credsStore/context, so run docker with a separate config:
  `DOCKER_CONFIG=<dir with {"cliPluginsExtraDirs":["/opt/homebrew/lib/docker/cli-plugins"]}> colima start --cpu 4 --memory 6`,
  then `make docker-build` (about 33 min on this link). Stop it afterwards with `colima stop`: the VM holds 6 GB.
- The machine is shared with heavy unrelated workloads (1-minute load averages of 50–300 have been seen). Long training must be
  resumable (`--resume <run dir>`; RC stages resume automatically), and latency is only comparable via
  `strataocr models latency-ab` on a quiet host.
- Python 3.13 venv at `.venv` (system default is 3.14; torch wheels for 3.13 used). torch 2.15.0.
- Pillow needs libraqm for Indic shaping: `brew install fribidi` was required on this machine.
- Fonts: `make fonts` downloads the OFL Noto fonts pinned in `configs/fonts/inventory.yaml`.

## Release workflow (ADR-0018, ADR-0019)
- `strataocr release check [--run-tests]` is the only production-readiness verdict. Never claim readiness otherwise.
- Release candidates are built with `strataocr release build-rc --plan configs/release/<rc>.yaml`. It trains in a clean
  `git worktree` of HEAD under `artifacts/rc/<name>-<commit>/`, so edits in the main checkout never touch an RC.
  Long builds run detached: `nohup ... &`, log in `artifacts/logs/`. The build is resumable (`state.json`).
- RC12: write `COMMIT=<commit>` into `artifacts/logs/rc12.env`, then `python3 artifacts/logs/start.py artifacts/logs/rc12.log bash artifacts/logs/run-rc12.sh`
  (`CHECK=1 bash artifacts/logs/run-rc12.sh` only looks). Stop it once with `pkill -TERM -f 'strataocr release build-rc --plan .*rc12'`. After newer commits
  a build goes on only with `release build-rc --commit <its commit>`, which also takes the plan from that commit.
- The RC replaces an active model only if it is at least as good on the same held-out split. Stable promotion stays a human decision.
- Synthetic datasets must be byte-reproducible across processes: never iterate sets/dicts in an order that feeds RNG
  draws (see ADR-0008 amendment and `tests/unit/test_hashseed_reproducibility.py`).

## Commands
`make install | test | test-unit | test-model | test-integration | test-security | lint | typecheck`
`make synthetic-smoke | dataset-validate | train-recognition-smoke | evaluate-recognition`
`make synthetic-pages-smoke | train-detection-smoke`; CLI: `.venv/bin/strataocr --help`.
`make benchmark | onnx-export | lock | audit | sbom | release-check | release-rc | studio-e2e | docker-build | openapi` (`openapi` after any API change; add a note to the changelog in `docs/api/README.md`).
Real evaluation (ADR-0026, evaluation-only data): `strataocr dataset import-wikisource [--offline]`, then `strataocr evaluate-pages --manifest datasets/real/strata-real-wikisource/manifest.yaml --split validation|test`. Analyse and tune on `validation` only; `test` is for the final number. Candidates: `evaluate-pages --recognizer <dir> --label x --out-dir benchmarks/reports/real/candidates`, then `strataocr compare-pages A.json B.json` (paired over books).
`evaluate-pages --variants FILE.yaml` reads several variants in one go (ADR-0052); its reports carry no speed figures. `bash artifacts/logs/gpu-check.sh` checks on 4 pages that sharing changes nothing.
References (ADR-0049): `strataocr dataset repair-references --version 0.3.0` builds a new version from 0.2.0, the cache and
`configs/datasets/wikisource-reference-review.yaml` (offline). `evaluate-pages` keeps its readings in `artifacts/page-texts/`;
`strataocr rescore-pages FILE --manifest M` scores them against another version without a model. Never compare numbers of different dataset versions.
A training start reuses a passed validation while the dataset's files, its manifest and the validator are unchanged (ADR-0048); `strataocr train
--full-validation` checks everything again. Release builds, evaluations and `dataset validate` always check in full.
Long MPS runs: wrap in `caffeinate -i` (the machine sleeps; a run once lost ~10 h).
Background training logs go to `artifacts/logs/`. Experiments live in `artifacts/experiments/<name>/<run>/`.
Models are under `artifacts/models/<family>/<version>/`, with registry state in `artifacts/registry.sqlite`.

## Code map
See README.md "Layout" and `docs/architecture/overview.md`. ADRs live in `docs/decisions/`.
Conventions: geometry uses original-page pixels with a top-left origin and clockwise polygons (ADR-0006).
Text is NFC with code-point tokens and grapheme-aware metrics (ADR-0004).
