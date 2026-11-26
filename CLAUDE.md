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
- Apple M4, 10 cores, 24 GB RAM, macOS; MPS available; no CUDA. Docker CLI is present.
- Python 3.13 venv at `.venv` (system default is 3.14; torch wheels for 3.13 used). torch 2.15.0.
- Pillow needs libraqm for Indic shaping: `brew install fribidi` was required on this machine.
- Fonts: `make fonts` downloads the OFL Noto fonts pinned in `configs/fonts/inventory.yaml`.

## Commands
`make install | test | test-unit | test-model | test-integration | test-security | lint | typecheck`
`make synthetic-smoke | dataset-validate | train-recognition-smoke | evaluate-recognition`
`make synthetic-pages-smoke | train-detection-smoke`; CLI: `.venv/bin/strataocr --help`.
Background training logs go to `artifacts/logs/`. Experiments live in `artifacts/experiments/<name>/<run>/`.
Models are under `artifacts/models/<family>/<version>/`, with registry state in `artifacts/registry.sqlite`.

## Code map
See README.md "Layout" and `docs/architecture/overview.md`. ADRs live in `docs/decisions/`.
Conventions: geometry uses original-page pixels with a top-left origin and clockwise polygons (ADR-0006).
Text is NFC with code-point tokens and grapheme-aware metrics (ADR-0004).
