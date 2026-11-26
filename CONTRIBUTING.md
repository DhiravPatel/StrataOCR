# Contributing

## Development setup
Requirements: Python 3.13 (the version used for development; `pyproject.toml` allows >=3.11,<3.14), and for synthetic data the Pillow libraqm feature (macOS: `brew install fribidi`; Debian/Ubuntu: `apt install libraqm0`).

```bash
make install
```
Note: no `Makefile` exists in the repository at the time of writing. Until one is added, the equivalent is to create a virtual environment and run `pip install -e ".[dev]"`.

Check the environment with `strataocr doctor`. Font binaries are not committed; they are verified against `configs/fonts/inventory.yaml` with `strataocr fonts verify`.

## Tests and checks
```bash
pytest                      # all tests (markers: slow, mps, cuda, integration, security)
pytest tests/unit tests/model
ruff check . && mypy strataocr
```
Add tests with every behavior change. Report exact commands and results in pull requests; do not claim checks you did not run.

## Architecture decisions
Significant decisions need an ADR in `docs/decisions/` (sections: Status, Context, Alternatives, Decision, Rationale, Consequences, Risks). See `docs/decisions/README.md`. Supersede rather than rewrite accepted ADRs. Mark anything not implemented as Proposed or Planned.

## Rules that are not negotiable
1. **Model ownership.** Track A models use architectures implemented in this repository and weights trained from random initialization. Do not add external OCR engines (Tesseract, PaddleOCR, EasyOCR, docTR, TrOCR, cloud OCR) or pretrained OCR weights to Track A or the default inference path. Comparative work belongs in an isolated, clearly labeled research track, with code, checkpoint and data licenses verified separately.
2. **Dataset licenses.** Do not add or import data without a manifest and a verified license. Unknown or unverified means blocked. Do not commit datasets, fonts or checkpoints (they are gitignored). See `docs/data-governance/`.
3. **No fabricated metrics.** Report only numbers produced by an actual run, with the evaluation report that produced them. No "state-of-the-art" or production-readiness claims. Smoke runs prove the pipeline, not accuracy.
4. **Unicode.** Labels and outputs are NFC; do not equate code points with user-perceived characters (ADR-0004).
5. **Safe loading.** No pickle for release artifacts (ADR-0012).
6. **Privacy.** Do not commit or log real document content.

## Pull requests
Keep changes focused, update docs that describe changed behavior, and state what is tested and what is not.

## License
By contributing you agree your contributions are licensed under Apache-2.0 (see `LICENSE`).
