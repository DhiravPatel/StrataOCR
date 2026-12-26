# StrataOCR

Self-hostable OCR and document intelligence built around **our own models**: the text detector
(`StrataDetNet`) and line recognizer (`StrataRecNet`) are architectures implemented in this repository
and trained from random initialization. No external OCR engine, cloud API, or pretrained OCR weights
are used in the default path. See [ADR-0003](docs/decisions/ADR-0003-model-provenance.md).

> **Status: research build, not production ready.** The models are trained on synthetic data; the recognizers also learn from words in public-domain book scans. They are
> evaluated on real scanned books: the Wikisource held-out set, ten languages, 120 books per split. Real page CER is
> still high (0.166 on the test split with RC11; profiles `fast`/`balanced`/`accurate`, ADR-0028), so **no language is "supported"**. `GET /api/v1/capabilities` reports
> each language's evidence. See [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) for the measured numbers.

## Quick start (first vertical slice)

Requirements: Python 3.11–3.13, ~3 GB of disk. On macOS, Indic text rendering needs `brew install fribidi`;
on Debian/Ubuntu it needs `apt install libraqm0`. `strataocr doctor` checks this.

```bash
make install                       # venv + editable install + verified OFL fonts
.venv/bin/strataocr doctor         # backend (CPU/MPS/CUDA), shaping, fonts

make synthetic-smoke               # 7k synthetic English text lines (deterministic, seed-pinned)
make dataset-validate              # fail-closed license/integrity/Unicode/leakage validation
make train-recognition-smoke       # scratch-train StrataRecNet; exports and registers an artifact
.venv/bin/strataocr models list
.venv/bin/strataocr models activate <version>
make evaluate-recognition          # held-out test split: CER / GER / AER (aksara) / WER / exact + latency
.venv/bin/strataocr models inspect <version>     # full provenance (random init, datasets, checksums)
.venv/bin/strataocr ocr line path/to/line.png    # recognize a cropped text line
make test
```

Full-page OCR needs a detector as well:

```bash
make synthetic-pages-smoke && make train-detection-smoke
.venv/bin/strataocr models activate <detector-version>
.venv/bin/strataocr ocr image page.png -o result.json
.venv/bin/strataocr ocr image page.tiff --format alto -o page.alto.xml   # json txt md csv html alto hocr
.venv/bin/strataocr ocr pdf doc.pdf --output-dir results/                 # multi-page TIFF works the same way
```

If no model is activated, OCR commands fail with `model_unavailable`. They never return made-up text.

## Layout

| Path | Purpose |
|---|---|
| `strataocr/core` | errors, hashing, atomic I/O, device detection, Unicode/script utilities |
| `strataocr/data` | dataset manifests, fail-closed license policy, validator, dataset cards |
| `strataocr/synthetic` | deterministic line/page generator (lexicons, fonts, rendering, degradations) |
| `strataocr/recognition` | StrataRecNet (CNN + BiLSTM + CTC), tokenizer, decoders, inference |
| `strataocr/detection` | StrataDetNet (segmentation detector), geometry, postprocessing, inference |
| `strataocr/training` | trainers, configs, data loading, local experiment tracker |
| `strataocr/evaluation` | recognition/detection metrics and evaluation reports |
| `strataocr/registry` | safetensors artifacts, provenance, registry lifecycle, model cards |
| `strataocr/pipeline` | end-to-end OCR, reading order, result schema, exports |
| `strataocr/preprocessing` | untrusted input validation, PDF rasterization |
| `configs/` | synthetic, training, evaluation configs; font inventory; vocabulary |
| `docs/` | ADRs, research notes, data governance, threat model, metrics |

Datasets, fonts, checkpoints and experiment outputs are kept out of Git (`datasets/`, `assets/fonts/`,
`artifacts/`). Everything can be regenerated from configs.

## Principles

Correctness and provenance come before speed. Unverified data fails closed. No metric is reported without
the report that produced it. No paid or hosted dependency is required.
See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and [ARCHITECTURE.md](ARCHITECTURE.md).

License: Apache-2.0. Fonts are OFL-1.1 (downloaded, not redistributed here).
