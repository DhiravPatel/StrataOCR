# StrataOCR — Master Engineering Specification v2.0

**Product:** Open-source, self-hosted OCR and document intelligence platform
**Status:** Authoritative build specification (supersedes v1.0)
**Audience:** Founding engineer, ML researchers, Claude Code implementation agent, reviewers
**Primary languages:** English + 9 Indian scripts (Indic-first, mixed-script native)
**Model policy:** Own architectures, trained from random initialization (Track A). External models only in an isolated research track (Track B).

---

## How to use this document

| You are… | Read |
|---|---|
| Starting the repo | §0, §1, §2, §27 (Claude Code prompt), §28 (task backlog) |
| Building models | §4–§9, §12–§14 |
| Building data | §10, §11 |
| Building the service | §15–§21 |
| Hardening for release | §22–§26 |
| Looking up a template | Appendices A–M |

Normative words: **MUST** = release-blocking; **SHOULD** = strong default, deviation needs an ADR; **MAY** = optional.

---

# 0. Ground truth: what "world's best" means and how we will honestly get there

## 0.1 The ambition
StrataOCR aims to be the most accurate **open, self-hostable, scratch-trained** OCR system for **Indian scripts + English**, with production-grade structure output (layout, reading order, tables, fields). That is a winnable, specific target. "Best OCR in the world on every benchmark" is not a meaningful engineering goal and MUST NOT be claimed.

## 0.2 What actually determines OCR accuracy (ranked)
1. **Data volume, diversity, and label quality** — dominates everything else. Real-world held-out data per script, plus very large shaped synthetic data.
2. **Correct Unicode handling and tokenization** — for Indic scripts, wrong shaping/segmentation silently caps accuracy.
3. **Detection quality** — a missed or badly cropped line cannot be recognized.
4. **Recognizer architecture and capacity** — matters, but less than 1–3.
5. **Training recipe** — augmentation, curriculum, schedule, regularization, EMA, long training.
6. **Language modelling / decoding** — lexicon-free beam search with an optional own character LM adds measurable gains on noisy inputs.
7. **Pre-processing and quality gating** — deskew, orientation, DPI normalization.
8. **Evaluation discipline** — without clean held-out sets, you can't tell real gains from overfitting.

## 0.3 Honest compute reality
| Tier | Hardware | Realistic outcome |
|---|---|---|
| T0 | 24 GB Apple Silicon laptop | Architecture work, synthetic gen, unit/smoke training, small single-script recognizers (5–20M params) to useful accuracy on printed text |
| T1 | 1× consumer GPU (24 GB, e.g. RTX 3090/4090 class) | Multi-script printed recognizer (20–60M), detector, layout models; competitive printed accuracy |
| T2 | 4–8× datacenter GPUs (rented/academic/donated) | Large multi-script recognizer (60–300M), page-level end-to-end model, handwriting |
| T3 | Large cluster | Foundation-scale document model — **non-goal for v1–v2** |

All configs MUST run at T0 with a smoke profile and scale to T1/T2 via config only. No tier above T0 is mandatory.

## 0.4 Accuracy targets (targets, not claims)
Targets are evaluated on StrataOCR's own held-out real test sets (§13). They become claims only after a benchmark report exists.

| Milestone | Printed English CER | Printed Indic CER (per script, grapheme-level) | Detection F1 (IoU 0.5) |
|---|---|---|---|
| M1 smoke | pipeline works, no target | — | — |
| M2 alpha | ≤ 3% | ≤ 8% on 2 scripts | ≥ 0.85 |
| M3 beta | ≤ 1.5% | ≤ 4% on 6 scripts | ≥ 0.92 |
| M4 v1.0 | ≤ 1.0% | ≤ 2.5% on all 9 scripts | ≥ 0.95 |
| M5 stretch | ≤ 0.6% | ≤ 1.5% | ≥ 0.97 |

Handwriting, degraded historical text and scene text get separate, looser targets and separate reports.

## 0.5 Non-negotiables
- No pretrained OCR/vision weights in Track A. No external OCR engine in the default pipeline.
- No fabricated metrics. Every number traces to a run ID, checkpoint SHA-256 and dataset manifest hash.
- No unverified data in training. Unknown license = blocked.
- No document content leaves the host. No telemetry by default.

---

# 1. Product vision

StrataOCR lets developers and organizations process scanned images and PDFs locally or on their own servers. It returns recognized text with geometry, reading order, script/language hints, confidence, tables, structured regions, extracted fields and exports.

## 1.1 Personas
| Persona | Need | Primary surface |
|---|---|---|
| Developer | OCR in an app via API/SDK | REST, Python SDK |
| Ops/back-office team | Bulk invoices, forms, IDs | Batch jobs, Studio |
| Annotator/reviewer | Correct output, build datasets | Studio annotation |
| ML researcher | Train, evaluate, compare | CLI, experiment store |
| Platform admin | Deploy, secure, monitor | Docker, Settings, metrics |

## 1.2 Supported workflows
1. Single image OCR.
2. Multi-page PDF OCR (scanned and born-digital; born-digital text layer MAY be used as a hint but OCR output is always reported separately).
3. Batch processing with per-page failure isolation.
4. Human correction and annotation with history.
5. Dataset validation, synthetic generation, import of approved corpora.
6. Training, evaluation, checkpointing, model registry, promotion/rollback.
7. REST API, Python SDK, CLI, web Studio.
8. Self-hosted Docker deployment and fully offline operation.

## 1.3 Non-goals (v1)
- Accuracy guarantees.
- Foundation-scale VLM training.
- Mandatory LLM post-correction.
- Hosted-only SaaS.
- Multi-node distributed training orchestration (single-node multi-GPU via DDP is allowed in v1.x).
- Every language/handwriting/historic script on day one.
- Tesseract, PaddleOCR, EasyOCR, docTR, TrOCR, Surya, cloud OCR or any other engine as primary inference.

## 1.4 Engineering principles
1. Correctness and reproducibility before speed.
2. Own the core models.
3. Data provenance and licensing are mandatory.
4. Unicode correctness is first-class.
5. No fabricated metrics or unsupported comparisons.
6. Bounded everything: queues, file sizes, pages, pixels, memory, time.
7. Privacy by default.
8. Fail visibly: low confidence, unsupported scripts, malformed input.
9. Human review and explicit, provenance-tagged correction export.
10. No mandatory paid dependency.
11. Single-node correctness before distributed features.
12. Every module has a contract (schema), a test suite, and an owner doc.

---

# 2. Requirements catalogue

Each requirement has an ID used in `REQUIREMENTS_TRACEABILITY.md`. Format: `REQ-<AREA>-<NNN>`.

## 2.1 Functional
| ID | Requirement | Priority |
|---|---|---|
| REQ-OCR-001 | Accept PNG, JPEG, TIFF (multi-page), WEBP, BMP, PDF | MUST |
| REQ-OCR-002 | Return line-level text with polygon geometry in original page pixels | MUST |
| REQ-OCR-003 | Return word-level boxes where the recognizer supports alignment | SHOULD |
| REQ-OCR-004 | Return reading order for blocks and lines | MUST |
| REQ-OCR-005 | Return per-line script and language hints with scores | MUST |
| REQ-OCR-006 | Return raw recognition scores and low-confidence spans | MUST |
| REQ-OCR-007 | Detect and correct page orientation (0/90/180/270) | MUST |
| REQ-OCR-008 | Deskew pages within ±15° | MUST |
| REQ-OCR-009 | Handle mixed-script lines (e.g. Hindi + English + digits) | MUST |
| REQ-OCR-010 | Vertical text and rotated lines inside a page | SHOULD |
| REQ-LAY-001 | Classify regions: title, heading, paragraph, list, table, figure, caption, header, footer, page-number, footnote, form-field, signature, stamp | MUST |
| REQ-LAY-002 | Multi-column reading order | MUST |
| REQ-TAB-001 | Detect tables and recover rows, columns, cells, spans | MUST |
| REQ-TAB-002 | Export tables to CSV, HTML, JSON | MUST |
| REQ-TAB-003 | Flag ambiguous structures instead of inventing them | MUST |
| REQ-CLS-001 | Document type classification when model available | SHOULD |
| REQ-KIE-001 | Schema-driven field extraction with source-region references | SHOULD |
| REQ-EXP-001 | Export JSON, TXT, Markdown, CSV, HTML, ALTO XML, hOCR, searchable PDF | MUST (JSON/TXT/MD/PDF), SHOULD (rest) |
| REQ-BAT-001 | Batch jobs with progress, cancel, retry, per-page failure isolation | MUST |
| REQ-ANN-001 | Annotation editor for geometry, text, order, tables | MUST (v1.0) |
| REQ-DAT-001 | Dataset manifest validation, fail closed | MUST |
| REQ-SYN-001 | Deterministic synthetic generator | MUST |
| REQ-TRN-001 | Reproducible training with resume | MUST |
| REQ-REG-001 | Model registry with provenance enforcement | MUST |

## 2.2 Non-functional
| ID | Requirement | Target |
|---|---|---|
| NFR-PERF-001 | CPU single page A4 @300 DPI, printed, end-to-end p50 | ≤ 4 s on 8-core x86 (v1.0 target) |
| NFR-PERF-002 | GPU throughput printed pages | ≥ 5 pages/s on T1 GPU (v1.0 target) |
| NFR-MEM-001 | Inference worker peak RAM, default model set | ≤ 3 GB |
| NFR-SEC-001 | Localhost bind by default | MUST |
| NFR-SEC-002 | No content in logs by default | MUST |
| NFR-REL-001 | Worker crash does not lose queued jobs | MUST |
| NFR-PORT-001 | Linux x86_64, Linux arm64, macOS arm64 | MUST |
| NFR-OFF-001 | Fully offline after install | MUST |
| NFR-REP-001 | Same seed + config + data ⇒ metrics within documented tolerance | MUST |

---

# 3. Language, script and Unicode strategy

## 3.1 Priority scripts
| Lang | Script | Unicode block | Virama | Notes |
|---|---|---|---|---|
| English | Latin | 0000–007F, 0080–024F | — | Ligatures fi/fl in fonts; smart quotes |
| Hindi | Devanagari | 0900–097F, A8E0–A8FF | U+094D | Nukta U+093C, conjuncts, reph, shirorekha |
| Marathi | Devanagari | same | U+094D | ळ U+0933, eyelash ra (र्‍ with ZWJ) |
| Gujarati | Gujarati | 0A80–0AFF | U+0ACD | No headline |
| Bengali | Bengali | 0980–09FF | U+09CD | Khanda ta U+09CE, ya-phala, Assamese ৰ ৱ |
| Tamil | Tamil | 0B80–0BFF | U+0BCD (pulli) | Few conjuncts; two-part vowel signs |
| Telugu | Telugu | 0C00–0C7F | U+0C4D | Stacked vattulu, deep vertical extent |
| Kannada | Kannada | 0C80–0CFF | U+0CCD | Similar stacking to Telugu |
| Malayalam | Malayalam | 0D00–0D7F | U+0D4D | Chillu U+0D7A–0D7F, old vs reformed orthography |
| Punjabi | Gurmukhi | 0A00–0A7F | U+0A4D | Addak U+0A71, tippi/bindi |

Later: Odia (0B00–0B7F), Assamese (Bengali block), Urdu (Arabic, RTL), Sanskrit (Devanagari + Vedic extensions 1CD0–1CFF), Konkani, Kashmiri, Sindhi, Meitei Mayek (ABC0–ABFF), Nepali, Santali (Ol Chiki 1C50–1C7F).

A language is "supported" only after a held-out evaluation report exists for it.

## 3.2 Unicode rules (MUST)
1. UTF-8 everywhere: API, storage, CLI, logs, Studio, files.
2. Preserve combining marks, nukta, matras, virama, ZWJ (U+200D), ZWNJ (U+200C), and script-specific signs.
3. Code points ≠ user-perceived characters. Evaluation uses grapheme clusters (§3.4).
4. Normalization policy: **training labels and evaluation are NFC**; raw decoder output is retained in `text_raw`; API `text` is NFC.
5. Pre-composed vs decomposed nukta forms (e.g. U+0958 क़ vs U+0915 U+093C) MUST be normalized consistently. Note: U+0958–U+095F are composition exclusions — NFC yields the *decomposed* sequence. Labels MUST be NFC-normalized before tokenization so both forms map identically.
6. ZWJ/ZWNJ are meaningful (Malayalam chillu legacy forms, Marathi eyelash ra, Bengali ya-phala control). They are tokens, never stripped silently. A separate "visual-equivalence" metric MAY ignore them, documented as such.
7. Distinguish `script` (ISO 15924: Latn, Deva, Gujr, Beng, Taml, Telu, Knda, Mlym, Guru), `language` (BCP 47: en, hi, mr, gu, bn, ta, te, kn, ml, pa), `direction` (ltr/rtl/ttb), `normalization`.
8. Digits: support ASCII and native digits per script (e.g. Devanagari U+0966–096F). Never convert one to another in output.
9. Never substitute transliteration for recognition.
10. Reject or flag invalid sequences produced by the decoder (e.g. a matra with no base) via an orthographic validator; do not silently "fix" them.

## 3.3 Tokenization strategy (decision: ADR-004/ADR-005)
| Option | Pros | Cons | Use |
|---|---|---|---|
| Code point | Small vocab (~150/script), trivial | Long sequences, CTC must emit invisible marks, ordering ambiguity (pre-base matras render left but are stored after) | Baseline v0 for Latin only |
| Extended grapheme cluster (UAX #29) | Aligns with visual units for many cases | UAX#29 legacy rules split Indic conjuncts at virama; vocab grows to a few thousand | Evaluation unit |
| Aksara / orthographic syllable (Indic-aware cluster: (C virama)* C (nukta)? (matra)* (modifier)*) | Matches visual glyph clusters best, short sequences | Vocab 3k–15k per script, long-tail rare clusters | **Primary recognition token for Indic** |
| Subword (BPE/unigram on aksaras) | Compresses common words | Hurts rare words/names, harder to align | v2 attention decoder experiment |

**Decision:** Recognition v1 uses a **hybrid vocabulary**: aksara tokens for frequent clusters (covering ≥ 99.5% of training-corpus cluster occurrences per script) + code-point fallback tokens so any valid string is representable. The tokenizer MUST round-trip: `detokenize(tokenize(s)) == NFC(s)` for all strings in the test corpus. Note: UAX#29 in Unicode 15.1+ added Indic conjunct break rules (GB9c) for some scripts; the implementation MUST pin its segmentation library version and test both behaviours.

## 3.4 Grapheme/aksara segmentation implementation
- Use the `regex` Python module `\X` for extended grapheme clusters (pin version), plus a StrataOCR aksara segmenter implemented as a deterministic state machine per script.
- Aksara grammar (Devanagari-family, simplified):
  ```
  AKSARA := (CONS NUKTA? VIRAMA (ZWJ|ZWNJ)?)* CONS NUKTA? (MATRA)* (VIRAMA)? (MODIFIER)*
          | INDEP_VOWEL (MODIFIER)*
          | DIGIT | PUNCT | SPACE | OTHER
  MODIFIER := candrabindu | anusvara | visarga | avagraha-context
  ```
- Per-script tables (consonants, matras, modifiers) live in `strataocr/core/unicode/scripts/<script>.py`, generated from Unicode Character Database `IndicSyllabicCategory.txt` (pinned UCD version) — not hand-typed.
- Property tests: random valid syllable generation → segment → join == input.

## 3.5 Script and language identification
- Line-level **script ID** classifier (own CNN, 10–20 classes incl. "unknown") on crops; ≥ 99% target accuracy on clean printed lines.
- Language hint from recognized text using an own character n-gram model per language (Hindi vs Marathi share Devanagari — distinguished by lexical statistics; low-confidence ⇒ report script only).
- Mixed-script lines: recognizer is multi-script; script ID becomes a soft hint (routing to script-specialist recognizers in v1 if a single multi-script model underperforms).

## 3.6 Directionality
- v1: LTR scripts. Output `direction` per line.
- RTL (Urdu) deferred; result schema already supports `rtl` and logical-order text.
- Vertical text: detector handles rotated polygons; recognizer receives rectified crops.

---

# 4. System architecture overview

```
               ┌──────────────────────────── Inference path ───────────────────────────┐
 input ─► validate ─► decode/rasterize ─► quality+orientation ─► preprocess ─► DETECT ─►
   crop/rectify ─► SCRIPT-ID ─► RECOGNIZE (+beam/LM) ─► LAYOUT ─► READING ORDER ─► TABLES ─►
   KIE (optional) ─► assemble result ─► export
               └───────────────────────────────────────────────────────────────────────┘

 Training path (separate process, separate privileges):
 manifests ─► validator ─► dataset builder ─► trainer ─► evaluator ─► checkpoint+provenance ─► registry
```

Module boundaries (Python packages):
| Package | Responsibility | Depends on |
|---|---|---|
| `strataocr.core` | geometry, unicode, schemas, errors, config, hashing, logging | none (stdlib, numpy, pydantic) |
| `strataocr.preprocessing` | decode, rasterize, orientation, deskew, normalize | core |
| `models.*` | nn.Module definitions only, no I/O | torch, core |
| `strataocr.detection` | detector inference + postprocess | models.detection, core |
| `strataocr.recognition` | tokenizer, decoder, recognizer inference | models.recognition, core |
| `strataocr.layout`, `.tables` | layout/table inference, reading order | models.*, core |
| `strataocr.pipeline` | orchestrates stages, timings, errors | all inference packages |
| `strataocr.registry` | artifact storage, provenance validation, safe loading | core |
| `strataocr.api`, `.cli`, `.sdk` | surfaces | pipeline, registry |
| `training.*` | datasets, augmentations, trainers, evaluators | models, core, registry |

Rule: `models.*` never imports `training.*` or `api.*`. Enforced with `import-linter` contracts in CI.

---

# 5. Image preprocessing

## 5.1 Decode
- Images: Pillow with `Image.MAX_IMAGE_PIXELS` set from config (default 178 MP hard, 60 MP soft warn); EXIF orientation applied then stripped; convert to RGB uint8; 16-bit TIFF scaled down.
- PDF: rasterize in a sandboxed subprocess using `pypdfium2` (Apache-2.0/BSD) at configurable DPI (default 300, max 600). Page count limit (default 500). Per-page timeout (default 30 s). Born-digital text extraction optional, stored separately as `pdf_text_layer`, never mixed into OCR text.
- Record `transform_chain`: every geometric transform as a 3×3 matrix so output geometry maps back to original page pixels exactly.

## 5.2 Quality assessment (outputs warnings, never blocks unless configured)
| Check | Method | Warning code |
|---|---|---|
| Resolution | estimated x-height in px from detector or connected components; < 12 px | `LOW_RESOLUTION` |
| Blur | variance of Laplacian normalized by size | `BLURRY` |
| Contrast | percentile spread p95−p5 | `LOW_CONTRAST` |
| Noise | median-filter residual energy | `NOISY` |
| Skew | Hough / projection profile | `SKEWED` (if > 1°, corrected) |
| Blank | ink ratio < threshold | `BLANK_PAGE` |
| Overexposure | % saturated pixels | `OVEREXPOSED` |

## 5.3 Orientation
Own small CNN classifier (4 classes: 0/90/180/270) trained on synthetic + real pages, input 384×384 downscaled grayscale, plus a text-line-direction vote from the detector as a cross-check. If the two disagree with low confidence, emit `ORIENTATION_UNCERTAIN`.

## 5.4 Deskew
Projection-profile maximization over ±15° at 0.1° resolution on a downscaled binarized page; refine with detected line angles. Apply via affine warp; record matrix.

## 5.5 Normalization for models
- Detector input: long side resized to `det.max_side` (default 1536, multiple of 32), aspect preserved, padded; ImageNet-style mean/std NOT assumed — dataset-computed stats stored in model config.
- Recognizer input: crop → perspective rectify (polygon → rectangle via TPS for curved, homography for quads) → grayscale or RGB per config → height `H` (default 48; 64 for Telugu/Kannada/Malayalam due to vertical extent — configurable per model) → width scaled by aspect, capped at `max_width` (default 1024); longer lines split at whitespace gaps with overlap and merged.
- Optional: CLAHE, adaptive binarization (Sauvola) as augmentation-aligned preprocessing — only if the model was trained with it (recorded in `preprocessing_version`).

---

# 6. Text detection model (StrataDet)

## 6.1 Task definition
Input page image → set of text-line polygons (default granularity: **line**; word granularity optional head) with scores. Geometry convention (ADR-006): page pixel coordinates, origin top-left, x right, y down, polygons clockwise starting at top-left-most point, float32, at least 4 points, max 32 points.

## 6.2 Architecture v1 (segmentation-based, own implementation)
- **Backbone:** StrataNet-D, a ResNet-style CNN designed in-repo: stem (3×3 conv s2 ×2) → 4 stages with channels [64,128,256,512], depths [2,2,4,2] (small) / [3,4,6,3] (base); residual blocks with BN+SiLU; optional deformable conv in stage 3–4 only if exportable.
- **Neck:** FPN-style top-down + bottom-up (PAN) fusion to 1/4 resolution, 256 channels; concat of upsampled levels → 1/4 map.
- **Heads (1/4 resolution, upsampled ×4 via transposed conv for training loss):**
  1. Text-kernel probability map P (shrunk polygons, shrink ratio r=0.4 via Vatti clipping, distance D = A(1−r²)/L).
  2. Threshold map T (border band supervision).
  3. Approximate binary map B = sigmoid(k·(P−T)), k=50 (differentiable binarization concept from the literature, implemented from the paper's equations — not from third-party code).
  4. Optional: line-direction head (2 channels, cos/sin) for vertical/rotated text.
- **Loss:** L = L_P (BCE with OHEM 3:1) + α·L_B (Dice) + β·L_T (L1 in band), α=1, β=10.
- **Postprocess:** threshold P at 0.3 → connected components → contour → filter area/score (mean P inside ≥ 0.6) → unclip by D' = A·1.5/L → min-area-rect or polygon simplification (Douglas–Peucker ε=0.002·perimeter) → map back via inverse transform chain → clip to page.
- **Sizes:** small ≈ 12M params, base ≈ 25M.

## 6.3 Architecture v2 candidates (research notes required)
- Transformer neck (deformable attention) for dense/small text.
- Instance-aware head for touching lines (e.g. kernel + pixel embedding clustering).
- Unified detector predicting line, word and paragraph grouping.

## 6.4 Line grouping
If detector runs at word level: group words into lines by baseline/height affinity graph (edges when vertical overlap ≥ 0.5·min height and horizontal gap ≤ 1.5·median height) → connected components → ordered left→right.

## 6.5 Detection evaluation
Precision/recall/F1 with one-to-one polygon matching at IoU ≥ 0.5 (also report 0.7 and the "TIoU"-style tightness metric). Small-text (< 16 px height) and dense-page breakdowns. Matching implemented with `shapely` polygon IoU + Hungarian assignment (scipy).

---

# 7. Text recognition model (StrataRec)

## 7.1 Task
Rectified line crop → Unicode string + per-token scores + optional character x-positions.

## 7.2 v1: Convolutional-Transformer encoder + CTC (primary baseline)
```
input  B×C×H×W         (H=48, W≤1024, C=1 or 3)
stem   conv3×3 s(2,1)? → BN → SiLU   (keep horizontal resolution)
stage1 [ConvBlock×2] 64ch,  downsample H/2
stage2 [ConvBlock×2] 128ch, downsample H/2, W/2
stage3 [ConvBlock×2 + LocalMixer] 256ch, downsample H/2
stage4 [GlobalMixer(Transformer)×N] 256–384ch
collapse height: adaptive avg pool over H → B×T×D   (T = W/4)
sequence: 2× BiLSTM(256) OR 4× Transformer encoder layers (pre-LN, rel. pos bias)
head: Linear(D → |V|+1)  (+1 = CTC blank, index 0)
```
- Sizes: tiny 4M (T0 smoke), small 12M, base 30M, large 80M.
- **Loss:** CTC (PyTorch `nn.CTCLoss`, `zero_infinity=True`, reduction mean-by-target-length). Ensure T ≥ 2·label_len+1 worst case; reject/skip samples violating this and count them.
- **Regularization:** dropout 0.1, stochastic depth 0.1 (base+), label smoothing not applied to CTC; EMA of weights (decay 0.9995) used for eval.
- **Decoding:** greedy (default fast path), prefix beam search (width 5–10), optional shallow fusion with an own character/aksara n-gram or small Transformer LM (λ tuned on validation only), optional lexicon constraint for field extraction.

## 7.3 v2: Hybrid CTC + attention decoder
- Shared encoder; autoregressive Transformer decoder (4–6 layers, d=384) with cross-attention; joint loss L = λ·CTC + (1−λ)·CE, λ=0.3.
- Decoding: attention beam search rescored with CTC prefix scores (joint decoding), length normalization.
- Adds robustness on curved/noisy text and implicit language modelling; risk of hallucination on blank/garbage crops — mitigated by CTC agreement check: if attention output edit distance to CTC greedy > threshold, emit `RECOGNITION_DISAGREEMENT` and return CTC result.

## 7.4 v3: Page-level end-to-end model (research, T2)
Own encoder-decoder that reads a page region (up to 1024×1024) and emits structured markup (text with line breaks, layout tags, table markup). Only pursued after v1/v2 metrics plateau and T2 compute exists. MUST keep line-level geometry via auxiliary detection head or attention-derived alignment; never ship text without geometry.

## 7.5 Multi-script handling
- **Option A (default v1):** one multi-script model, joint vocabulary (union of per-script aksara vocabularies + Latin + digits + punctuation; ~20–40k tokens). Script-balanced sampling.
- **Option B:** per-script specialist models routed by script ID; falls back to multi-script model on mixed lines.
- Decision rule: ship B for any script where A is ≥ 15% relatively worse in CER than the specialist on held-out data.

## 7.6 Character positions
From CTC alignments (frame index of peak per emitted token × stride → x in crop → inverse transform to page). Word boxes = union of character spans between spaces.

## 7.7 Confidence
- Raw per-token probability (CTC peak prob), line score = geometric mean, plus min-token score.
- Calibration (temperature scaling fitted on validation) produces `calibrated_confidence` only when a calibration report exists; otherwise field is null.
- Low-confidence span = contiguous tokens below threshold (default 0.6 raw).

---

# 8. Layout, reading order, tables

## 8.1 Layout detection (StrataLayout)
- Architecture: own anchor-free detector (FCOS/centernet-style concept, own code) on StrataNet-D backbone (shared or separate weights), classes per REQ-LAY-001.
- Input page resized long side 1024.
- Loss: focal loss classification + GIoU box regression + centerness.
- Output: region boxes/polygons + class + score; lines assigned to regions by max overlap of line polygon area.

## 8.2 Reading order
- v1 rule-based baseline: XY-cut recursive segmentation with column detection, header/footer pinning, caption-to-figure attachment.
- v2 learned: pairwise ordering model over region pairs (features: geometry, class, text embedding of first tokens) → tournament → topological sort; trained on annotated orders.
- Metric: normalized Kendall's tau and order edit distance at block and line levels.
- Ambiguity: if model margin is low, emit `READING_ORDER_UNCERTAIN` on affected blocks.

## 8.3 Table recognition (StrataTable)
Pipeline:
1. Table detection (layout class `table`).
2. Structure recognition: own model predicting row separators, column separators and spanning cells:
   - v1: split-and-merge — split model predicts row/column separator probabilities along axes (1-D heads over pooled features); merge model predicts which grid cells merge (pairwise classifier).
   - v2: image-to-sequence structure decoder emitting HTML-like tokens with cell boxes.
3. Cell content: OCR lines assigned to cells by IoU of line boxes with cell boxes; lines spanning cells split by character positions.
4. Output: grid (n_rows, n_cols), cells with row/col index, rowspan/colspan, bbox, text, header flag.
- Borderless tables supported; ruled-line detection (morphology) used as feature input.
- Metrics: table detection F1; structure via TEDS-style tree edit distance similarity (own implementation from the published definition) and cell adjacency F1; text-to-cell accuracy.
- Never invent structure: if structure score < threshold, output `table` region with lines only and `TABLE_STRUCTURE_UNCERTAIN`.

## 8.4 Document classification
Own CNN/Transformer over a downscaled page + bag of recognized tokens; classes defined per deployment (invoice, receipt, ID, bank statement, letter, form, other). Trained only when ≥ 200 labelled docs per class.

## 8.5 Key information extraction (KIE)
- Schema-driven (YAML schema of fields: name, type, regex/validators, anchors, cardinality).
- v1: rule + anchor engine (keyword proximity, layout relations, regex, checksum validators e.g. GSTIN format) — deterministic, explainable.
- v2: own layout-aware token classifier (text tokens + 2-D position embeddings + visual crop features), BIO tagging.
- Every value MUST include `source_line_ids` and polygon; values without source are rejected.
- Output `validation_status`: valid / invalid_format / missing / ambiguous.

---

# 9. Auxiliary models
| Model | Purpose | Size | Notes |
|---|---|---|---|
| Orientation classifier | page rotation | ~1M | §5.3 |
| Script ID | line script | ~1–2M | §3.5 |
| Character LM | decoding fusion | n-gram or 5–20M Transformer | trained on licensed text corpora only |
| Quality regressor (optional) | predict expected CER of a line | ~1M | used for abstention/routing |
| Handwriting/printed classifier | route to HW recognizer | ~1M | v1.x |

---

# 10. Data strategy and governance

## 10.1 Data is the product
To reach §0.4 targets, plan for these approximate scales (estimates for planning, to be revised by experiments):

| Data type | M2 alpha | M3 beta | M4 v1.0 |
|---|---|---|---|
| Synthetic printed lines (all scripts) | 2M | 20M | 60M+ |
| Real printed lines, labelled, per script | 2k (2 scripts) | 10k | 30k+ |
| Real pages with line polygons | 500 | 3k | 10k+ |
| Layout-annotated pages | — | 2k | 8k+ |
| Table-annotated tables | — | 500 | 3k+ |
| Real held-out test lines per script | 1k | 2k | 5k |
| Handwritten lines (per script, where licensed) | — | optional | 10k+ |

Real data is the bottleneck. Budget engineering time for annotation tooling and partnerships (§10.6) early.

## 10.2 Dataset types
Printed lines; handwritten lines; full pages with polygons; layout regions; tables; document labels; KIE annotations; synthetic lines/pages; legally approved real held-out evaluation data.

## 10.3 Candidate public datasets (to investigate — none approved by default)
IAM, RIMES, MJSynth/Synth90k, SynthText, IIIT-ILST, IIIT-INDIC-HW-WORDS, IIIT5K, ICDAR robust reading series, FUNSD, CORD, SROIE, PubLayNet, DocLayNet, PubTabNet, FinTabNet, Indic corpora (e.g. AI4Bharat text corpora, Wikipedia dumps, government open-data portals), Project Gutenberg / public-domain scans.

For each **exact version**, record separately: image license, annotation license, commercial use, redistribution, derivatives, attribution, personal-data implications, and whether trained weights may be redistributed. Many research OCR datasets are **non-commercial** — those may only be used in Track B or an explicitly non-commercial model line, and the resulting weights carry that restriction. Status `UNVERIFIED` blocks training by default.

## 10.4 License classes (enforced by validator)
| Class | Meaning | Allowed in |
|---|---|---|
| `PERMISSIVE` | CC0, CC-BY, public domain, MIT/Apache data | All tracks, commercial weights |
| `SHARE_ALIKE` | CC-BY-SA | Training allowed per ADR-007 legal review; weights license flagged |
| `NON_COMMERCIAL` | CC-BY-NC etc. | Non-commercial model line or Track B only |
| `RESEARCH_ONLY` | custom research license | Track B only |
| `PROPRIETARY_OWNED` | data the operator owns/has written rights to | Operator's private models |
| `UNVERIFIED` | unknown | Blocked |
| `PROHIBITED` | license forbids ML use / scraped without rights | Blocked, cannot be imported |

A model's `weights_license_constraints` is the most restrictive class across its training data. Registry refuses to label a model "commercial-use OK" otherwise.

## 10.5 Dataset manifest (schema v1)
```yaml
schema_version: 1
dataset:
  id: synth-deva-lines
  name: Synthetic Devanagari printed lines
  version: 0.3.0
  task: [recognition]               # recognition|detection|layout|table|classification|kie
  scripts: [Deva]
  languages: [hi, mr]
  origin: generated                 # generated|public|partner|internal|user_correction
  source_description: "StrataSynth v0.3 with font set fonts-v2, corpus wiki-hi-2026-01 (CC-BY-SA)"
  maintainer: data-team
  collection_date: 2026-12-01
license:
  class: SHARE_ALIKE
  spdx: CC-BY-SA-4.0
  evidence_url: https://...
  evidence_sha256: "..."            # hash of saved license text
  commercial_use: true
  redistribution: true
  derivatives: true
  attribution_required: true
  weights_redistribution: allowed_with_notice
privacy:
  contains_personal_data: false
  consent_basis: not_applicable
  pii_review: passed
splits:
  policy: by_text_source_and_font  # §10.8
  train: {files: 1800000, sha256_list: splits/train.sha256}
  validation: {files: 20000, sha256_list: splits/val.sha256}
  test: {files: 20000, sha256_list: splits/test.sha256}
annotation:
  format: strataocr-lines-jsonl
  format_version: 1
  normalization: NFC
files:
  root: datasets/synthetic/synth-deva-lines/0.3.0
  count: 1840000
  manifest_sha256: "..."
known_limitations:
  - "No handwriting; limited degraded-print realism"
notes: ""
```
Validator (`strataocr dataset validate`) checks: schema, required fields, license class policy, evidence file present and hash matches, file count, per-file checksums (sampled or full per flag), split disjointness by hash and by group keys, NFC labels, charset coverage vs tokenizer, image decodability (sample), PII flags. Exit non-zero on any failure. Unknown ⇒ fail.

## 10.6 Real data acquisition plan
1. **Public-domain scans**: government gazettes, old books (verify copyright term per jurisdiction — India: generally author's life + 60 years), digitized archives with open licenses.
2. **Self-created data**: print licensed/own text in varied fonts on real printers, photograph/scan with multiple devices and conditions — fully owned, high value, cheap. Make this a standing process ("print-scan farm").
3. **Partners**: institutions/companies contributing data under a written data agreement (template Appendix J) with consent and PII handling.
4. **User corrections**: only with explicit export action + provenance + consent flag; never automatic.
5. **Crowdsourced transcription** of owned images with QA (double-entry + adjudication).

## 10.7 Annotation formats
- Lines JSONL: `{"image": "rel/path.png", "text": "...", "script": "Deva", "lang": "hi", "source_group": "...", "font": "...", "sha256": "..."}`
- Pages JSON: `{page, width, height, regions:[{id, class, polygon, lines:[{id, polygon, text, order}]}], tables:[...]}` — schema in Appendix C.
- Converters to/from: PAGE-XML, ALTO, COCO (layout), ICDAR txt.

## 10.8 Splits and leakage control
- Split by **group keys**, not random rows: text source document, font family, template, scanner/device, rendering seed range, partner.
- Near-duplicate detection: perceptual hash (pHash) on images + MinHash on text; any cross-split near-dup ⇒ validator failure.
- Final **test sets are frozen**, hash-pinned, and accessed only by `make evaluate-release` with an audit log entry. Tuning uses validation only.

## 10.9 Synthetic data engine (StrataSynth)
Correct Indic rendering requires OpenType shaping. **Use HarfBuzz shaping** (Pillow built with `libraqm`, or `uharfbuzz` + FreeType rasterization). Plain Pillow basic layout renders Indic scripts incorrectly — the generator MUST self-test shaping at startup by rendering known conjunct strings and comparing glyph counts/ids against expected HarfBuzz output; fail if shaping is unavailable.

Pipeline:
1. **Text sampler**: licensed corpora (per-script), weighted mix of: running text lines, numbers/dates/currency (₹ U+20B9), names/addresses (synthetic generators, not real PII), codes (GSTIN/PAN-like patterns, invoice numbers), mixed-script phrases, punctuation stress, rare-aksara oversampling (cover long tail: every vocabulary token ≥ N occurrences).
2. **Font sampler**: font inventory with license (OFL/Apache/etc.), per-script coverage check (reject fonts missing glyphs → tofu detection by comparing against .notdef glyph id), weight/style variation. Targets: ≥ 30 fonts per major script where licensed fonts exist (Noto, Google Fonts OFL families, government-released fonts with verified licenses).
3. **Renderer**: size 12–72 px, tracking, line height, color, bold/italic where supported, underline/strike, subscripts; output tight polygon labels from glyph boxes.
4. **Degradation** (configurable probabilities): rotation ±5°, perspective, elastic warp, curved baseline, Gaussian/motion/defocus blur, JPEG q 20–95, Gaussian/salt-pepper/speckle noise, ink bleed (morphology), faded ink, low resolution downscale-upscale, background textures (paper, recycled, newsprint), shadows, folds, stains, bleed-through (mirrored faint text), stamp overlays, handwriting-style annotations, scan lines, moiré, uneven illumination, binarization artefacts, photocopy toner effects.
5. **Page composer**: templates (book, letter, newspaper multi-column, form, invoice, receipt, bank statement, table-heavy report, ID-card-like layouts with fake data) → emits page image + polygons + layout + tables + reading order + KIE labels.
6. **Determinism**: `seed = hash(global_seed, shard_id, sample_idx)`; every sample records generator version, font id, corpus offset, degradation params. Same config+seed ⇒ byte-identical outputs on same platform; cross-platform equivalence defined as identical labels and SSIM ≥ 0.99.
7. **Sharding**: write WebDataset-style tar shards (or LMDB) of 5–10k samples with index + checksums; parallel workers with bounded memory.
8. **Synthetic realism checks**: train a small real-vs-synthetic discriminator periodically; track domain gap; report CER on real val for models trained on synthetic only vs mixed.

## 10.10 Annotation tooling requirements
Page viewer, polygon editor (add/move points, split/merge lines), transcription editor with script-aware input (InScript/phonetic IME passthrough, virtual keyboard), Unicode inspector (shows code points per grapheme), line ordering, region classes, table cell editor (split/merge, spans), validation (NFC, charset), review/adjudication workflow (annotator → reviewer → adjudicator), inter-annotator agreement reports (CER between annotators), full history and export with provenance. Corrections never auto-enter training.

## 10.11 Data cards
Every dataset version has a data card (Appendix F) generated partly from its manifest + statistics (script distribution, line length histogram, font distribution, resolution histogram).

---

# 11. Training system

## 11.1 Stack
Python ≥ 3.11, PyTorch (pinned), torchvision only for ops/transforms (no pretrained weights downloaded — `weights=None` enforced; a CI test greps for `pretrained=True`, `weights=` with non-None values, `from_pretrained`, `timm.create_model(..., pretrained=True)`, `hf_hub_download` in Track A paths), numpy, Pillow, OpenCV (headless), pydantic, PyYAML/tomllib, safetensors, `regex`, shapely, scipy.

## 11.2 Backends
`device: auto` → CUDA if available → MPS if available and all ops supported (run op self-test; CTC loss on MPS may be unsupported or slow depending on PyTorch version — fallback: compute CTC on CPU with a logged warning) → CPU. Log backend, device name, memory, and every fallback. Mixed precision: bf16 on supporting CUDA; fp16 with GradScaler otherwise; off on MPS by default.

## 11.3 Config system
- Pydantic models for every config; YAML input; unknown keys rejected; config fully resolved and saved with run (`resolved_config.yaml`) and hashed (`config_sha256`).
- Overrides via CLI `--set training.lr=3e-4`.
- Profiles: `smoke` (T0, minutes), `dev` (T0/T1, hours), `full` (T1/T2, days).

## 11.4 Trainer features (MUST)
- Seeds for python/numpy/torch (+ `torch.use_deterministic_algorithms(True, warn_only=True)` in determinism mode), worker seeding.
- Data: streaming shard reader, bucketing by width (sort within buckets to minimize padding), script-balanced sampling with temperature τ (p_s ∝ n_s^τ, τ=0.5), curriculum (short/clean → long/degraded) optional.
- Optimizer: AdamW default (β=(0.9,0.98), wd=0.05 for Transformer parts, 1e-4 for conv), LR schedule: linear warmup (1–2% steps) + cosine decay to 1–5% peak; also OneCycle option.
- Gradient accumulation, clipping (norm 5 for CTC, 1 for attention), EMA.
- NaN/Inf guard: skip step, log batch IDs, abort after K consecutive (default 10).
- Checkpoints: every N steps + best-on-val; atomic write (`tmp` → fsync → rename); includes model, optimizer, scheduler, scaler, EMA, RNG states, data-loader position, step, config hash. Keep last K.
- Resume exactly from checkpoint; test verifies loss curve continuity.
- Graceful SIGINT/SIGTERM: finish step, checkpoint, exit 0.
- `--dry-run` (validate config + data + build model + one forward, no training) and `--smoke-test` (≤ 200 steps on tiny subset).
- Eval every N steps on validation: CER/WER/exact-line, per-script; sample predictions logged (content logging allowed here because it's training data, not user data).
- Throughput, memory, step time, LR logging.

## 11.5 Recognition training recipe (starting point, tune per experiment)
| Param | smoke | dev | full |
|---|---|---|---|
| Model | tiny 4M | small 12M | base 30M / large 80M |
| Batch (lines) | 16 | 128 | 512–1024 (accum) |
| Steps | 300 | 100k | 500k–1M |
| Peak LR | 1e-3 | 1e-3 | 5e-4 to 7e-4 |
| Warmup | 20 | 2k | 10k |
| Height | 32 | 48 | 48/64 |
| Data mix synth:real | 100:0 | 90:10 | 70:30, real oversampled |
| Augment | light | full | full + curriculum |
Fine-tune phase (still Track A): after synthetic pretraining **of our own model**, continue on real data at lower LR (1e-4) — this is still scratch-trained (no external weights).

Augmentations online (GPU where possible): random crop jitter of line boxes (simulates detector errors — important!), height jitter, rotation ±3°, shear, blur, noise, JPEG, contrast/brightness, morphological erode/dilate, random padding, color inversion (5%), grid distortion.

## 11.6 Detection training recipe
Batch 16 crops of 640×640 (dev) / 1024×1024 (full), random scale 0.5–3.0, rotation ±10°, color jitter, crop ensuring text presence; 300–1000 epochs equivalent over synthetic pages, then mixed real; SGD (momentum 0.9, lr 0.007 poly) or AdamW (1e-3 cosine); eval F1 every N steps.

## 11.7 Experiment tracking
- Local store: SQLite `experiments.db` + JSONL event log per run; artifacts under `artifacts/experiments/<run_id>/`.
- Run ID: `YYYYMMDD-HHMMSS-<shortsha>-<slug>`.
- Tables: runs, metrics(run_id, step, key, value), artifacts, tags, notes.
- CLI: `strataocr exp list|show|compare|plot`.
- Optional self-hosted MLflow exporter later.

## 11.8 Model artifact format (ADR-012)
```
<model_id>/<version>/
  model.safetensors            # weights only, no pickle
  model_config.json            # architecture hyperparams
  tokenizer.json               # vocab, normalization, version
  preprocessing.json           # input size, norm stats, version
  provenance.json              # see below
  eval_report.json + eval_report.md
  model_card.md
  SHA256SUMS
```
`provenance.json`:
```json
{
  "schema_version": 1,
  "model_family": "strataocr-recognition-ctc",
  "model_version": "0.4.0",
  "architecture_version": "0.2.0",
  "track": "A",
  "initialization_method": "random",
  "pretrained_weights_used": false,
  "parent_checkpoint": null,
  "datasets": [{"id": "synth-deva-lines", "version": "0.3.0", "manifest_sha256": "..."}],
  "weights_license_constraints": "SHARE_ALIKE",
  "training_config_sha256": "...",
  "git_commit": "...",
  "git_dirty": false,
  "seed": 42,
  "framework": {"python": "3.11.9", "torch": "x.y.z", "cuda": null},
  "hardware": {"backend": "mps", "device": "Apple M-series"},
  "train_steps": 100000,
  "checkpoint_sha256": "...",
  "created_at": "2026-12-03T10:00:00Z"
}
```
`parent_checkpoint` MAY reference only another Track A StrataOCR artifact (continued training); the chain MUST terminate at `initialization_method: random`. Registry verifies the chain.

## 11.9 Safe loading
- Load weights only via `safetensors`. Training checkpoints (which need optimizer state) use `torch.load(weights_only=True)` and are never accepted from untrusted sources; registry import only accepts safetensors bundles with matching SHA256SUMS.
- Registry refuses artifacts with missing/contradictory provenance, dirty git in release mode, Track B in default pipeline, or `UNVERIFIED` data.

## 11.10 Scaling up (v1.x)
- Single-node multi-GPU via `torch.distributed` DDP (`torchrun`), same configs.
- Activation checkpointing for large models; `torch.compile` optional with equivalence test.
- Multi-node: non-goal for v1.

---

# 12. Research program (Track B and research notes)

## 12.1 Required research notes (`docs/research/`)
Each note: question, alternatives, literature summary (cited papers, read and paraphrased), license concerns, experiments run, chosen baseline, open risks.

| ID | Topic |
|---|---|
| RN-01 | CTC vs attention vs hybrid for Indic line recognition |
| RN-02 | CNN vs compact ViT vs Conv-Transformer encoders at 5–80M params |
| RN-03 | Code point vs grapheme vs aksara vs subword tokens |
| RN-04 | Detection target representations (kernel/threshold vs instance embedding vs regression) |
| RN-05 | Indic shaping, rendering and font coverage for synthesis |
| RN-06 | Synthetic-to-real domain gap and mitigation |
| RN-07 | CPU/MPS/CUDA compatibility matrix incl. CTC on MPS |
| RN-08 | Export and quantization (ONNX, INT8, dynamic shapes) |
| RN-09 | Decoding: beam width, LM fusion, lexicons |
| RN-10 | Reading-order models |
| RN-11 | Table structure approaches |
| RN-12 | Handwriting recognition data and augmentation |
| RN-13 | Confidence calibration and abstention |
| RN-14 | Page-level end-to-end models (v3 feasibility) |

## 12.2 Track B rules
- Lives in `research/trackb/` with its own `pyproject` extras group `[trackb]`, never imported by `strataocr/`.
- External models run only in Track B experiments to establish reference baselines on **our** test sets for internal comparison.
- External comparisons in public reports require: same test set, documented versions/settings, license allowing benchmarking, and wording "on StrataOCR test set vX".
- Fine-tuned external models are named `trackb-<upstream>-ft-*`, can never be registered in the default registry namespace.

## 12.3 Experiment discipline
- Every experiment has a hypothesis, config diff, expected effect, run IDs, result, decision. Logged in `docs/research/experiments/EXP-NNNN.md`.
- Ablations: change one variable; ≥ 2 seeds for decisions where effect < 10% relative.
- Report mean ± std across seeds when claiming improvements.

---

# 13. Evaluation and benchmark policy

## 13.1 Recognition metrics
- **CER** = (S + D + I) / N over units, computed with Levenshtein on: (a) code points NFC, (b) grapheme clusters (`\X`), (c) aksaras. Report all three; headline Indic metric = aksara CER; headline Latin = code-point CER.
- **WER**: whitespace-tokenized words after NFC; for scripts without spaces (none in priority set) N/A.
- **Exact line accuracy**.
- **Normalized variants**: case-folded (Latin), punctuation-stripped, whitespace-collapsed, digit-script-folded — each named explicitly.
- Corpus-level (sum of edits / sum of lengths), not mean of per-line CER (also report the latter separately).
- Error analysis: top confusions per script (substitution pairs), per-length buckets, per-font, per-resolution, per-degradation.
- Implementation: own Levenshtein with backtrace (tested against brute force), `rapidfuzz` allowed as fast path with equivalence test.

## 13.2 Detection metrics
Precision, recall, F1 at IoU 0.5 and 0.7; one-to-one Hungarian matching; ignore regions ("don't care") supported; small-text and dense breakdowns; end-to-end detection+recognition F1 (match requires IoU ≥ 0.5 and exact text match, plus a CER-tolerant variant).

## 13.3 Layout/table/order
mAP@[.5:.95] and per-class AP for layout; reading order Kendall tau; table detection F1; TEDS and TEDS-struct; cell adjacency F1; merged-cell accuracy; text-to-cell accuracy.

## 13.4 End-to-end and operations
Page-level CER/WER with reading-order-aware alignment (concatenate in predicted order vs ground-truth order; also order-agnostic bag-of-lines CER); KIE field precision/recall/F1 (exact and normalized); abstention rate vs error rate curves; p50/p95/p99 latency; pages/s with hardware, image size, batch, model; peak RAM/VRAM; artifact size.

## 13.5 Test-set design
Per script: clean print, low-res/degraded print, photographed (phone), mixed-script, numbers-heavy (forms/invoices), tables, handwriting (where licensed). Minimum 1,000 lines per (script × category) for v1.0 claims, with 95% bootstrap confidence intervals reported.

## 13.6 Benchmark report contents (MUST)
Dataset ID/version/license, split + manifest checksum, checkpoint checksum, preprocessing version, decoding settings, hardware, OS, runtime versions, batch size, normalization rules, timing methodology (warmup runs, number of runs, what's included), exclusions, confidence intervals, limitations. Generated by `strataocr evaluate --report` into `benchmarks/reports/<date>-<model>-<dataset>.md` + `.json`.

## 13.7 Regression gates in CI
A frozen small "regression set" (few hundred lines/pages, permissive license) evaluated on every model PR; CER may not regress > 2% relative vs the current promoted model without an approved override.

---

# 14. Inference pipeline

## 14.1 Stages
1. Validate input (MIME by magic bytes, size, dimensions, pages).
2. Decode / rasterize in sandboxed worker.
3. Quality, orientation, skew estimation.
4. Deterministic preprocessing.
5. Detect text.
6. Crop + rectify lines.
7. Script ID.
8. Recognize (batched by width bucket; greedy or beam).
9. Language hints.
10. Layout + reading order.
11. Tables (if enabled).
12. KIE (if schema supplied).
13. Assemble result with provenance, warnings, timings.
14. Export.

Each stage: typed input/output, `StageResult{ok, data, warnings[], error?, timing_ms}`. Page-level failure isolation: a failing page yields `{"status":"failed","error":{...}}` while others continue.

## 14.2 Pipeline profiles
| Profile | Detector | Recognizer | Decoding | Layout/Table | Use |
|---|---|---|---|---|---|
| `fast` | small | small | greedy | off/rule | CPU, high volume |
| `balanced` (default) | base | base | beam 5 | on | general |
| `accurate` | base + TTA | large / hybrid | joint beam + LM | on | quality-critical |

TTA for accurate: multi-scale detection merge; recognition with 2 crop paddings, choose higher score or ROVER-style consensus.

## 14.3 Input security
MIME by content; limits on upload size (default 50 MB), dimensions, pages, decompressed pixels, archive expansion (zip uploads disabled by default), processing time; decompression-bomb rejection; no embedded scripts/JS/macros executed (pdfium rendering only, no JS); uploads stored outside web root under generated UUIDv7 names; never trust client filenames/paths; parsing in constrained subprocess with rlimits (CPU time, address space), no network, seccomp/AppArmor profile in Docker.

## 14.4 Confidence and abstention
Expose raw scores; `calibrated_confidence` only with calibration report; low-confidence spans; unsupported-script warning when script ID returns a script without a supported model; configurable review thresholds producing `needs_review: true`; never hallucinate missing characters.

## 14.5 Searchable PDF
Original page image preserved at original resolution; invisible text layer (render mode 3) positioned per line/word with horizontal scaling to match box width; correct page rotation; embed a Unicode-capable font subset with ToUnicode CMap so copy/paste yields correct Indic text (test: extract with pdfium and compare NFC strings); metadata marks "OCR-derived by StrataOCR <version>". Implement with `pikepdf`/own content-stream writer or a permissively licensed PDF library — verify license (avoid AGPL dependencies in core if the project license is permissive).

## 14.6 Performance engineering
- Batch recognition across lines and pages; width-bucket padding.
- Model warm-up at worker start; pinned memory; `torch.inference_mode()`.
- Export: ONNX (opset pinned) with dynamic width axis; ONNX Runtime CPU/CUDA/CoreML execution providers optional; equivalence tests (max abs diff, CER delta ≤ 0.05 abs pts on regression set).
- Quantization: dynamic INT8 for Linear/LSTM on CPU; static INT8 for conv backbones with calibration set; report accuracy delta; ship only if CER delta ≤ 2% relative.
- Thread control: `torch.set_num_threads` per worker from config to avoid oversubscription.

---

# 15. Runtime architecture

## 15.1 Single-node v1
- **API**: FastAPI (uvicorn), stateless, auth, validation, enqueue.
- **Queue**: SQLite-backed durable job queue (table `jobs` with lease/heartbeat), bounded depth (default 1,000 pages).
- **Workers**: separate processes (N configurable), each loads models once, leases jobs, heartbeats; crashed worker's lease expires → job requeued (max attempts 3 → `failed`).
- **Sandbox subprocess** for decoding/rasterizing untrusted files.
- **Storage**: local filesystem for blobs (`data/blobs/<sha256[0:2]>/<sha256>`), SQLite (WAL mode) for metadata; Alembic migrations.
- **Studio**: static React build served by API (or separate nginx), talks to `/api/v1` only.
- **Training**: separate CLI process, separate user/permissions in Docker, no access to user documents unless explicitly exported.

## 15.2 Optional scale-out (v1.x, not required)
PostgreSQL instead of SQLite, Redis/Valkey queue, S3-compatible self-hosted object store (e.g. MinIO-compatible — verify license), multiple worker hosts. All behind interfaces (`BlobStore`, `JobQueue`, `MetadataStore`) so v1 code doesn't change.

## 15.3 Repository layout
```text
strataocr/
├── README.md LICENSE CONTRIBUTING.md SECURITY.md CODE_OF_CONDUCT.md CLAUDE.md
├── IMPLEMENTATION_STATUS.md TASKS.md NEXT_SESSION.md REQUIREMENTS_TRACEABILITY.md CHANGELOG.md
├── Makefile pyproject.toml uv.lock (or requirements lock) .pre-commit-config.yaml
├── docs/
│   ├── architecture/ research/ research/experiments/ data-governance/
│   ├── model-cards/ dataset-cards/ api/ operations/ security/ decisions/ user-guide/
├── configs/{detection,recognition,layout,table,orientation,scriptid,synthetic,training,pipeline}/
├── datasets/{manifests,raw,processed,synthetic,licenses}/        # raw/processed gitignored
├── models/{common,detection,recognition,layout,table,document,aux}/
├── training/{data,augmentations,trainers,evaluators,experiments,scripts}/
├── strataocr/
│   ├── core/{unicode,geometry,schemas,config,errors,hashing,logging}/
│   ├── preprocessing/ detection/ recognition/ layout/ tables/ kie/
│   ├── pipeline/ inference/ registry/ storage/ jobs/ exports/
│   ├── api/ cli/ sdk/ synth/
├── research/trackb/                                               # isolated
├── studio/{src,public,e2e}/
├── benchmarks/{manifests,scripts,reports}/
├── tests/{unit,integration,property,security,model,fixtures,golden,perf}/
├── deployment/{docker,compose,systemd,examples}/
├── examples/ scripts/ tools/
```
Large data/checkpoints never in Git; use manifests + `strataocr data fetch` with checksums.

## 15.4 Metadata schema (SQLite, abbreviated DDL)
```sql
CREATE TABLE workspaces (id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE users (id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL REFERENCES workspaces(id),
  email TEXT NOT NULL, password_hash TEXT, role TEXT NOT NULL CHECK(role IN ('admin','operator','reviewer','readonly')),
  created_at TEXT NOT NULL, disabled INTEGER NOT NULL DEFAULT 0, UNIQUE(workspace_id,email));
CREATE TABLE api_keys (id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, user_id TEXT NOT NULL,
  prefix TEXT NOT NULL, key_hash TEXT NOT NULL, scopes TEXT NOT NULL, created_at TEXT, last_used_at TEXT,
  expires_at TEXT, revoked_at TEXT);
CREATE TABLE documents (id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, blob_sha256 TEXT NOT NULL,
  mime TEXT NOT NULL, size_bytes INTEGER NOT NULL, page_count INTEGER, original_name_redacted TEXT,
  status TEXT NOT NULL, retention_until TEXT, created_by TEXT, created_at TEXT NOT NULL, deleted_at TEXT);
CREATE TABLE pages (id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id),
  page_index INTEGER NOT NULL, width INTEGER, height INTEGER, rotation INTEGER, blob_sha256 TEXT,
  UNIQUE(document_id,page_index));
CREATE TABLE ocr_jobs (id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, document_id TEXT NOT NULL,
  profile TEXT NOT NULL, options_json TEXT NOT NULL, status TEXT NOT NULL
  CHECK(status IN ('queued','running','succeeded','partial','failed','cancelled')),
  priority INTEGER DEFAULT 0, attempts INTEGER DEFAULT 0, lease_owner TEXT, lease_expires_at TEXT,
  idempotency_key TEXT, created_at TEXT, started_at TEXT, finished_at TEXT, error_code TEXT,
  UNIQUE(workspace_id, idempotency_key));
CREATE TABLE ocr_page_results (job_id TEXT NOT NULL, page_id TEXT NOT NULL, status TEXT NOT NULL,
  result_blob_sha256 TEXT, timings_json TEXT, warnings_json TEXT, error_json TEXT, PRIMARY KEY(job_id,page_id));
CREATE TABLE models (id TEXT PRIMARY KEY, family TEXT NOT NULL, task TEXT NOT NULL, track TEXT NOT NULL);
CREATE TABLE model_versions (id TEXT PRIMARY KEY, model_id TEXT NOT NULL, version TEXT NOT NULL,
  artifact_path TEXT NOT NULL, checkpoint_sha256 TEXT NOT NULL, provenance_json TEXT NOT NULL,
  maturity TEXT NOT NULL CHECK(maturity IN ('experimental','alpha','beta','stable','deprecated')),
  is_default INTEGER DEFAULT 0, created_at TEXT, promoted_by TEXT, promoted_at TEXT, UNIQUE(model_id,version));
CREATE TABLE datasets (id TEXT PRIMARY KEY, name TEXT); 
CREATE TABLE dataset_versions (id TEXT PRIMARY KEY, dataset_id TEXT, version TEXT, manifest_sha256 TEXT,
  license_class TEXT, validation_status TEXT, validated_at TEXT);
CREATE TABLE experiments (id TEXT PRIMARY KEY, name TEXT, config_sha256 TEXT, git_commit TEXT, status TEXT,
  created_at TEXT, finished_at TEXT);
CREATE TABLE evaluation_runs (id TEXT PRIMARY KEY, model_version_id TEXT, dataset_version_id TEXT,
  report_path TEXT, metrics_json TEXT, created_at TEXT);
CREATE TABLE annotations (id TEXT PRIMARY KEY, workspace_id TEXT, page_id TEXT, version INTEGER,
  data_json TEXT, author_id TEXT, status TEXT, created_at TEXT, export_consent INTEGER DEFAULT 0);
CREATE TABLE audit_events (id TEXT PRIMARY KEY, workspace_id TEXT, actor_id TEXT, action TEXT NOT NULL,
  target_type TEXT, target_id TEXT, metadata_json TEXT, created_at TEXT NOT NULL);
```
Every query on tenant data includes `workspace_id` — enforced through a repository layer and tested (§23).

---

# 16. API (v1)

Prefix `/api/v1`. JSON UTF-8. Auth: `Authorization: Bearer <api_key>` or session cookie (Studio) with CSRF token. Envelope:
```json
{"data": {...} | null, "meta": {"request_id": "req_...", "api_version": "1"}, "error": null | {"code": "...", "message": "...", "details": {}}}
```

## 16.1 Endpoints
| Method | Path | Role | Notes |
|---|---|---|---|
| GET | /health/live | none | process alive |
| GET | /health/ready | none | DB, disk, worker heartbeat, default models loaded |
| GET | /capabilities | readonly | scripts with status (supported/experimental), formats, limits, profiles |
| GET | /models | readonly | list models + default versions |
| GET | /models/{model_id}/versions | readonly | provenance summary, maturity, metrics |
| POST | /models/{model_id}/versions/{v}/promote | admin | audit logged |
| POST | /documents | operator | multipart upload; returns document id, page count |
| GET | /documents | readonly | paginated, filters |
| GET | /documents/{id} | readonly | metadata |
| DELETE | /documents/{id} | operator | deletes blobs + results, audit |
| POST | /ocr/jobs | operator | `{document_id, profile, options, idempotency_key}` |
| GET | /ocr/jobs/{id} | readonly | status, progress, per-page status |
| POST | /ocr/jobs/{id}/cancel | operator | |
| GET | /ocr/jobs/{id}/result | readonly | full result JSON (§17) |
| POST | /ocr/preview | operator | single image ≤ 10 MP, sync, timeout 15 s |
| GET | /documents/{id}/export?format=json\|txt\|md\|csv\|html\|alto\|hocr\|pdf | readonly | |
| GET/PUT | /pages/{id}/annotation | reviewer | versioned, optimistic concurrency (If-Match) |
| POST | /annotations/export | admin | explicit export with consent + provenance |
| GET/POST/DELETE | /admin/api-keys | admin | raw key shown once |
| GET | /admin/audit | admin | |

Training endpoints: none in v1 (CLI only).

## 16.2 Error codes (stable)
`INVALID_INPUT`, `UNSUPPORTED_MEDIA_TYPE`, `FILE_TOO_LARGE`, `TOO_MANY_PAGES`, `IMAGE_TOO_LARGE`, `DECOMPRESSION_BOMB`, `MALFORMED_FILE`, `UNAUTHENTICATED`, `FORBIDDEN`, `NOT_FOUND`, `CONFLICT`, `RATE_LIMITED`, `QUEUE_FULL`, `TIMEOUT`, `MODEL_UNAVAILABLE`, `UNSUPPORTED_SCRIPT`, `INTERNAL_ERROR`. Messages safe; no stack traces or paths.

## 16.3 Rate limits and quotas
Token bucket per API key and per workspace (requests/min, pages/day); 429 with `Retry-After`.

## 16.4 OpenAPI
Generated from FastAPI, committed to `docs/api/openapi.json`; CI fails if it changes without version bump note.

---

# 17. Result contract (schema v1)

```json
{
  "schema_version": "1.0",
  "request_id": "req_01J...",
  "document_id": "doc_...",
  "job_id": "job_...",
  "pipeline": {"profile": "balanced", "strataocr_version": "1.0.0", "preprocessing_version": "pp-3"},
  "models": [{"task": "detection", "name": "strataocr-det", "version": "1.0.0", "checkpoint_sha256": "...", "track": "A"}],
  "pages": [{
    "page_id": "pg_...", "index": 0, "status": "succeeded",
    "width": 2480, "height": 3508, "dpi": 300, "rotation_applied": 0, "skew_deg": -0.4,
    "quality": {"blur": 0.12, "contrast": 0.8, "warnings": []},
    "blocks": [{
      "id": "b1", "type": "paragraph", "polygon": [[x,y],...], "order": 0, "score": 0.97,
      "lines": [{
        "id": "l1", "order": 0, "polygon": [[x,y],...], "baseline": [[x,y],[x,y]],
        "text": "नमस्ते दुनिया 2026", "text_raw": "नमस्ते दुनिया 2026",
        "script": "Deva", "script_score": 0.99, "language": "hi", "language_score": 0.81, "direction": "ltr",
        "score": 0.94, "min_token_score": 0.71, "calibrated_confidence": null,
        "low_confidence_spans": [{"start": 7, "end": 9, "score": 0.52}],
        "words": [{"text": "नमस्ते", "polygon": [...], "score": 0.96}],
        "warnings": []
      }]
    }],
    "tables": [{"id": "t1", "block_id": "b7", "n_rows": 5, "n_cols": 4, "score": 0.88,
      "cells": [{"row": 0, "col": 0, "rowspan": 1, "colspan": 2, "is_header": true, "polygon": [...], "text": "...", "line_ids": ["l20"]}],
      "warnings": []}],
    "fields": [{"name": "invoice_number", "value": "INV-0042", "normalized": "INV-0042", "validation_status": "valid",
      "score": 0.9, "source_line_ids": ["l3"], "polygon": [...]}],
    "timings_ms": {"decode": 40, "preprocess": 22, "detect": 180, "recognize": 310, "layout": 90, "tables": 60, "total": 720},
    "warnings": ["LOW_RESOLUTION"],
    "needs_review": false,
    "error": null
  }],
  "warnings": [],
  "ocr_derived_notice": "Machine-generated OCR output; may contain errors."
}
```
- Character offsets (`start`, `end`) are in **grapheme clusters** of NFC `text`; schema documents this.
- JSON Schema published at `docs/api/result.schema.json`; Pydantic models are the source of truth; contract tests validate every pipeline output.

---

# 18. CLI

```bash
strataocr version
strataocr doctor                         # env, backends, op self-tests, shaping self-test, disk, models
strataocr models list | inspect <id@ver> | verify <path> | import <bundle> | promote <id@ver>
strataocr ocr image ./sample.png --output result.json [--profile accurate] [--format md]
strataocr ocr pdf ./sample.pdf --output-dir ./results
strataocr batch ./input --output-dir ./output --workers 4 [--resume]
strataocr serve --host 127.0.0.1 --port 8765
strataocr dataset validate ./manifest.yaml [--full-checksums]
strataocr dataset stats ./manifest.yaml
strataocr dataset split-check ./manifests/*.yaml
strataocr synthetic generate --config ./configs/synthetic/smoke.yaml
strataocr train --config ./configs/recognition/smoke.yaml [--resume ckpt] [--dry-run|--smoke-test]
strataocr evaluate --config ./configs/recognition/eval.yaml [--report]
strataocr export onnx --model <id@ver> [--quantize int8]
strataocr exp list | show <run> | compare <r1> <r2>
strataocr admin create-user | create-api-key | backup | restore
```
Exit codes: 0 ok, 1 runtime error, 2 usage error, 3 validation failure, 4 partial success.

# 19. Python SDK
```python
from strataocr_sdk import Client
c = Client(base_url="http://127.0.0.1:8765", api_key="...", timeout=30)
doc = c.documents.upload("invoice.pdf")
job = c.ocr.submit(doc.id, profile="balanced", idempotency_key="inv-42")
result = c.ocr.wait(job.id, timeout=600)        # polling with backoff
print(result.pages[0].text())
```
Typed (Pydantic models shared with server schema package), sync + async clients, retries only on idempotent GETs and on POSTs carrying idempotency keys, explicit exception hierarchy (`AuthError`, `RateLimitError`, `ValidationError`, `JobFailedError`, `TimeoutError`). Also a local in-process mode: `strataocr.Pipeline.from_registry().run(image)`.

---

# 20. StrataOCR Studio

Stack: React + TypeScript + Vite + Tailwind + accessible component primitives (Radix-style), TanStack Query, canvas/SVG overlay for polygons (Konva or own SVG layer), Playwright e2e.

Screens: Overview, OCR Workspace (upload, thumbnails, image with zoomable polygon overlays, text panel synced to hover/selection, confidence heat-coloring, warnings, edit, export), Documents, Batch Jobs, Model Registry (provenance, checksums, metrics, cards, promote/rollback with confirmation), Datasets (license class, counts, splits, script distribution, validation status), Experiments (configs, curves, checkpoints, sample predictions), Evaluation (side-by-side model comparison, per-script CER, confusion explorer), Annotation (geometry, text with Unicode inspector, order, tables, review workflow), Settings (users, roles, API keys, retention, limits, diagnostics).

Rules: API-only; no filesystem paths or model loading from browser; strict CSP (no inline scripts), CORS same-origin by default, CSRF for cookie auth, text rendered as text (never `dangerouslySetInnerHTML`), proper Indic font fallbacks bundled (Noto families, OFL) so recognized text displays correctly, keyboard navigation and WCAG 2.2 AA target, i18n-ready UI strings.

---

# 21. Exports
| Format | Content | Notes |
|---|---|---|
| JSON | full result | canonical |
| TXT | text in reading order, page breaks `\f` | |
| Markdown | headings, paragraphs, lists, tables as GFM | ambiguous tables → plain lines |
| CSV | one file per table (zip for many) | UTF-8 with BOM option for Excel |
| HTML | semantic HTML with tables | escaped |
| ALTO XML | v4 | geometry per line/word |
| hOCR | standard classes | |
| Searchable PDF | §14.5 | |

---

# 22. Security, privacy, operations

## 22.1 Threat model (STRIDE summary; full in `docs/security/threat-model.md`)
| Threat | Vector | Control |
|---|---|---|
| Malicious file RCE | crafted PDF/TIFF exploiting parser | sandbox subprocess, rlimits, no network, seccomp, updated pdfium/Pillow, fuzzing |
| DoS | huge images, bombs, queue floods | size/pixel/page limits, timeouts, bounded queue, rate limits |
| Path traversal | filenames, export paths | generated IDs only, no user paths |
| Cross-tenant leakage | missing workspace filter | repository layer, isolation tests |
| Credential theft | API keys in logs/DB | hashed keys (argon2id/sha256+pepper), prefix display, redaction |
| Unsafe deserialization | pickle checkpoints | safetensors only for import |
| Supply chain | dependency compromise | lockfile with hashes, pip-audit/osv-scanner, SBOM (CycloneDX), pinned base images |
| Sensitive data in logs | OCR text | content redacted by default |
| Malicious annotation import | XSS via text | strict escaping, schema validation |
| Model tampering | swapped weights | SHA256SUMS + optional signing (sigstore/minisign) |

## 22.2 Controls
Localhost bind default; explicit `--allow-public` flag + warning for 0.0.0.0; TLS via reverse proxy docs; roles admin/operator/reviewer/readonly; workspace scoping; rate limits; timeouts, cancellation, quotas; safe artifact loading; dependency pinning and scanning; redacted structured JSON logs; retention policies with scheduled purge; no telemetry; no runtime network calls (test: run integration suite with network namespace disabled); training/inference privilege separation.

## 22.3 Privacy
- No content leaves host; no external calls.
- Retention default: documents and results kept 30 days (configurable, 0 = delete after result fetch).
- Deletion is hard delete of blobs + rows + derived artifacts; audit event kept without content.
- PII-aware features (KIE) document what is extracted; redaction export option (mask fields in PDF/image).
- DPDP Act (India) / GDPR considerations documented for operators in `docs/operations/privacy.md` (not legal advice).

## 22.4 Observability
- Structured logs (JSON): request_id, job_id, stage, timings, codes — no text.
- Prometheus-format `/metrics` (opt-in, localhost): request counts, latency histograms per stage, queue depth, worker heartbeats, model load status, error codes, pages processed.
- Health endpoints; `strataocr doctor`.
- Optional OpenTelemetry tracing to self-hosted collector, off by default.

## 22.5 Deployment
- Local: `pipx install strataocr` / `uv tool install`; models via `strataocr models import`.
- Docker: multi-stage, slim base pinned by digest, non-root UID, read-only root FS, explicit volumes (`/data`, `/models`), healthchecks, resource limits, no privileged, no Docker socket; CPU and CUDA images; arm64 + amd64.
- Compose: api + worker(s) + studio (static) ; optional reverse proxy example (Caddy/nginx).
- systemd units for bare-metal.
- Offline bundle: wheels + models + images tarball with checksums; `strataocr doctor --offline`.
- Backup/restore: `strataocr admin backup` (SQLite online backup API + blob manifest) and restore with verification; tested in CI.
- Upgrades: Alembic migrations, backup-before-migrate, rollback docs.

## 22.6 Free-first policy
No mandatory paid SaaS, cloud, API, tracker, storage. Users still pay electricity/hardware/hosting. A 24 GB laptop suffices for development and small models, not for competitive large multilingual training; configs scale without making larger hardware mandatory.

## 22.7 Licensing of the project
- Code: Apache-2.0 recommended (patent grant, permissive). ADR required.
- Weights: license per model reflecting data constraints (§10.4); model card states it.
- Dependency license policy: allow MIT/BSD/Apache/MPL/ISC/OFL(fonts)/PSF; review LGPL; **no GPL/AGPL in core runtime** unless ADR approves. `pip-licenses`/`licensecheck` in CI.

---

# 23. Testing strategy

## 23.1 Pyramid and tooling
pytest, hypothesis (property), pytest-xdist, coverage (≥ 85% for `core`, `recognition`, `detection` postprocess, `registry`), mypy --strict on `strataocr/core` and schemas, ruff (lint+format), Playwright (Studio), Vitest (Studio units), atheris or hypothesis-based fuzzing for parsers, locust/k6 for load.

## 23.2 Test catalogue
| Area | Tests |
|---|---|
| Unicode | NFC policy, nukta composition exclusions, ZWJ/ZWNJ preserved, aksara segmentation property tests per script, round-trip tokenizer, invalid-sequence validator, digit preservation |
| Geometry | transform chain inverse exactness (≤ 0.5 px), polygon orientation, clipping, IoU vs brute force, Hungarian matching |
| Preprocessing | deterministic outputs (golden hashes), deskew accuracy on synthetic rotated pages, orientation |
| Tokenizer/decoder | CTC greedy collapse rules, beam search vs brute force on tiny vocab, LM fusion off ⇒ identical to beam |
| Models | forward shapes for all sizes, gradient flows to all params, tiny-dataset overfit (CER → 0 on 32 samples within N steps), deterministic smoke training (two runs same seed ⇒ same loss within tol on CPU), save/load equivalence, resume continuity, NaN guard, backend matrix (CPU always; MPS/CUDA when available, skipped with reason) |
| Training | config validation rejects unknown keys, dataset validator fail-closed cases (each license class, missing evidence, split leakage, non-NFC labels) |
| Registry | rejects missing/contradictory provenance, pretrained flag true in Track A, broken parent chain, checksum mismatch, pickle file |
| No-pretrained guard | static scan of Track A code paths for pretrained downloads; runtime: models constructed with network disabled |
| Pipeline | image/PDF E2E with tiny real model, mixed scripts, page failure isolation, timeouts |
| API | auth, roles, workspace isolation (user A cannot read B's doc/job/result/export via any endpoint — parametrized over all routes), idempotency, rate limit, error envelope, no stack traces |
| Security | decompression bombs, malformed PDFs/TIFFs corpus, huge dimensions, path traversal attempts, oversized metadata, XSS strings in text rendering, untrusted artifacts |
| Exports | schema validity, searchable PDF text extraction round-trip for each script, CSV encoding |
| Jobs | crash recovery (kill worker mid-job ⇒ requeue), cancellation, queue full |
| Backup | backup → wipe → restore → checksums equal |
| Golden | frozen fixtures per script; output diffs reviewed when models change |
| Perf | latency/throughput benchmarks, tracked over time, not hard-failing except large regressions |

## 23.3 CI pipeline (self-hostable; GitHub Actions free tier or Forgejo/Woodpecker)
1. lint/format/typecheck
2. unit + property
3. security tests + dependency audit + license check
4. model smoke (CPU, tiny)
5. integration (API + worker, tiny models)
6. Studio unit + e2e (headless)
7. docs check (links, ADR format, traceability completeness)
8. build Docker images, SBOM
9. nightly: longer training smoke, fuzzing, regression-set evaluation, perf

## 23.4 Release gates
**Model stable** requires: provenance valid; all data licenses verified; held-out metrics with CIs per claimed script; Unicode tests pass; robustness report (degradation categories); inference contract tests; model card complete; artifact checksums/signature; no regression on regression set.
**Product production-ready** requires: install on clean Linux/macOS; auth + isolation tests; resource limits verified; crash recovery; backup/restore; performance profiles documented; security review (internal checklist + external if possible); docs complete; known limitations published.

---

# 24. Model maturity levels
| Level | Meaning | Requirements |
|---|---|---|
| experimental | runs | smoke tests |
| alpha | measured | eval report on val + internal test |
| beta | usable | held-out test report, robustness report, model card |
| stable | default-eligible | all §23.4 gates |
| deprecated | replaced | migration note |
Capabilities endpoint reports per-script maturity; UI shows badges.

---

# 25. Phased roadmap

Durations are rough estimates for one strong full-time engineer with Claude Code assistance; adjust after Phase 3.

| Phase | Deliverables | Exit criteria | Est. |
|---|---|---|---|
| 0 Foundation | repo, tooling, CLAUDE.md, status docs, ADR-001..014, threat model, license policy, traceability, CI skeleton | `make all-checks` green on clean clone | 1 wk |
| 1 Data foundation | manifest schema, validator, checksums, dedup (pHash/MinHash), split checks, license classes, data cards | every fail-closed case has a passing test | 1–2 wk |
| 2 Unicode + tokenizer | UCD-generated script tables, aksara segmenter, hybrid tokenizer, metrics (code point/grapheme/aksara CER) | property tests pass for 10 scripts; round-trip 100% on corpus | 1–2 wk |
| 3 Recognition from scratch (vertical slice) | StrataSynth-lite (lines, HarfBuzz shaping), StrataRec v1 tiny/small, CTC, trainer, eval, checkpoints, provenance, CLI, inference | tiny overfit, reload, inference, smoke-train via one command; first real dev CER numbers on Latin + Devanagari | 2–3 wk |
| 4 Detection from scratch | page synth, StrataDet v1, training, postprocess, metrics, visualization | F1 on synthetic val ≥ 0.9; real val reported | 3 wk |
| 5 E2E image OCR | preprocessing, orientation, deskew, crop/rectify, script ID, rule reading order, result schema, `strataocr ocr image` | one command returns real model output validated against schema | 2 wk |
| 6 PDF/batch/service | sandboxed rasterization, SQLite queue, workers, API v1, exports, searchable PDF | multipage, cancel, crash-recovery, export tests pass | 3 wk |
| 7 Real data + Indic expansion | print-scan farm, annotation MVP, real val/test sets, all 9 scripts, per-script reports, LM fusion | each claimed script has held-out report; M2 alpha targets | 6–10 wk |
| 8 Layout/tables/KIE | layout model, learned reading order, table split-merge, KIE rules engine | held-out layout/table metrics reported | 6 wk |
| 9 Studio + auth | Studio screens, roles, API keys, annotation workflow, SDK | critical journeys + isolation e2e pass | 4–6 wk |
| 10 Optimization | ONNX, INT8, batching, profiles, perf reports | NFR-PERF targets measured | 2–3 wk |
| 11 Hardening | Docker, offline bundle, backup/restore, security review, docs | release-candidate gates pass → v1.0 | 3 wk |
| 12 Accuracy iteration | hybrid CTC-attention, larger models (T1/T2), handwriting, calibration, more data | each improvement backed by EXP records; M3→M4 targets | ongoing |

**Do not begin with a dashboard.** First verified vertical slice = Phase 3.

---

# 26. ADRs (create in `docs/decisions/`)
1. Monorepo and package boundaries
2. PyTorch and CPU/MPS/CUDA backend policy
3. Model provenance and scratch-training definition
4. Unicode normalization and grapheme/aksara evaluation
5. Recognition baseline: Conv-Transformer encoder + CTC; hybrid tokenizer
6. Detection baseline and geometry convention
7. Dataset manifest, license classes and enforcement
8. Synthetic data architecture and HarfBuzz shaping
9. SQLite metadata, durable queue and blob storage
10. API versioning and result schema versioning
11. Worker isolation, sandboxing and resource limits
12. Checkpoint/artifact format (safetensors) and trust
13. Studio API boundary
14. Model maturity and benchmark policy
15. Project code license and dependency license policy
16. Multi-script single model vs specialist routing
17. Export formats and searchable PDF implementation
18. Track B isolation

Template in Appendix A. Status: proposed → accepted → superseded.

---

# 27. Claude Code master implementation prompt

> Place this file at the repo root as `StrataOCR_Master_Engineering_Specification.md`, then paste the prompt below into Claude Code.

---

## Mission
You are the principal engineer and ML implementation agent for StrataOCR. Build the system in `StrataOCR_Master_Engineering_Specification.md` as a real, tested, independently developed OCR system. Primary detector and recognizer use architectures implemented in this repository with weights trained from random initialization. Never turn the project into a wrapper around an existing OCR engine.

## First actions
1. Inspect repo, Git status, existing code, hardware, OS, Python, PyTorch, MPS/CUDA availability, disk, Node, Docker. Record in `IMPLEMENTATION_STATUS.md` → Environment.
2. Read the entire specification. Treat MUST items as release-blocking.
3. Preserve existing user work; never overwrite without inspection.
4. Create/update `CLAUDE.md`, `IMPLEMENTATION_STATUS.md`, `TASKS.md` (seed from §28), `NEXT_SESSION.md`, `REQUIREMENTS_TRACEABILITY.md` (seed from §2).
5. Create architecture overview, research plan, data governance policy, threat model, ADR-001..018 (status: proposed/accepted).
6. Record machine-specific limitations honestly (e.g. CTC on MPS fallback).

## Mandatory first vertical slice (Phases 0–3)
1. Tooling: pyproject, lockfile, ruff, mypy, pytest, pre-commit, Makefile targets (below), CI workflow.
2. `strataocr.core`: config loading, hashing, errors, logging (redacting), geometry basics, Unicode utilities (NFC, grapheme, aksara segmenter generated from pinned UCD).
3. Dataset manifest schema + fail-closed validator + tests for every failure mode.
4. StrataSynth-lite: deterministic line renderer with HarfBuzz shaping self-test, licensed fonts inventory (start with Noto Sans + Noto Sans Devanagari under OFL; record license evidence), licensed/own text corpus (start with self-written and public-domain text), degradations (basic set), shards + manifest.
5. Hybrid Unicode tokenizer with round-trip tests.
6. StrataRec v1 (tiny/small) with random init; CTC loss; greedy + beam decoder.
7. Trainer: seeds, bucketing, AdamW + warmup-cosine, clipping, EMA, NaN guard, atomic checkpoints, resume, SIGINT handling, `--dry-run`, `--smoke-test`, local experiment store.
8. Evaluator: CER (code point, grapheme, aksara), WER, exact-line; report JSON + MD.
9. Artifact export: safetensors bundle + provenance.json + SHA256SUMS + model card stub; registry validation.
10. Inference: `strataocr ocr line ./sample.png` returns schema-valid output.
11. Tests: forward shapes, gradient flow, tiny overfit, determinism, Unicode, tokenizer round-trip, checkpoint round-trip, resume, provenance rejection cases, output schema, no-pretrained static scan.
12. Docs: architecture, training guide, limitations, exact commands.

Do not stop after planning, scaffolding or mocks. The slice must run end to end on CPU.

## Execution rules
- Small, dependency-ordered milestones; vertical slices; one coherent architecture.
- Subagents may do bounded research/review; you own integration.
- Never fake results or placeholder metrics. Never claim training happened unless a job ran; quote the run ID.
- Never claim a dataset is licensed unless verified with evidence stored in `datasets/licenses/`.
- Never use external OCR inference in the default pipeline; never use pretrained weights in Track A (`weights=None`, no hub downloads).
- No paid APIs, cloud dependencies, telemetry or hosted services.
- Don't log document contents by default.
- No distributed features before single-node correctness.
- Record decisions in ADRs; experiments in `docs/research/experiments/`.
- Ask the user only for license decisions, destructive operations, major scope changes, or safety-critical ambiguity.

## Model provenance
Every artifact records fields in §11.8. Track A requires `initialization_method: random`, `pretrained_weights_used: false`, and a parent chain ending in random init. Registry rejects missing/contradictory provenance. External/fine-tuned models live only in `research/trackb/` with distinct names.

## Mandatory make targets
```bash
make install            make format            make lint
make typecheck          make test              make test-unit
make test-integration   make test-security     make test-property
make dataset-validate   make synth-smoke       make model-smoke
make train-recognition-smoke                   make evaluate-recognition
make train-detection-smoke                     make evaluate-detection
make ocr-smoke          make serve             make studio-dev
make docs-check         make audit             make sbom
make docker-build       make all-checks
```
If a target can't run on this machine, explain why and give an exact alternative. Never silently skip.

## Session start
1. Read `CLAUDE.md`, status, tasks, next-session notes. 2. `git status`. 3. Run baseline tests. 4. Pick the next dependency-ready task from `TASKS.md`.

## Session end
1. Run relevant tests; report exact commands and results. 2. Update status, tasks, traceability, docs. 3. Record limitations/risks. 4. Write next three actions in `NEXT_SESSION.md`. 5. Summarize changed files and evidence. 6. Never claim production readiness prematurely.

## Definition of first successful delivery
A fresh developer can clone, install free dependencies, generate a permitted tiny dataset, validate it, scratch-train the recognizer, save/reload a checkpoint, run inference, compute CER, inspect provenance and run tests — all via documented commands.

Begin by inspecting the repository and environment, then implement Phase 0 and the first vertical slice. Continue until a real, tested milestone is complete.

---

# 28. Task backlog (seed for TASKS.md)

Format: `ID | Task | Depends | Done when`.

## Phase 0 — Foundation
| ID | Task | Dep | Done when |
|---|---|---|---|
| T0.01 | Init repo, license (Apache-2.0 per ADR-015), README skeleton | — | files exist |
| T0.02 | pyproject + lockfile + package skeletons per §15.3 | T0.01 | `pip install -e .` works |
| T0.03 | ruff, mypy, pytest, pre-commit configs | T0.02 | `make lint typecheck test` run |
| T0.04 | Makefile with all §27 targets (stubs print "not yet implemented" and exit 1) | T0.03 | targets exist, none silently pass |
| T0.05 | CI workflow (lint, unit, audit) | T0.04 | green on main |
| T0.06 | CLAUDE.md, IMPLEMENTATION_STATUS, TASKS, NEXT_SESSION, TRACEABILITY | T0.01 | committed |
| T0.07 | ADR-001..018 drafts | T0.06 | each has all template sections |
| T0.08 | Threat model v0, data governance policy v0 | T0.06 | docs exist |
| T0.09 | import-linter contracts for package boundaries | T0.02 | CI enforces |
| T0.10 | `strataocr doctor` (env, backends) | T0.02 | prints honest report |

## Phase 1 — Data foundation
| ID | Task | Dep | Done when |
|---|---|---|---|
| T1.01 | Pydantic manifest schema v1 + JSON Schema export | T0.02 | schema tests |
| T1.02 | License class policy engine | T1.01 | table §10.4 tested |
| T1.03 | Checksum utilities (streaming SHA-256, SHA256SUMS) | T0.02 | tests |
| T1.04 | Validator CLI with all checks §10.5 | T1.01–3 | fail-closed tests per rule |
| T1.05 | Split leakage: group keys, pHash, MinHash | T1.04 | leakage fixtures detected |
| T1.06 | Data card generator | T1.04 | card from fixture manifest |
| T1.07 | License evidence store layout | T1.02 | doc + validator check |

## Phase 2 — Unicode + tokenizer
| ID | Task | Dep | Done when |
|---|---|---|---|
| T2.01 | Pin UCD version; generator for script tables from IndicSyllabicCategory | T0.02 | tables generated, committed with hash |
| T2.02 | NFC policy + nukta/composition-exclusion tests | T2.01 | tests |
| T2.03 | Aksara segmenter (10 scripts) | T2.01 | property tests |
| T2.04 | Orthographic validator (invalid sequences) | T2.03 | tests |
| T2.05 | Hybrid tokenizer build from corpus (coverage target) | T2.03 | round-trip 100% |
| T2.06 | Metrics: Levenshtein w/ backtrace, CER×3, WER, exact | T2.03 | brute-force equivalence |
| T2.07 | Unicode inspector utility (debug CLI) | T2.03 | `strataocr unicode inspect "..."` |

## Phase 3 — Recognition vertical slice
| ID | Task | Dep | Done when |
|---|---|---|---|
| T3.01 | Font inventory + license evidence (Noto OFL subset) | T1.07 | inventory file validated |
| T3.02 | Text corpus v0 (own + public domain), manifest | T1.04 | validated |
| T3.03 | HarfBuzz shaping self-test | T0.02 | fails without raqm/uharfbuzz |
| T3.04 | Line renderer + tight boxes | T3.03 | golden images for fixed seeds |
| T3.05 | Degradation module v0 | T3.04 | determinism test |
| T3.06 | Shard writer/reader + manifest emission | T3.05 | validator passes on output |
| T3.07 | `strataocr synthetic generate` smoke config | T3.06 | 2k lines in < 2 min on laptop |
| T3.08 | Dataset/dataloader with width bucketing | T3.06 | unit tests |
| T3.09 | StrataRec v1 model (tiny/small) | T0.02 | shape + grad tests |
| T3.10 | CTC loss wrapper with length checks, MPS fallback | T3.09 | tests |
| T3.11 | Greedy + prefix beam decoder | T2.05 | brute-force test |
| T3.12 | Trainer core (§11.4) | T3.08–11 | smoke run completes |
| T3.13 | Checkpointing atomic + resume | T3.12 | resume continuity test |
| T3.14 | Experiment store SQLite/JSONL | T3.12 | `exp list` shows run |
| T3.15 | Evaluator + report | T2.06, T3.12 | report JSON/MD |
| T3.16 | Artifact bundle + provenance + registry validation | T3.13 | rejection tests |
| T3.17 | Line inference CLI | T3.16 | schema-valid output |
| T3.18 | Tiny overfit test | T3.12 | CER 0 on 32 samples |
| T3.19 | No-pretrained static + runtime guard | T3.09 | CI test |
| T3.20 | Docs: training guide, limitations | T3.17 | docs-check passes |
| T3.21 | First dev runs: Latin small, Devanagari small; EXP records | T3.17 | real numbers in report with run IDs |

## Phase 4 — Detection
| ID | Task | Dep | Done when |
|---|---|---|---|
| T4.01 | Page composer (templates: book, letter, multi-column, form) | T3.06 | page labels valid |
| T4.02 | Geometry module complete (transforms, polygons, IoU, matching) | T0.02 | property tests |
| T4.03 | Target generation (shrink via Vatti clipping, threshold band) | T4.02 | visual + unit tests |
| T4.04 | StrataNet-D backbone + neck + DB heads | T0.02 | shape/grad tests |
| T4.05 | Losses (BCE-OHEM, Dice, L1) | T4.04 | unit tests |
| T4.06 | Postprocess (components, unclip, simplify, inverse map) | T4.02 | golden tests |
| T4.07 | Detection trainer + eval (P/R/F1) | T4.05–6 | smoke run |
| T4.08 | Visualization tool (overlay PNG) | T4.06 | CLI |
| T4.09 | Detection artifact + registry | T3.16 | tests |

## Phase 5 — End-to-end image
| T5.01 | Decoder + limits + transform chain | T4.02 | tests |
| T5.02 | Quality checks | T5.01 | warnings tests |
| T5.03 | Orientation classifier (train on synth) | T4.01 | acc report |
| T5.04 | Deskew | T5.01 | ±0.3° on synth |
| T5.05 | Crop/rectify (homography, TPS) | T4.02 | tests |
| T5.06 | Script ID classifier | T3.06 | acc report |
| T5.07 | XY-cut reading order | T4.06 | fixtures |
| T5.08 | Result schema v1 (Pydantic + JSON Schema) | T0.02 | contract tests |
| T5.09 | Pipeline orchestrator with stage results/timings | all above | E2E test |
| T5.10 | `strataocr ocr image` | T5.09 | real output |

## Phase 6 — Service
| T6.01 | Sandbox subprocess runner (rlimits, no network) | T5.01 | security tests |
| T6.02 | PDF rasterization (pypdfium2) | T6.01 | malformed corpus tests |
| T6.03 | Storage interfaces + SQLite + migrations | T0.02 | tests |
| T6.04 | Durable queue with leases | T6.03 | crash test |
| T6.05 | Worker process | T6.04, T5.09 | E2E |
| T6.06 | FastAPI app, envelope, errors, auth (API keys) | T6.03 | API tests |
| T6.07 | Endpoints §16.1 (non-admin) | T6.06 | contract tests |
| T6.08 | Workspace isolation test suite | T6.07 | all routes parametrized |
| T6.09 | Exports JSON/TXT/MD/CSV/HTML | T5.08 | tests |
| T6.10 | Searchable PDF with ToUnicode | T6.09 | Indic copy test |
| T6.11 | Batch CLI with resume | T6.05 | tests |

## Phase 7+ (summarized; expand into TASKS.md when reached)
T7.x print-scan farm SOP, annotation MVP, real test sets per script, all-script tokenizer, multi-script training, LM training + fusion, per-script reports, specialist routing decision.
T8.x layout model, learned order, table split-merge, TEDS evaluator, KIE schema engine + validators.
T9.x Studio screens, sessions + CSRF, roles, annotation workflow, SDK sync/async, Playwright journeys.
T10.x ONNX export + equivalence, INT8, profiles, perf harness.
T11.x Docker images, compose, offline bundle, backup/restore, SBOM, signing, security review, docs site.
T12.x hybrid CTC-attention, large models, handwriting, calibration, DDP.

---

# 29. Risk register
| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R1 | Insufficient real Indic data → synthetic-only models fail on real scans | High | High | print-scan farm from Phase 3; partnerships; measure domain gap early |
| R2 | Incorrect shaping in synthetic data poisons models | Med | High | HarfBuzz self-test; visual QA sampling; native-reader review |
| R3 | License contamination (NC data in commercial weights) | Med | High | license classes enforced in validator + registry |
| R4 | Compute insufficient for target accuracy | High | Med | efficient architectures, T1 rental/academic grants, distillation, specialist models |
| R5 | MPS op gaps / nondeterminism | Med | Low | CPU fallback, documented tolerances |
| R6 | Scope creep into dashboard before models | Med | High | phase gates; §25 order |
| R7 | Overclaiming accuracy | Med | High | benchmark policy, CI checks on README claims (manual review gate) |
| R8 | Parser vulnerabilities | Med | High | sandbox, fuzzing, updates |
| R9 | Long-tail aksaras unrecognized | High | Med | hybrid tokenizer fallback, rare-token oversampling |
| R10 | Annotation quality inconsistency | Med | Med | guidelines per script, double annotation, IAA metrics |
| R11 | Single maintainer bus factor | High | Med | docs, ADRs, CLAUDE.md, reproducible commands |
| R12 | Attention decoder hallucination | Med | Med | CTC agreement check, abstention |

---

# 30. Final acceptance checklist (v1.0)
- [ ] Core detector and recognizer implemented in-repo; Track A provenance verifiable end to end.
- [ ] No external OCR engine or pretrained weights in default pipeline (static + runtime tests).
- [ ] All training datasets have verified license evidence; weights license constraints computed.
- [ ] Synthetic generator deterministic, HarfBuzz-shaped, correctly labelled.
- [ ] Unicode/Indic test suites pass for all 10 scripts.
- [ ] Per-script held-out CER/WER reports with CIs; maturity levels published.
- [ ] Detection/layout/table metrics with documented protocols.
- [ ] Checkpoint integrity, safe loading, signature verification tested.
- [ ] Input limits, sandboxing, worker isolation enforced and tested.
- [ ] API auth, roles, workspace isolation pass.
- [ ] Studio uses API only; CSP/CSRF verified.
- [ ] Offline install and Docker deployment verified on clean machines.
- [ ] Backup/restore tested.
- [ ] Model and dataset cards complete.
- [ ] Known limitations published.
- [ ] No unsupported accuracy or performance claims anywhere (README, docs, UI).

**Guiding rule:** Build a real model first, prove it with reproducible experiments, then build the complete product around it.

---

# Appendices

## Appendix A — ADR template
```markdown
# ADR-NNN: <Title>
- Status: proposed | accepted | superseded by ADR-XXX
- Date: YYYY-MM-DD
- Deciders: <names>
- Related requirements: REQ-..., NFR-...

## Context
<forces, constraints, facts>

## Alternatives considered
1. <Option A> — pros / cons
2. <Option B> — pros / cons
3. <Option C> — pros / cons

## Decision
<what we chose>

## Rationale
<why, with evidence/experiments EXP-NNNN>

## Consequences
<positive, negative, follow-ups>

## Risks
<what could go wrong, how detected>

## Review trigger
<what evidence would make us revisit>
```

## Appendix B — Experiment record template
```markdown
# EXP-NNNN: <short title>
- Date / author:
- Hypothesis:
- Baseline run(s): <run_id>, checkpoint sha256
- Change (config diff):
- Datasets (id@version, manifest sha256):
- Hardware/backend:
- Seeds:
- Results (val; mean ± std over seeds):
  | metric | baseline | candidate | Δ rel |
- Error analysis notes:
- Decision: adopt | reject | inconclusive → next step
```

## Appendix C — Page annotation schema (JSON, v1)
```json
{
  "schema_version": 1,
  "page": {"image": "rel/path.png", "sha256": "...", "width": 2480, "height": 3508, "dpi": 300},
  "regions": [{
    "id": "r1", "class": "paragraph", "polygon": [[0,0],[10,0],[10,10],[0,10]], "order": 0,
    "lines": [{"id": "l1", "polygon": [[...]], "baseline": [[...]], "text": "...",
      "script": "Deva", "lang": "hi", "order": 0, "legibility": "clear|partial|illegible",
      "words": [{"polygon": [[...]], "text": "..."}]}]
  }],
  "tables": [{"id": "t1", "region_id": "r5", "cells": [{"row": 0, "col": 0, "rowspan": 1, "colspan": 1,
    "polygon": [[...]], "is_header": true, "line_ids": ["l9"]}]}],
  "fields": [{"name": "invoice_date", "value": "2026-11-30", "line_ids": ["l3"]}],
  "dont_care": [{"polygon": [[...]], "reason": "illegible|non-text|redacted"}],
  "annotators": [{"id": "a1", "role": "annotator"}, {"id": "a2", "role": "reviewer"}],
  "provenance": {"dataset_id": "...", "source_group": "...", "consent": "..."}
}
```

## Appendix D — Recognition smoke config
```yaml
experiment:
  name: strataocr-recognition-smoke
  seed: 42
  output_dir: ./artifacts/experiments/recognition-smoke
  profile: smoke
model:
  family: strataocr-recognition-ctc
  architecture_version: 0.1.0
  size: tiny
  initialization: random
  pretrained_weights: false
  input_channels: 1
  input_height: 32
  max_width: 512
  encoder_channels: [32, 64, 128, 192]
  global_mixer_layers: 2
  sequence: {type: transformer, layers: 2, d_model: 192, heads: 4}
  dropout: 0.1
tokenizer:
  type: hybrid_aksara
  vocabulary: ./configs/recognition/vocab-smoke.json
  normalization: NFC
data:
  train_manifest: ./datasets/manifests/synth-smoke-train.yaml
  validation_manifest: ./datasets/manifests/synth-smoke-val.yaml
  workers: 0
  batch_size: 16
  max_samples: 2000
  bucket_widths: [128, 256, 384, 512]
  script_sampling_temperature: 0.5
augmentation:
  profile: light
training:
  steps: 300
  optimizer: adamw
  learning_rate: 0.001
  betas: [0.9, 0.98]
  weight_decay: 0.0001
  warmup_steps: 20
  schedule: cosine
  min_lr_ratio: 0.05
  gradient_clip_norm: 5.0
  grad_accum_steps: 1
  ema_decay: null
  checkpoint_interval_steps: 100
  keep_last: 2
  eval_interval_steps: 100
  device: auto
  mixed_precision: false
  deterministic: true
  max_consecutive_nonfinite: 10
evaluation:
  metrics: [cer_codepoint, cer_grapheme, cer_aksara, wer, exact_line_accuracy]
  normalize_unicode: NFC
  decoding: {type: greedy}
```

## Appendix E — Detection dev config
```yaml
experiment: {name: strataocr-det-dev, seed: 7, output_dir: ./artifacts/experiments/det-dev, profile: dev}
model:
  family: strataocr-detection-db
  architecture_version: 0.1.0
  size: small
  initialization: random
  pretrained_weights: false
  backbone: {channels: [64,128,256,512], depths: [2,2,4,2], act: silu}
  neck: {type: fpn_pan, channels: 256}
  heads: {probability: true, threshold: true, direction: false}
  db_k: 50
  shrink_ratio: 0.4
loss: {prob: bce_ohem, ohem_ratio: 3.0, binary: dice, binary_weight: 1.0, thresh: l1, thresh_weight: 10.0}
data:
  train_manifest: ./datasets/manifests/synth-pages-train.yaml
  validation_manifest: ./datasets/manifests/synth-pages-val.yaml
  crop_size: 640
  scale_range: [0.5, 3.0]
  rotation_deg: 10
  batch_size: 16
  workers: 4
training:
  steps: 60000
  optimizer: adamw
  learning_rate: 0.001
  weight_decay: 0.0001
  warmup_steps: 1000
  schedule: cosine
  device: auto
postprocess: {prob_threshold: 0.3, box_score_threshold: 0.6, unclip_ratio: 1.5, max_candidates: 3000, polygon: true}
evaluation: {iou_thresholds: [0.5, 0.7], matching: hungarian}
```

## Appendix F — Dataset card template
```markdown
# Dataset card: <name> v<version>
- ID / manifest sha256:
- Tasks / scripts / languages:
- Origin and collection process:
- License class + SPDX + evidence:
- Commercial use / redistribution / derivatives / weights:
- Privacy and consent:
- Size and statistics (generated): lines, pages, script distribution, length histogram, resolution histogram, fonts
- Split policy and group keys:
- Annotation guidelines link + IAA:
- Known biases and limitations:
- Intended uses / out-of-scope uses:
- Maintenance and contact:
```

## Appendix G — Model card template
```markdown
# Model card: <family> v<version>
- Track: A (scratch-trained) | B (research)
- Initialization: random | Pretrained weights used: false
- Architecture version / params / input spec:
- Training data (id@version, license class) and weights license constraints:
- Training procedure summary (steps, hardware, run ID):
- Evaluation (held-out, per script, with 95% CI) — link to benchmark report:
- Robustness by degradation category:
- Intended use:
- Out-of-scope / known failure modes:
- Unicode/normalization behaviour:
- Confidence: raw | calibrated (report link)
- Maturity level:
- Checksums / signature:
- Ethical and privacy considerations:
```

## Appendix H — CLAUDE.md template
```markdown
# CLAUDE.md — StrataOCR agent guide
## Source of truth
StrataOCR_Master_Engineering_Specification.md (MUST items are release-blocking).
## Commands
make install | make all-checks | make test-unit | make train-recognition-smoke | make ocr-smoke
## Hard rules
- No pretrained weights in Track A; no external OCR engine in default pipeline.
- No fabricated metrics; quote run IDs.
- No unverified data; licenses need evidence files.
- No document content in logs.
- Atomic checkpoints; safetensors for artifacts.
## Code conventions
Python 3.11+, ruff, mypy strict in core, pydantic configs, no global state, typed public APIs.
Geometry: page pixels, top-left origin, clockwise polygons.
Unicode: NFC labels; grapheme offsets in API.
## Session protocol
Start: read status/tasks/next-session, git status, baseline tests.
End: run tests, update docs, next three actions.
```

## Appendix I — Annotation guidelines outline (per script)
1. Line segmentation rules (what is one line; superscripts; drop caps).
2. Polygon tightness (include ascenders/descenders, matras above headline, sub-joined forms below).
3. Transcription: exact characters as printed; no spelling correction; keep original orthography (e.g. old Malayalam), keep native vs ASCII digits as printed.
4. Illegible text: mark `legibility: illegible`, use `dont_care` polygons; never guess.
5. Ambiguous glyphs: transcribe best reading + flag.
6. ZWJ/ZWNJ: include when the printed form requires the specific variant.
7. Punctuation and spacing conventions (danda । U+0964, double danda ॥ U+0965).
8. Mixed scripts: annotate script per line; per-word optional.
9. Tables: cell boundaries follow visual grid; spanning cells explicit.
10. Review: reviewer checks 100% of lines in first batch per annotator, then 10% sampling; adjudicate disagreements.

## Appendix J — Data contribution agreement checklist (not legal advice)
- Contributor has rights to images and text.
- Consent from data subjects where personal data is present; or data is anonymized/redacted.
- Permitted uses: training, evaluation, redistribution (yes/no), commercial weights (yes/no).
- Attribution requirements.
- Retention and deletion obligations.
- Jurisdiction and applicable data-protection law (e.g. India DPDP Act 2023).
- Signed by authorized party; stored as license evidence with SHA-256.

## Appendix K — Indic Unicode quick reference
| Script | Block | Virama | Nukta | Headline | Notable |
|---|---|---|---|---|---|
| Devanagari | U+0900–097F | U+094D | U+093C | yes | reph र्, eyelash ra, Vedic marks U+1CD0– |
| Bengali | U+0980–09FF | U+09CD | U+09BC | yes | khanda ta U+09CE, ya-phala, ৰ U+09F0 |
| Gurmukhi | U+0A00–0A7F | U+0A4D | U+0A3C | yes | addak U+0A71, tippi U+0A70 |
| Gujarati | U+0A80–0AFF | U+0ACD | U+0ABC | no | |
| Odia | U+0B00–0B7F | U+0B4D | U+0B3C | no | |
| Tamil | U+0B80–0BFF | U+0BCD | — | no | two-part vowels, few conjuncts |
| Telugu | U+0C00–0C7F | U+0C4D | U+0C3C | no | deep stacking |
| Kannada | U+0C80–0CFF | U+0CCD | U+0CBC | no | deep stacking |
| Malayalam | U+0D00–0D7F | U+0D4D | — | no | chillu U+0D7A–0D7F; old/reformed orthography |
| Common | ZWNJ U+200C, ZWJ U+200D, danda U+0964, double danda U+0965, ₹ U+20B9, dotted circle U+25CC (render only, never a label) |
Generate all tables programmatically from the pinned UCD; this table is orientation only.

## Appendix L — Makefile skeleton
```makefile
.PHONY: install format lint typecheck test test-unit test-integration test-security test-property \
        dataset-validate synth-smoke model-smoke train-recognition-smoke evaluate-recognition \
        train-detection-smoke evaluate-detection ocr-smoke serve studio-dev docs-check audit sbom \
        docker-build all-checks
PY ?= python
install:            ; $(PY) -m pip install -e ".[dev]"
format:             ; ruff format . && ruff check --fix .
lint:               ; ruff check . && lint-imports
typecheck:          ; mypy strataocr/core strataocr/recognition
test:               ; pytest -q
test-unit:          ; pytest -q tests/unit tests/property
test-integration:   ; pytest -q tests/integration
test-security:      ; pytest -q tests/security
test-property:      ; pytest -q tests/property
dataset-validate:   ; strataocr dataset validate datasets/manifests/*.yaml
synth-smoke:        ; strataocr synthetic generate --config configs/synthetic/smoke.yaml
model-smoke:        ; pytest -q tests/model -m smoke
train-recognition-smoke: synth-smoke ; strataocr train --config configs/recognition/smoke.yaml --smoke-test
evaluate-recognition: ; strataocr evaluate --config configs/recognition/eval-smoke.yaml --report
train-detection-smoke: ; strataocr train --config configs/detection/smoke.yaml --smoke-test
evaluate-detection: ; strataocr evaluate --config configs/detection/eval-smoke.yaml --report
ocr-smoke:          ; strataocr ocr image tests/fixtures/golden/sample_deva.png --output /tmp/out.json
serve:              ; strataocr serve --host 127.0.0.1 --port 8765
studio-dev:         ; cd studio && npm run dev
docs-check:         ; $(PY) tools/docs_check.py
audit:              ; pip-audit && $(PY) tools/license_check.py
sbom:               ; cyclonedx-py environment -o sbom.json
docker-build:       ; docker build -f deployment/docker/Dockerfile -t strataocr:dev .
all-checks: lint typecheck test-unit test-security model-smoke docs-check audit
```

## Appendix M — Glossary
- **Aksara / orthographic syllable:** visual-linguistic unit in Indic scripts (consonant cluster + vowel sign + modifiers).
- **CER/WER:** character/word error rate (edit distance ÷ reference length).
- **CTC:** Connectionist Temporal Classification — alignment-free sequence loss.
- **EMA:** exponential moving average of weights.
- **Grapheme cluster:** user-perceived character per UAX #29.
- **HarfBuzz:** OpenType text-shaping engine required for correct Indic rendering.
- **NFC:** Unicode Normalization Form C (canonical composition).
- **Provenance:** verifiable record of how an artifact was produced.
- **TEDS:** tree-edit-distance-based similarity for table structure.
- **Track A / Track B:** scratch-trained product models / isolated research comparisons.
- **TTA:** test-time augmentation.
- **Virama / halant:** sign that suppresses the inherent vowel, forming conjuncts.

---
*End of specification v2.0.*
