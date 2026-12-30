# NEXT_SESSION

## Plan since 2026-12-28 (HEAD `242b67d`; seven checked pieces are merged and uncommitted: T-130 to T-136)
1. Done (2026-12-29, `rules.log`): `stray_mark_score` 0.7, `word_spaces` 5.0 and `drawn_rule_height` 2.0 together -0.0020 [-0.0034, -0.0011], nine languages better, none worse.
   **New best: page CER 0.0527 (0.0404 on references 0.3.0), word recall 0.854.** The new detector on top of it is within noise and Malayalam gets worse: not used.
   Row rules 15 to 17 (`rules2.log`) are judged too: not proven, off (T-137).
2. Done (2026-12-30, `v22.log`): `rec-v22-strips` beats `rec-v20-wide` with two readers, -0.0013 [-0.0023, -0.0003]; in the best setup word recall +0.0043, CER within noise (T-133).
   Done (`marks.log`): `loose_marks` 3.0 is better, -0.0007 [-0.0009, -0.0005], and in `AFTER_RC12` (T-138). Box height of the new detector is closed, no v7 (T-116).
   **New best: page CER 0.0515 (0.0391 on references 0.3.0), word recall 0.859**; against the best before -0.0013 [-0.0021, -0.0005].
   The default profile after RC12 (`balanced`, two readers, `default.log`) is as good: 0.0519 (0.0394), word recall 0.860.
3. **Next: RC12** with the rec-v22-strips recipe (`rc12.yaml` is changed). It needs a new commit by the owner; put it into `artifacts/logs/rc12.env` and start `run-rc12.sh`. Then `scripts/after_rc.py`.
- New detector (T-116) with the row rules (T-137): page CER 0.0527 -> 0.0516, -0.0011 [-0.0031, +0.0014], word recall 0.854 -> 0.861, Malayalam worse: not in RC12.
- Afterwards delete: the round-3 pages once no detector work needs them.

## Results of 2026-12-27 (judge of v20; real validation, 120 books; page CER on references 0.2.0 / 0.3.0)
| Setup (page rules, word counts, RC11 partner) | CER | Word recall |
|---|---|---|
| RC11 recognizer (`kn-q`) | 0.0612 / 0.0486 | 0.833 |
| `rec-v19-wide` | 0.0600 / 0.0476 | 0.835 |
| `rec-v20-wide` | 0.0595 / 0.0470 | 0.837 |
| v20, three readers, second look | 0.0577 / 0.0453 | 0.841 |
| v20, strips | 0.0566 / 0.0442 | 0.844 |
| **v20, three readers, second look, strips** | **0.0563 / 0.0439** | **0.846** |
- The best setup against `kn-q`: -0.0049 [-0.0074, -0.0027], seven languages better, none worse. Goal is 0.03. None of it is deployed; test not read.
- `rec-v20-wide` against `rec-v19-wide` is **within noise**, English is worse. Against RC11, v20 is just better, v19 is not proven. Recommendation:
  RC12 with the v20 recipe (`V20_OK=1`), because RC12 replaces RC11. The owner has not decided yet.
- Dark ground: within noise, stays off. Strips help every language: switch them on after timing and calibration.
- **Line ends** (T-127, `join_line_ends: 6.0`) on top of the best setup: -0.0016 [-0.0021, -0.0010], five languages better, none significantly
  worse. New best: **0.0548 / 0.0423**, word recall **0.851**. 4.0 gives the same; 6.0 joins only surer words. Switch it on with the strips.
- The detector (`run-det-real.sh`) starts as soon as the Mac has mains power.

## Session 43 (2026-12-24/25)
- **Owner's near-term target: 97 % of characters** (page CER 0.03). Best measured on real validation: **0.0618**, word recall 0.830
  (`rec-v19-wide`, **RC11 partner**, page rules, word counts); with the RC11 recognizer 0.0629, within noise of it. About 0.015 of the validation error is faults in the transcriptions.
- **Page rules** (T-114, ADR-0045), RC11 models, real validation: 0.0959 served -> 0.0814 (rules 1-5) -> 0.0807 (danda
  strokes) -> **0.0766** (rules 8 to 10: joined lines, page direction, marks outside the page), word recall 0.779; with
  `rec-v19-wide` 0.0744. In the working tree only: not deployed, calibration must be refitted (new fingerprint).
- **`rec-v19-wide`** (T-112): 0.0959 -> 0.0929 alone, 0.0814 -> 0.0794 with rules 1-5; no language worse. Not in an RC yet.
- **Speed** (ADR-0046): MPS kept a program per input shape; word cutting had grown to 23 GB per process. Fixed shapes, cache
  trimming and a length-aware LSTM: about 4 GB, training steps 1.4 to 2x faster, same accuracy.
- **Word counts from old books** (T-117, ADR-0047): 0.0766 -> **0.0691**, word recall 0.812 (RC11 models, all ten rules); with
  `rec-v19-wide` **0.0674** and 0.815. Not
  activated: measure `old-books-v2` (round 3 only, with the text guard), activate that with the next RC, then refit the
  calibration.
- **Letter model for new words** (T-123, `lm_letters`, ADR-0047 amendment 1): the default is now `kneser-ney`. It only acts
  with word counts, and none are active. Before `old-books-v2` is activated, run evaluate-pages on validation with
  `word_counts=old-books-v2`, once with the default and once with `lm_letters` empty, and compare (expected: about 0.0005
  CER better, so it may stay within noise). Look at Hindi. Fit the calibration only after that. Reports with word counts
  made before 2026-12-26 14:10 used the old letter model.
- **Third reader and second look** (T-122): merged, off. Official run: `--partner <RC11 partner> --partner <rec-v19-wide>
  --set second_look_pad=0.3 --set second_look_max_score=0.9`. `rec-v19-wide` cannot be activated as a partner: it was
  trained under the main family's name.
- **Second reader** (T-118): with word counts on, the served RC9 partner makes words worse; the RC11 partner takes
  0.0691 to **0.0629** (−0.0062 [−0.0077, −0.0047], nine languages better, none worse), and 0.0674 to 0.0618 with `rec-v19-wide`.
- **Second check set** (ADR-0026 amendment): `datasets/real/strata-check-wikisource`, 199 held-out pages with checked references;
  scores by group with `scripts/build_check_set.py scores`. For really new books an import is prepared but needs the owner's
  approval: `caffeinate -i .venv/bin/strataocr dataset import-wikisource --out datasets/real/strata-check-wikisource-new
  --cache datasets/real/_cache/wikisource-train --books-per-split 12 --pages-per-book 2 --max-members 20000 --review
  configs/datasets/wikisource-fresh-exclude.yaml --id strata-check-wikisource-new --version 0.1.0` (up to 378 pages, 218 books).
- **Review by agents (2026-12-25/26):** 20 confirmed findings. The data, training, server and pipeline fixes are merged
  (result schema 1.6 with `word_counts`, new warning `edge_marks_dropped`; replay: accuracy unchanged). Calibrations now name
  their layout model, so `calibrated_confidence` stays `null` until `strataocr calibrate` is run again. The queued training step (ADR-0046, about 1.2x) is merged.
- **A balanced page set is harder:** on 200 round-3 validation pages (20 per language) the rules give 0.1522 -> 0.1418. These are
  new pages from mostly known books (50 of 58), and rule 10 was made from them: not an unseen test. Six pages carry the wrong
  text (a Dutch book, a Punjabi reader shifted by a page).
- **Rules 11 and 12 are merged** (ADR-0045: short last line beside a column gutter; words cut in two, needs active word
  counts), checked independently, replay only so far. **Baselines for v20:** `run-baselines.sh <name>` (RC11 and v19-wide, both sets);
  set `v20-base.env` to the same name and options first.
- **Faster page reading is merged** (ADR-0046 decisions 6 to 8): 1.58x on 60 fresh pages, output identical.
- **After a shutdown or a session restart** (a restart sends every script a stop signal; the trainer saves itself): check with
  `pgrep -fl 'strataocr train'`. If the trainer is gone: `nohup caffeinate -i bash artifacts/logs/run-v20.sh >> artifacts/logs/v20.log 2>&1 &`.
  It resumes from its last checkpoint, and unchanged datasets are not checked again (ADR-0048). To be safe from session restarts, the
  owner can run `bash artifacts/logs/train-in-terminal.sh` in a Terminal window: it takes over v20 and then trains v21.
- **The trainer no longer deletes its compiled GPU programs** (ADR-0046 decision 10): 25 -> 58 samples/s on the busy
  machine. Check `mps_driver_gb` in `metrics.jsonl` (new runs) if memory looks high.
- **Loader workers share one record store** (ADR-0046 decision 9): before, v20 needed about 29 GB and swapped the whole machine.
- **Baselines:** `twelve-words2-q` is done (0.0622). `run-baselines.sh twelve-words2-q` still has to do v19-wide and the check set.
- **Where the remaining errors are** (2026-12-26, error map of `twelve-words2-q`, 6.22 points): faults of the references 1.24 (a table and
  stamps nobody typed, footnotes our importer drops), other code points for the same mark 0.19, four posters 0.22, wrong letters, signs and
  conjuncts about 1.9, spaces 0.8, punctuation 0.6, marks and noise 0.5, garbled words 0.4. Without the reference faults 4.97. Texts of the
  replays: `artifacts/logs/replays/`.
- **Repaired references** (T-124, ADR-0049): `datasets/real/strata-real-wikisource-0.3.0`. It makes the number fairer, not the reader better.
  Both splits are reviewed against the scans (validation twice). Report 0.2.0 and 0.3.0 together; never compare one with the other.
- **Wiki markup in training text:** about 190 of 2.1 million training words start with a font-size code (`fs125`, Telugu headings). The importer
  drops them now (`FONT_SIZE_CODE`); words cut before 2026-12-26 17:20 still have them. Too few to matter for v20.
- **Light text on a dark ground** (T-125, ADR-0050) is merged and off. `run-judge.sh` reads validation with it (`kn-q-dark` against `kn-q`). Look at the
  4 pages that fire before switching it on, and refit the calibration.
- **After v20, in this order, each waits for the one before:** `run-v20.sh`, `run-judge.sh` (baselines `kn-q` with today's code, v19, v20, three
  readers; both versions of the references; `judge.log`), `run-v21.sh`. Start them again with `python3 artifacts/logs/start.py <log> caffeinate -i bash <script>` or `train-in-terminal.sh` after a restart.
- **Round-3 words are cut** (717,580 crops, and 112,249 more from the pages round 2 had rejected, 2026-12-26 03:30).
  v20 was stopped at step 6,000 of 182,736 and starts again with them as soon as the Mac has mains power (`v20-when-ready.sh`). **Scripts, detached:** `run-v20.sh` (trains and judges
  v20; `v20.log`, `v20-train.log`; baselines in `v20-base.env`), `run-det-real.sh` (T-116: labels, trains and judges the
  detector on real pages; `det-v6*.log`; paused after 414 of 3,000 pages). `run-v20.sh` is safe to rerun; training resumes from
  its last checkpoint. The labelling of `run-det-real.sh` must start over: the page rules have changed since. The Mac sleeps on battery with the lid closed, which pauses them.
- **Plan since 2026-12-27** (HEAD `de71afa` is committed): v20 finishes and is judged; detector on real pages (T-116); then RC12, which trains the wide
  recognizer and the second reader itself, so the separate v21 run is skipped. `run-v21.sh` still waits as a fallback until `run-rc12.sh` exists. Being built
  in `/tmp/strata-*` (patches are saved to `artifacts/logs/agent-patches/`): evaluating several variants in one reading, words cut at
  line ends (T-127), detector preparation. RC12 needs one more commit by the owner once these are merged.
- **Strip reading** (T-126, ADR-0051) is merged and off: -0.27 points on 85 held-out pages. The judge must read validation with `--set strip_words=6`.
- **v20 stopped at step 141,150 on 2026-12-27 04:26**: one image could not be opened, most likely because the Mac had no open files left (the file is
  intact). `read_gray` now waits and tries again, and `run-v20.sh` restarts by itself up to five times.
- **RC12 is prepared** (`configs/release/rc12.yaml`, wide recognizer and partner on round 3). A release model must be trained from a clean commit,
  and `rec-v20-wide` was started from an uncommitted tree: it can be judged but never released. RC12 trains it again (17 to 29 hours).
  `rec-v20-wide` notes its commit at the end of training (older code): if the owner commits before it is done, trust its `environment.json`.
- **Next:** judge v20; RC12 with the winner and the rules; refit the calibration; time the wide model on a quiet host; read
  the test split once.
- **Owner decisions open:** partner margin 0.02 (the RC11 partner is kept back by 0.01); T-063 quality targets.

## Session 42 (2026-12-22/23)
- **RC10 is live**: real validation 0.1011; **real test, read once: 0.1702** (RC8 0.2369), word recall 0.692.
  Calibration `57db82d0f1deba86` (fitted before ADR-0043; refit with the margin before RC11 trains).
- **Round 2 of real words** (T-109): 10,685 pages, 795,420 crops; `rec-v18-real2` 0.1011 → **0.0959** with the new
  page-direction margin (T-110, ADR-0043), eight languages better, none worse.
- **RC11 recognizer live** via `release decide --rule real_first` (ADR-0044): real validation **0.0959**. The RC11
  partner (−0.0096 more on real) is kept back by the 0.01 synthetic margin: owner decision.
  Real test (read once) 0.1702 → **0.1658**, word recall 0.703; calibration `642a902766620823` (test ECE 0.032).
  Test en 0.42 and ta 0.31 come from a few pages (wide CIs); look for the cause on validation, never tune on test.
- **Running:** `rec-v19-wide` (T-112, log `artifacts/logs/v19.log`, judged automatically against RC11) and the round-3
  download (T-113, 24 pages per book, `strata-train-wikisource-r3`).
- The aligner now skips only quarter-turned pages (1,360 deskewed pages were dropped in round 2): rerun it for round 3.
- Delete after RC11: round-1 pages and words (`strata-train-wikisource`, `strata-train-words`).

## Session 41 (2026-12-20/21)
- **Real training words** (T-090, T-108, ADR-0042): 4,028 public-domain Wikisource pages, 279,068 labelled word crops.
  `rec-v17-real`: real validation page CER **0.1381 → 0.1011**, word recall 0.670 → 0.762, all ten languages better.
  Not served yet; test split not read.
- **RC9 partner is live** (activated by the build): with the language model 0.1554 → 0.1381. Calibration refit
  (`ea439c7c8609c856`, validation ECE 0.256 → 0.031).
- **Next:** owner commits; `nohup caffeinate -i .venv/bin/strataocr release build-rc --plan configs/release/rc10.yaml >
  artifacts/logs/rc10-build.log 2>&1 &` (needs `datasets/real/strata-train-words` and the r9 crop sets); after
  activation refit the calibration, read test once, refresh the deployment.
- **Round 2** (T-109): download running (`artifacts/logs/run-import-train2.sh`, out `strata-train-wikisource-r2`);
  then `artifacts/logs/run-r2.sh` (log `r2.log`) aligns with the served reader, trains `rec-v18-real2` and
  `rec-v18-partner` and compares each with the served pipeline on real validation. The winners still need an RC.
- Keep `strata-train-words`, the round-1 pages and the r9 crop sets until RC10 is built; delete afterwards.

## Last completed (session 40, 2026-12-19/20)
- **Owner's target: 1 % errors, 100 % of words.** Error breakdown in ADR-0041.
- **Word language model** (T-105, ADR-0040): on by default. Real validation page CER 0.1765 → **0.1554**.
- **Partner recognizer** (T-106, ADR-0041): with `rec-v15-vocab` as partner **0.1405**, word recall 0.666. Not served yet.
- **`rec-v16-partner`** (T-107), trained with old print, is the better partner: **0.1381**, word recall 0.670.
- **Next:** owner commits; build RC9 (`configs/release/rc9.yaml`; it needs `strata-synth-lines-multiscript-smoke`, which is
  generated); refit the calibration; measure speed and profiles; read the test split once; refresh the deployment.
  Then: extra and missing text on pages (about 25 % of the remaining errors).
- The page-direction check turned one 1689 page upside down with the new recognizer; keep RC8 for page direction.
- All generated crop datasets and the downloads were deleted. Word lists can be rebuilt from the sources in
  `strataocr/synthetic/lexicon/words/README.md`.
- `pytest tests/unit` → 529 passed, 2 skipped.

## Session 39 (2026-12-19)
- **T-103 finished: the old-print recognizer is rejected** (ADR-0038). Real validation page CER +0.0007
  [−0.0022, +0.0036]; Telugu better, Gujarati and Bengali worse. **RC8 stays live**, no RC9, test split not read.
- Generated datasets were deleted after the run (owner's standing request). `datasets/synthetic/` is empty: regenerate
  what a job needs from `configs/synthetic/`. The real evaluation set is intact.
- `make test-unit` -> 510 passed, 2 skipped (they need `strata-synth-layout-r2`). No product code changed.

## Session 37 (2026-12-09)
- **RC8 recognizer is live** (T-101 done, ADR-0037 amendment): built from clean `c9aff73`, weights identical to the
  experiment. **Real test page CER 0.356 → 0.237**, word recall 0.290 → 0.502, all ten languages better (test read once).
  The model's own gain, with the clean-up on both sides: −0.1157 [−0.1338, −0.0977].
- **Error analysis of RC8** on real validation (ADR-0037 amendment). From it, **joined dandas** (T-102, `attach_dandas`,
  on): Hindi and Bengali books print a space before the danda. Test (read once) 0.2369 → **0.2365**,
  −0.0005 [−0.0008, −0.0002]. Also found: old spellings never in training and faint old Gujarati marks (T-103).
- Calibration refit twice (last `3b1198c88483b759`, test ECE 0.039); profiles: fast 0.180 / 0.238, balanced
  0.176 / 0.236, accurate 0.172 / 0.231 (validation / test).
- Crop padding and detector input size re-checked with RC8: the served 0.15 and 1280 stay best.
- `make test-unit` → **502 passed** (baseline 493); ruff and mypy clean.
- Container image rebuilt and deployment smoke re-run with signed bundles (gates P6, P9), Linux aarch64.
- Detector input size swept on validation (1024–1536): the served 1280 is best; not changed. Low-resolution pages
  (960 px) are the native scans: no sharper copies exist.
- `strataocr release check --run-tests` → P1 pass (**703 tests**), **34/37**; only M7 ×2 and P10 fail among required gates (owner decisions) (`artifacts/logs/release-check-s37.log`).

## Session 36 (2026-12-09)
- **Varied training words** (T-101, ADR-0037): about two thirds of the old training words came from 50-word lists. With
  varied words and longer training, real validation page CER is 0.302 → **0.177**, word recall 0.332 → 0.546, and all ten
  languages are better. The recognizer `rec-v13-text3` is **not served**: rebuild it as RC8. Test split not read.
- **Word clean-up** (`pipeline/cleanup.py`, on by default): dandas, split vowel signs, ornament noise. The RC7 calibration
  was refit for it (`367559043bc91057`).
- Page direction, synthetic rotation test with the new recognizer: 158 of 160 (RC7 159). Illustrated posters can still be turned wrongly.
- RC builds: a training step may run for 24 hours (was 4).
- `make test-unit` → **493 passed** (baseline 435); `make test-model` → **20 passed**; ruff, mypy and docs check clean.
- `strataocr release check --run-tests` → P1 pass (**694 tests**), **34/37**; only M7 ×2 and P10 fail among required gates (owner decisions) (`artifacts/logs/release-check-s36.log`).

## Session 35 (2026-12-08)
- **Text stored in digital PDFs** (T-100, ADR-0036): read in the PDF child process, checked against the page and the
  OCR result, and reported separately as `Page.pdf_text_layer` (schema 1.5). New export `best_txt`; new Studio tab.
  The OCR output and the calibration are unchanged.
- `scripts/pdf_text_eval.py`: 25 of 30 test PDFs accepted, all with 100 % exact words. The threshold was set on the same
  PDFs, and PDFs from real use are not measured.
- `make test-unit` → **435 passed** (baseline 405); `make test-model` → **20 passed**; Studio `npm test` → 149 passed,
  build OK; ruff, mypy and docs check clean.
- `strataocr release check --run-tests` → P1 pass (**636 tests**), **34/37**; only M7 ×2 and P10 fail among required gates (owner decisions) (`artifacts/logs/release-check-s35.log`).

## Session 34 (2026-12-08)
- **RC7 recognizer is live** (ADR-0034): real test page CER 0.369 → **0.356**, word recall 0.257 → 0.290, no language
  worse. Calibration refit; profiles re-measured.
- **Deployment refreshed** from `e0310a8` with signed bundles enforced (gates P6, P9). Linux aarch64 only.
- Sturdier line grouping was tried on real validation: within noise, not adopted.
- `strataocr release check --run-tests` → P1 pass (**599 tests**), P6 and P9 pass with 2026-12-08 evidence, **34/37**; only M7 ×2 and P10 fail among required gates (owner decisions) (`artifacts/logs/release-check-s34.log`).

## Session 33 (2026-12-08)
- **Better recognizer, ready for RC7** (T-099, ADR-0034): the RC6 recipe with undistorted tall training crops. Real
  validation page CER 0.316 → **0.302**, word recall 0.300 → 0.332, no language worse. Not served yet; test not read.
- **Sideways text** (T-097, ADR-0035): reading is opt-in (`vertical_min_aspect`, off). Two retrained detectors were
  rejected on real pages (Punjabi worse). RC5 stays.
- `make test-unit` → **405 passed** (baseline 392); `make test-model` → **20 passed**; ruff, mypy, Studio typecheck clean.
- `strataocr release check --run-tests` → P1 pass (**599 tests**), **34/37**; only M7 ×2 and P10 fail among required gates (owner decisions) (`artifacts/logs/release-check-s33.log`).

## Session 32 (2026-12-07)
- **Hybrid aksara tokenizer** (spec §3.3, T-098, ADR-0033): implemented and trained, and the **model was rejected**.
  Real validation page CER 0.3160 → 0.5045, all ten languages worse; the test split was not read. The served pipeline
  is unchanged. Do not retry without real training text (T-090).
- `make test-unit` → **392 passed** (baseline 386); `make test-model` → **20 passed**; ruff and mypy clean; `strataocr release check --run-tests` → P1 pass (**585 tests**), **34/37**; only M7 ×2 and P10 fail among required gates (owner decisions) (`artifacts/logs/release-check-s32.log`).

## Session 31 (2026-12-07)
- **Tall words read upright** (ADR-0032, T-096):
  - word boxes taller than wide (9 % of real words, 20 % in Hindi) were stretched sideways before recognition, and
    now are not;
  - real test page CER 0.370736 → **0.369482**, −0.0013 [−0.0018, −0.0007], with 6 languages better and none worse;
  - the calibration was refit (test ECE 0.032).
- `CropsConfig.upright_tall_words` makes training crops match serving. **Set it for the next recognizer data.**
- T-085 closed: the served layout model has 14 classes.
- Vertical text is not detected at all (T-097, new).
- Earlier in this stretch (session 30): region merging (ADR-0031), the 14-class layout model activated, and real test
  CER 0.3827 → 0.3707.
- Profiles re-measured (real validation / test page CER): fast 0.319 / 0.370, balanced 0.316 / 0.369, accurate 0.311 / 0.364 (`benchmarks/reports/real/profiles/*-s31-*.json`; `docs/api/README.md`).
- `strataocr release check --run-tests` → P1 pass (**579 tests**), **34/37**; only M7 ×2 and P10 fail (owner decisions) (`artifacts/logs/release-check-s31.log`).

## Branch / working tree
`master` @ `d4e24d3` (session 38, committed by the user) plus **uncommitted** session 39: docs and the two T-103 reports.
The deployment in `dist/` and the docker image are from `e7c592a`; nothing served has changed since.

Registry state is not in git (`artifacts/registry.sqlite`). To undo the RC8 activation:
`strataocr models activate 0.1.0+rc7-recognizer-20261208-063357`.

Disk: check free space before a recognizer experiment or RC build (about 4 GB of crops).

The user commits; do not commit or push.

## Next three actions
1. **Measure run-to-run variation** before more recognizer experiments: one recipe, two or three seeds, on real
   validation. Per-language changes of about 0.01 cannot be judged without it (Bengali moved 0.009 with no change to its data).
2. Other RC8 errors from the analysis: Bengali `।`/`খ`/`ূ`; straight quotes in references versus curly quotes in print
   (a metric question, needs an ADR before any change); Malayalam `ൾ` read as `ം`.
3. **T-090 (owner): a first use case with real pages**, 50–100 with correct text to measure. Also real digital PDFs.

Notes:
- The API server started earlier on port 8765 runs pre-session-29 code. Restart it to serve sessions 29–38 and RC8.

## Outstanding decisions / inputs for the user
- Commit session 39.
- Real annotated newspaper/journal pages (T-040), needed to measure and train for that use case.
- **T-063:** quality targets for P10 (`configs/release/quality-targets.yaml`).
- **T-077:** spec v2 deviations (upper-case error codes; `readonly` export; AER as the Indic decision metric).
- Stable promotion (M7) only after P10 can pass.
