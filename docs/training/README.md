# Training guide

All training is local, reproducible, and Track A: random initialization only. Training refuses
any dataset that fails `strataocr dataset validate` for the configured license purpose.

## Recognition (StrataRecNet + CTC)

```bash
.venv/bin/strataocr synthetic generate --config configs/synthetic/lines-en-smoke.yaml --overwrite
.venv/bin/strataocr train --config configs/recognition/smoke-en.yaml --dry-run      # one batch, no training
.venv/bin/strataocr train --config configs/recognition/smoke-en.yaml --smoke-test   # ~30 steps, pipeline check
.venv/bin/strataocr train --config configs/recognition/smoke-en.yaml                # full smoke run
.venv/bin/strataocr train --config configs/recognition/smoke-en.yaml --resume artifacts/experiments/rec-smoke-en/<run_id>
```

Each run writes the following to `artifacts/experiments/<name>/<run_id>/`:

- `config.json`, `environment.json` (device, versions, commit), and `dataset_validation.json`, whose `check` entries say
  whether a dataset was validated in full for this start or had not changed since its last full validation (ADR-0048;
  `--full-validation` forces a full one)
- `metrics.jsonl` (train and validation curves) and `events.jsonl` (setup, NaN events, resume)
- `samples/step-*.json`: validation predictions next to their references
- `checkpoints/last.pt` (resume state: model, optimizer, scheduler, and RNG; loaded with `weights_only=True`)
- `checkpoints/best.safetensors`: the best validation CER

When a run completes, it exports `artifacts/models/<family>/<version>/` (safetensors, config, vocab,
provenance, and model card) and registers it as **experimental**. Nothing is promoted automatically.

Interrupting with Ctrl-C saves `last.pt` and exits cleanly. A second Ctrl-C aborts immediately.
Resuming requires the identical config, because the config hash is pinned in the checkpoint.

### Language shares

`data.language_shares` sets which part of each epoch is drawn from a language. Languages that are not named share the
rest by their record counts:

```yaml
data:
  language_shares: {en: 0.175}
```

An epoch keeps its length, so a larger share for one language shows less of the others. Within a language no sample comes
a second time before all others of it were drawn, also across epochs. A sample drawn twice in one epoch looks the same
both times, also with `augment_probability`. The draw depends only on the seed and the data.
`events.jsonl` records the samples per epoch. Without the option nothing changes, not even the config hash.
No gain in accuracy has been measured for it yet; compare a run with shares to one without, with nothing else changed.

## Detection (StrataDetNet)

```bash
.venv/bin/strataocr synthetic generate --config configs/synthetic/pages-smoke.yaml --overwrite
.venv/bin/strataocr train --config configs/detection/smoke.yaml
.venv/bin/strataocr evaluate --config configs/detection/eval-smoke.yaml --family strataocr-detection-seg
```

## Hardware notes

- `device: auto` selects CUDA, then MPS, then CPU, and records which one it used. Mixed precision is rejected
  outside CUDA until it is validated.
- On an Apple M4 with 24 GB, the recognition smoke run (2.3M parameters, 6k lines, 12 epochs) takes
  tens of minutes and is input-pipeline-bound. The full-resolution first conv stage is the main compute cost
  (TASKS T-027).
- Larger runs use the same configs with bigger datasets, `epochs`, and `batch_size`. Gradient accumulation
  (`grad_accum_steps`) is available. No hosted service is needed.

## What a smoke run proves

It proves that data, model, loss, optimization, checkpointing, export, and evaluation work end to end, and that
the architecture can learn the synthetic distribution. It does **not** show accuracy on real documents.
