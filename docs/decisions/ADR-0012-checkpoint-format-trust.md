# ADR-0012: Checkpoint format and trust

## Status
Accepted. Implemented in `strataocr/registry/checkpoint.py` and `strataocr/core/io.py`.

## Context
Pickle-based checkpoints can execute arbitrary code when loaded. Models are shared as files, so loading must be safe by default (specification sections 5 and 11).

## Alternatives
1. `torch.save` for everything.
2. ONNX only (not suitable for training state).
3. Safetensors for release artifacts, restricted `torch.save` only for local resume state (chosen).

## Decision
- Release artifact directory: `model.safetensors`, `model_config.json`, `vocab.json` (task metadata) and `provenance.json`. `load_artifact` reads provenance, requires the weights file name `model.safetensors`, verifies the SHA-256 against provenance before deserializing, then loads tensors with safetensors. No pickle.
- Resume state: `torch.save` of model, optimizer, scheduler and RNG state; loaded with `torch.load(..., weights_only=True)`, and only from the trainer's own experiment directory.
- All writes go through temp file, `fsync`, and `os.replace`. Weights are written to a temporary file and renamed, then hashed.
- Registration (`ModelRegistry.register`) calls `load_artifact`, so checksum and provenance are verified at registration.

## Rationale
Safetensors contains tensors only and cannot run code. Restricting pickle to a trusted local directory with `weights_only=True` reduces the remaining risk.

## Consequences
- Artifacts from other users are only loadable if they follow the safetensors layout and pass provenance validation.
- A checksum detects corruption and tampering relative to the provenance file, but both files can be replaced together; it is not a signature.

## Risks
- `weights_only=True` has had bypass vulnerabilities in some PyTorch versions; keep torch updated and do not point resume at untrusted directories.
- No artifact signing exists.
- `model_config.json` and `vocab.json` are not separately checksummed in provenance except the tokenizer hash (`tokenizer_sha256`) checked in `Recognizer.from_artifact`.
