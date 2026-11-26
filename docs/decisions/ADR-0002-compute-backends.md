# ADR-0002: PyTorch and CPU/MPS/CUDA backend policy

## Status
Accepted. Implemented in `strataocr/core/device.py` and `strataocr/training/recognition.py`.

## Context
StrataOCR must run on laptops (CPU, Apple MPS) and on CUDA machines, and must never overstate which backend was used (specification section 5).

## Alternatives
1. CUDA only.
2. Silent fallback to CPU whenever a requested accelerator is missing.
3. Explicit policy: auto-select with a recorded reason; error on unavailable explicit requests (chosen).
4. A non-PyTorch runtime (for example ONNX Runtime) for training.

## Decision
- `detect_device(requested)` accepts `auto|cpu|mps|cuda`. `auto` prefers CUDA, then MPS, then CPU, and records the reason in `DeviceInfo.reason`.
- Explicitly requesting an unavailable accelerator raises `RuntimeError`; an unknown name raises `ValueError`.
- Mixed precision is allowed only on CUDA. The recognition trainer raises `ValidationFailed` if `mixed_precision` is set on cpu or mps, until it is validated there.
- MPS is checked against CPU numerically in tests (`tests/model/test_recognizer_model.py::test_mps_matches_cpu`).
- Device information (`DeviceInfo.to_dict()`) is stored in model provenance and in the experiment `environment.json`.
- Runtime baseline: Python 3.13 virtual environment, torch 2.15. Python 3.14 is not targeted because of PyTorch wheel support.

## Rationale
Silent fallback hides performance and numerical differences. Recording the reason makes benchmark and provenance records honest. MPS operator coverage and numerics differ from CPU, so a test is the only reliable guard.

## Consequences
- Reports and provenance always state the backend actually used.
- Mixed precision on cpu/mps requires a future ADR amendment plus validation.
- The MPS test only runs where MPS is available.
- `pyproject.toml` declares `requires-python = ">=3.11,<3.14"`, which is wider than the Python 3.13 environment actually used for development.

## Risks
- MPS numerical drift or missing operators may appear with new layers (detector).
- CUDA is not exercised by the project's current test environment; CUDA behavior is untested unless a CUDA machine is used.
- Pinned torch versions may drop wheels for a Python version.
