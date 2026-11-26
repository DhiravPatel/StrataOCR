# Backend compatibility (CPU, MPS, CUDA)

Status: device policy implemented (ADR-0002); CUDA behavior not verified on CUDA hardware by the project.

## Alternatives
- CUDA-only training.
- Backend-agnostic PyTorch with an explicit policy (chosen).
- Alternative frameworks (JAX, MLX) for Apple silicon.

## Tradeoffs
- PyTorch gives one codebase across CPU, MPS and CUDA, but operator coverage and numerics differ. MPS may lack operators or differ slightly from CPU; CTC loss and LSTM paths in particular should be checked.
- Mixed precision is only allowed on CUDA until validated elsewhere.
- Other frameworks may be faster on a given platform but split the codebase.

## License concerns
PyTorch (BSD-style) and safetensors (Apache-2.0) are permissive; verify exact versions when packaging. No proprietary runtime is required.

## Chosen baseline
`detect_device` with auto preference CUDA > MPS > CPU and a recorded reason; explicit unavailable requests raise; numerical comparison test `test_mps_matches_cpu`; Python 3.13 environment with torch 2.15.

## Open risks
- Determinism across backends is not guaranteed; seeds make runs reproducible per backend only.
- New layers for detection may hit unsupported MPS operators.
- Memory limits on laptops constrain batch sizes.
- Inference on machines without PyTorch (for example ONNX) is not provided.
