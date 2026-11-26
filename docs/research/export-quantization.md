# Export and quantization

Status: Planned. Only safetensors artifacts exist (ADR-0012). No ONNX export or quantization code exists, and no latency or size comparisons have been made.

## Alternatives
- Keep PyTorch inference with safetensors (current).
- ONNX export for ONNX Runtime.
- Dynamic or static int8 quantization; half precision on supported backends.
- Compilation or other runtimes (TorchScript, torch.compile, Core ML).

## Tradeoffs
- Export reduces runtime dependencies and may speed CPU inference, but operator support (LSTM, CTC postprocessing) and variable-width inputs need validation.
- Quantization reduces size and may reduce accuracy, particularly for small character differences in Indic scripts; accuracy must be re-measured on held-out data after each conversion.
- `.onnx` files are gitignored; exported files are artifacts, not source.

## License concerns
Tool and runtime licenses must be reviewed before adding any dependency. A converted model inherits the training-data restrictions of the source model (including `research_only`).

## Chosen baseline
None beyond PyTorch plus safetensors. Any exported artifact must carry provenance linking to the source checkpoint SHA-256 and be evaluated separately.

## Open risks
- Numerical differences after export could silently change text output.
- Integer quantization of recurrent layers may degrade accuracy.
- Provenance schema has no field for export format or quantization yet.
