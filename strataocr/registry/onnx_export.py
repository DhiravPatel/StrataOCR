"""ONNX export with parity validation (spec §20: validate exported output against the original first).

The export is written as ``model.onnx`` next to the safetensors artifact, together with ``onnx_parity.json``
(SHA-256 of the ONNX file, opset, inputs tested, max abs differences, decision agreement). ``provenance.json`` is
not modified. The default pipeline still runs PyTorch; ONNX is an optional deployment format, and an export
whose parity check fails is marked ``passed: false`` and must not be used.

Recognizer note: ONNX cannot express PyTorch packed sequences, so the exported recognizer is the unpacked graph.
That matches the PyTorch output exactly for unpadded inputs (one line per call, or same-width batches); parity is
checked against the packed PyTorch path on unpadded single images.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_file
from strataocr.core.io import atomic_write_json
from strataocr.registry.checkpoint import load_artifact

OPSET = 18


def _load(artifact_dir: Path):
    state, cfg, prov = load_artifact(artifact_dir)
    model: torch.nn.Module
    if prov.task == "recognition":
        from strataocr.recognition.model import RecognizerConfig, StrataRecNet

        model = StrataRecNet(RecognizerConfig.from_dict(cfg))
    elif prov.task == "detection":
        from strataocr.detection.model import DetectorConfig, StrataDetNet

        model = StrataDetNet(DetectorConfig.from_dict(cfg))
    elif prov.task == "layout":
        from strataocr.layout.model import LayoutConfig, StrataLayoutNet

        model = StrataLayoutNet(LayoutConfig.from_dict(cfg))
    elif prov.task == "classification":
        from strataocr.document.classifier import DocClassifierConfig, StrataDocNet

        model = StrataDocNet(DocClassifierConfig.from_dict(cfg))
    elif prov.task == "table":
        from strataocr.tables.learned import StrataTableNet, TableNetConfig

        model = StrataTableNet(TableNetConfig.from_dict(cfg))
    else:  # pragma: no cover
        raise ValidationFailed(f"ONNX export not supported for task {prov.task}")
    model.load_state_dict(state, strict=True)
    return model.eval(), prov


def _test_inputs(task: str, model, rng: np.random.Generator) -> list[np.ndarray]:
    """Deterministic, structured (not pure-noise) inputs of several shapes."""

    def page(h: int, w: int) -> np.ndarray:
        x = np.ones((1, 1, h, w), np.float32)
        for _ in range(int(rng.integers(5, 25))):
            y0, x0 = int(rng.integers(0, h - 8)), int(rng.integers(0, w - 30))
            x[0, 0, y0 : y0 + int(rng.integers(4, 12)), x0 : x0 + int(rng.integers(10, 60))] = rng.uniform(0, 0.4)
        return x

    if task == "recognition":
        h = model.cfg.input_height
        return [page(h, w) for w in (64, 160, 412, 1024)]
    if task == "classification":
        s = model.cfg.input_side
        return [page(s, s), page(s, s)]
    return [page(h, w) for h, w in ((256, 192), (640, 480), (1024, 768))]


def export_onnx(artifact_dir: str | Path, *, atol: float = 1e-3) -> dict:
    import onnxruntime as ort

    d = Path(artifact_dir)
    model, prov = _load(d)
    task = prov.task
    out_path = d / "model.onnx"
    example = torch.from_numpy(_test_inputs(task, model, np.random.default_rng(0))[0])
    dyn = {0: "batch"} if task == "classification" else {0: "batch", 2: "height", 3: "width"}
    if task == "recognition":
        dyn = {0: "batch", 3: "width"}
    tmp = out_path.with_suffix(".onnx.tmp")
    torch.onnx.export(
        model,
        (example,),
        str(tmp),
        input_names=["image"],
        output_names=["output"],
        dynamic_axes={"image": dyn},
        opset_version=OPSET,
        dynamo=False,
    )
    tmp.replace(out_path)
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    results = []
    passed = True
    for x in _test_inputs(task, model, np.random.default_rng(1)):
        with torch.no_grad():
            if task == "recognition":
                ref = model(torch.from_numpy(x), torch.tensor([x.shape[-1]])).numpy()  # packed path
            else:
                ref = model(torch.from_numpy(x)).numpy()
        got = sess.run(None, {"image": x})[0]
        diff = float(np.abs(ref - got).max())
        if task == "recognition":
            agree = bool((ref.argmax(-1) == got.argmax(-1)).all())
        elif task in ("detection", "table"):  # per-pixel sigmoid maps
            agree_frac = float(((ref > 0) == (got > 0)).mean())  # logit 0 == probability 0.5
            agree = agree_frac > 0.999
        else:
            agree = bool((ref.argmax(1) == got.argmax(1)).mean() > 0.999)
        ok = diff <= atol and agree
        passed &= ok
        results.append({"input_shape": list(x.shape), "max_abs_diff": diff, "decisions_agree": agree, "ok": ok})
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "task": task,
        "model_version": prov.model_version,
        "checkpoint_sha256": prov.checkpoint_sha256,
        "onnx_file": out_path.name,
        "onnx_sha256": sha256_file(out_path),
        "opset": OPSET,
        "onnxruntime": ort.__version__,
        "torch": torch.__version__,
        "tolerance_atol": atol,
        "cases": results,
        "passed": passed,
        "note": "recognizer exported without sequence packing; exact for unpadded inputs; "
        "parity verified at batch size 1 only (run one line per call)"
        if task == "recognition"
        else "",
    }
    atomic_write_json(d / "onnx_parity.json", report)
    return report
