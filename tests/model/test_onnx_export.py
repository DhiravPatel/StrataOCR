import json

import pytest

pytest.importorskip("onnxruntime")


def test_export_and_parity_for_trained_tiny_models(tiny_models):
    from strataocr.registry.onnx_export import export_onnx

    for key in ("rec", "det"):
        art = tiny_models[key].artifact_dir
        rep = export_onnx(art)
        assert rep["passed"], rep["cases"]
        assert (art / "model.onnx").is_file()
        saved = json.loads((art / "onnx_parity.json").read_text())
        assert saved["onnx_sha256"] == rep["onnx_sha256"] and saved["checkpoint_sha256"]
