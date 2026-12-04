"""CLI exit codes (spec v2 §18): 0 ok, 1 runtime error, 2 usage error, 3 validation failure, 4 partial success."""

import numpy as np
import pytest
from PIL import Image

from strataocr.cli.main import main
from strataocr.core.errors import (
    InputRejected,
    IntegrityError,
    LicenseRejected,
    LimitExceeded,
    ModelUnavailable,
    NotFound,
    ProvenanceError,
    UsageError,
    ValidationFailed,
    exit_code,
)


@pytest.mark.parametrize(("exc", "code"), [
    (UsageError, 2), (ValidationFailed, 3), (LicenseRejected, 3), (ProvenanceError, 3), (IntegrityError, 3),
    (InputRejected, 3), (LimitExceeded, 3), (ModelUnavailable, 1), (NotFound, 1),
])
def test_error_class_maps_to_exit_code(exc, code):
    assert exit_code(exc("x")) == code


def test_usage_and_validation_exit_codes(tmp_path):
    with pytest.raises(SystemExit) as e:
        main(["no-such-command"])
    assert e.value.code == 2  # argparse usage error
    assert main(["serve", "--host", "0.0.0.0"]) == 2
    bad = tmp_path / "manifest.yaml"
    bad.write_text("not: a manifest\n", encoding="utf-8")
    assert main(["dataset", "validate", str(bad)]) == 3


def test_batch_partial_success_is_4_and_total_failure_is_1(tmp_path, monkeypatch):
    from strataocr.pipeline import ocr

    class FakePipe:
        def process_image_file(self, f):
            if "bad" in f.name:
                raise InputRejected("malformed image")
            return type("R", (), {"model_dump_json": lambda self, indent=2: "{}"})()

    monkeypatch.setattr(ocr.OCRPipeline, "from_registry", classmethod(lambda cls, *a, **k: FakePipe()))
    inp = tmp_path / "in"
    inp.mkdir()
    Image.fromarray(np.full((20, 20), 255, np.uint8)).save(inp / "good.png")
    (inp / "bad.png").write_bytes(b"not an image")
    assert main(["batch", str(inp), str(tmp_path / "out")]) == 4
    (inp / "good.png").unlink()
    assert main(["batch", str(inp), str(tmp_path / "out2")]) == 1
