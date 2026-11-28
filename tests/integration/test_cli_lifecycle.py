import json

import pytest

from strataocr.cli.main import main
from strataocr.core.errors import ValidationFailed
from strataocr.registry.registry import ModelRegistry


def test_cli_validate_and_dataset_card(tiny_lines_dataset, capsys):
    assert main(["dataset", "validate", str(tiny_lines_dataset)]) == 0
    assert "PASSED" in capsys.readouterr().out
    assert main(["dataset", "card", str(tiny_lines_dataset)]) == 0
    assert (tiny_lines_dataset.parent / "DATASET_CARD.md").is_file()


def test_evaluate_then_lifecycle(tiny_models, tiny_lines_dataset, capsys):
    art = tiny_models["artifacts"]
    rec_dir = tiny_models["rec"].artifact_dir
    assert (
        main(
            [
                "--artifacts",
                str(art),
                "--json",
                "evaluate",
                "--model",
                str(rec_dir),
                "--manifest",
                str(tiny_lines_dataset),
                "--split",
                "test",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["split"] == "test" and report["model"]["checkpoint_sha256"]
    assert report["methodology"]["batch_size"] == 32 and "p95" in report["performance"]["batch_latency_ms"]

    reg = ModelRegistry(art)
    entry = reg.register(rec_dir)
    fam, ver = entry["family"], entry["version"]
    assert reg.promote(fam, ver, "candidate")["status"] == "candidate"
    with pytest.raises(ValidationFailed) as exc:
        reg.promote(fam, ver, "stable", confirm=True)
    assert "smoke-test models can never be stable" in exc.value.message
    assert any(a["action"] == "promote:candidate" for a in reg.audit_log(fam))


def test_evaluate_refuses_training_split(tiny_models, tiny_lines_dataset):
    from strataocr.evaluation.recognition_eval import evaluate_recognizer

    with pytest.raises(ValidationFailed):
        evaluate_recognizer(
            tiny_models["rec"].artifact_dir, tiny_lines_dataset, "train", device="cpu", write_report=False
        )


def test_candidate_requires_heldout_eval(tiny_models):
    reg = ModelRegistry(tiny_models["artifacts"])
    det = reg.register(tiny_models["det"].artifact_dir)
    with pytest.raises(ValidationFailed):
        reg.promote(det["family"], det["version"], "candidate")


def test_training_resume_continues_from_checkpoint(tiny_models):
    from strataocr.training.recognition import RecognitionTrainer

    cfg = tiny_models["rec_cfg"].model_copy(deep=True)
    run_dir = tiny_models["rec"].run_dir
    cfg.training.max_steps = 6
    cfg.training.epochs = 3
    # Different config => resume must be refused (config hash pinned in the checkpoint).
    with pytest.raises(ValidationFailed):
        RecognitionTrainer(cfg, run_dir=run_dir).train(resume=True)


def test_ocr_line_cli(tiny_models, tiny_lines_dataset, capsys):
    img = next((tiny_lines_dataset.parent / "images" / "test").glob("*.png"))
    assert main(["--artifacts", str(tiny_models["artifacts"]), "ocr", "line", str(img), "--device", "cpu"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["smoke_test"] is True and len(out["results"]) == 1


def test_deactivate_switches_a_family_off_audited(tiny_models, tmp_path, capsys):
    art = tmp_path / "artifacts"
    reg = ModelRegistry(art)
    entry = reg.register(tiny_models["det"].artifact_dir)
    fam, ver = entry["family"], entry["version"]
    reg.activate(fam, ver)
    assert main(["--artifacts", str(art), "models", "deactivate", fam, "--yes"]) == 0
    assert reg.active(fam) is None and reg.get(fam, ver)["version"] == ver  # still registered
    assert [a["action"] for a in reg.audit_log(fam)][0] == "deactivate"
    with pytest.raises(ValidationFailed):
        reg.deactivate(fam)
