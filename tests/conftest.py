from __future__ import annotations

from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]


def write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


@pytest.fixture(scope="session")
def tiny_lines_dataset(tmp_path_factory) -> Path:
    """Small multi-script synthetic dataset generated with the real generator (session-cached)."""
    from strataocr.synthetic.lines import LinesConfig, generate_lines

    out = tmp_path_factory.mktemp("data") / "tiny-lines"
    cfg = LinesConfig.model_validate(
        {
            "seed": 11,
            "dataset": {"id": "tiny-lines", "name": "tiny", "description": "test fixture"},
            "output_dir": str(out),
            "languages": {"en": 2, "hi": 1, "gu": 1, "ta": 1},
            "splits": {"train": 48, "validation": 12, "test": 12},
            "text": {"min_words": 1, "max_words": 3, "mix_prob": 0.1},
            "degradation": {"probability": 0.3, "max_ops": 1},
            "workers": 1,
        }
    )
    return generate_lines(cfg, overwrite=True)


@pytest.fixture()
def copy_dataset(tmp_path, tiny_lines_dataset):
    """Mutable copy of the tiny dataset for corruption tests."""
    import shutil

    dst = tmp_path / "ds"
    shutil.copytree(tiny_lines_dataset.parent, dst)
    return dst / "manifest.yaml"


@pytest.fixture(scope="session")
def tiny_pages_dataset(tmp_path_factory) -> Path:
    from strataocr.synthetic.pages import PagesConfig, generate_pages

    out = tmp_path_factory.mktemp("pages") / "tiny-pages"
    cfg = PagesConfig.model_validate(
        {
            "seed": 5,
            "dataset": {"id": "tiny-pages", "name": "tiny", "description": "fixture"},
            "output_dir": str(out),
            "languages": {"en": 2, "hi": 1, "ta": 1},
            "splits": {"train": 6, "validation": 2, "test": 3},
            "workers": 1,
        }
    )
    return generate_pages(cfg, overwrite=True)


@pytest.fixture(scope="session")
def tiny_models(tmp_path_factory, tiny_lines_dataset, tiny_pages_dataset):
    """Really train (a few steps) tiny recognizer + detector artifacts and register/activate them."""
    from strataocr.registry.model_card import write_model_card
    from strataocr.registry.registry import ModelRegistry
    from strataocr.training.config import RecognitionTrainConfig
    from strataocr.training.detection import DetectionTrainConfig, DetectionTrainer
    from strataocr.training.recognition import RecognitionTrainer

    root = tmp_path_factory.mktemp("models")
    art = root / "artifacts"
    rec_cfg = RecognitionTrainConfig.model_validate(
        {
            "experiment": {
                "name": "rec-tiny",
                "seed": 1,
                "output_dir": str(root / "exp"),
                "artifact_root": str(art),
                "smoke_test": True,
            },
            "model": {"channels": [8, 16, 24, 32], "hidden_size": 32, "sequence_layers": 1, "dropout": 0.0},
            "tokenizer": {"vocabulary": str(REPO / "configs/recognition/vocab-v1.json")},
            "data": {
                "train_manifest": str(tiny_lines_dataset),
                "validation_manifest": str(tiny_lines_dataset),
                "batch_size": 8,
            },
            "training": {
                "epochs": 1,
                "max_steps": 4,
                "warmup_steps": 1,
                "log_interval_steps": 2,
                "eval_interval_steps": 4,
                "checkpoint_interval_steps": 2,
                "device": "cpu",
            },
        }
    )
    rec = RecognitionTrainer(rec_cfg, repo_root=REPO).train()
    det_cfg = DetectionTrainConfig.model_validate(
        {
            "experiment": {
                "name": "det-tiny",
                "seed": 1,
                "output_dir": str(root / "exp"),
                "artifact_root": str(art),
                "smoke_test": True,
            },
            "model": {"channels": [8, 16, 24, 32, 48], "fpn_channels": 16},
            "data": {
                "train_manifest": str(tiny_pages_dataset),
                "validation_manifest": str(tiny_pages_dataset),
                "batch_size": 2,
                "crop_size": 256,
                "max_validation_pages": 2,
            },
            "training": {
                "epochs": 1,
                "max_steps": 3,
                "warmup_steps": 1,
                "log_interval_steps": 1,
                "eval_interval_steps": 3,
                "checkpoint_interval_steps": 3,
                "device": "cpu",
            },
        }
    )
    det = DetectionTrainer(det_cfg, repo_root=REPO).train()
    reg = ModelRegistry(art)
    for a in (rec.artifact_dir, det.artifact_dir):
        write_model_card(a)
        e = reg.register(a)
        reg.activate(e["family"], e["version"])
    return {"artifacts": art, "rec": rec, "det": det, "rec_cfg": rec_cfg}
