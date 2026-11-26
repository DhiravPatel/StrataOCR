import json

import strataocr.training.recognition as rec_mod
from strataocr.training.config import RecognitionTrainConfig
from tests.conftest import REPO


def test_interrupt_then_resume_completes(tmp_path, tiny_lines_dataset, monkeypatch):
    cfg = RecognitionTrainConfig.model_validate({
        "experiment": {"name": "rec-resume", "seed": 3, "output_dir": str(tmp_path / "exp"),
                       "artifact_root": str(tmp_path / "art"), "smoke_test": True},
        "model": {"channels": [8, 16, 24, 32], "hidden_size": 32, "sequence_layers": 1, "dropout": 0.0},
        "tokenizer": {"vocabulary": str(REPO / "configs/recognition/vocab-v1.json")},
        "data": {"train_manifest": str(tiny_lines_dataset), "validation_manifest": str(tiny_lines_dataset),
                 "batch_size": 8},
        "training": {"epochs": 3, "max_steps": 8, "warmup_steps": 1, "log_interval_steps": 100,
                     "eval_interval_steps": 100, "checkpoint_interval_steps": 100, "device": "cpu"},
    })
    trainer = rec_mod.RecognitionTrainer(cfg, repo_root=REPO)

    class StopAt3:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        @property
        def stop(self):  # simulates SIGINT arriving after step 3
            return trainer.step >= 3

    monkeypatch.setattr(rec_mod, "_StopFlag", StopAt3)
    first = trainer.train()
    assert first.status == "interrupted" and first.steps == 3 and first.artifact_dir is None
    monkeypatch.undo()

    resumed = rec_mod.RecognitionTrainer(cfg, repo_root=REPO, run_dir=first.run_dir).train(resume=True)
    assert resumed.status == "completed" and resumed.steps == 8
    events = [json.loads(line)["event"] for line in (first.run_dir / "events.jsonl").read_text().splitlines()]
    assert "resumed" in events
    assert (resumed.artifact_dir / "provenance.json").is_file()
