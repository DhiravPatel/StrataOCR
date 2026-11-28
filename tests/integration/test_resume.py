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


def test_best_checkpoint_ties_prefer_later_step(tmp_path, monkeypatch):
    """With a saturated validation metric, the later checkpoint must be kept (RC1 classifier regression)."""
    from strataocr.training.detection import DetectionTrainer

    t = DetectionTrainer.__new__(DetectionTrainer)
    t.run_dir = tmp_path
    t.best_metric, t.best_validation, t.last_eval_step = None, None, -1
    t.model = type("M", (), {"state_dict": lambda self: {}})()
    saved = []
    monkeypatch.setattr("strataocr.training.detection.save_weights", lambda path, sd: saved.append(t.step))

    class _Tracker:
        def log(self, *a, **k):
            pass

    for step, f in ((250, 1.0), (500, 1.0), (744, 1.0)):
        t.step = step
        t.validate = lambda f=f: {"precision": f, "recall": f, "f_score": f, "small_text_recall": None}
        t._eval(_Tracker())
    assert t.best_validation["step"] == 744 and saved == [250, 500, 744]
