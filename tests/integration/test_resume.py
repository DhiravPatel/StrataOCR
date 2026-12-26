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


def _stop_after(trainer, step):
    class StopAfter:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        @property
        def stop(self):
            return trainer.step >= step

    return StopAfter


def test_a_resumed_recognizer_keeps_the_result_of_its_best_checkpoint(tmp_path, tiny_lines_dataset, monkeypatch):
    """The best step lies before the stop: the exported model must still say how good it is and from which step."""
    cfg = RecognitionTrainConfig.model_validate({
        "experiment": {"name": "rec-best", "seed": 3, "output_dir": str(tmp_path / "exp"),
                       "artifact_root": str(tmp_path / "art"), "smoke_test": True},
        "model": {"channels": [8, 16, 24, 32], "hidden_size": 32, "sequence_layers": 1, "dropout": 0.0},
        "tokenizer": {"vocabulary": str(REPO / "configs/recognition/vocab-v1.json")},
        "data": {"train_manifest": str(tiny_lines_dataset), "validation_manifest": str(tiny_lines_dataset),
                 "batch_size": 8},
        "training": {"epochs": 3, "max_steps": 6, "warmup_steps": 1, "log_interval_steps": 100,
                     "eval_interval_steps": 3, "checkpoint_interval_steps": 3, "device": "cpu"},
    })
    real = rec_mod.RecognitionTrainer.validate

    def validate(self, max_batches=None):
        val = real(self, max_batches)
        val["strict"]["overall"]["cer"] = 0.1 if self.step == 3 else 0.2
        return val

    monkeypatch.setattr(rec_mod.RecognitionTrainer, "validate", validate)
    trainer = rec_mod.RecognitionTrainer(cfg, repo_root=REPO)
    with monkeypatch.context() as m:
        m.setattr(rec_mod, "_StopFlag", _stop_after(trainer, 3))
        first = trainer.train()
    assert first.status == "interrupted" and first.best_metric == 0.1
    resumed = rec_mod.RecognitionTrainer(cfg, repo_root=REPO, run_dir=first.run_dir).train(resume=True)
    assert resumed.status == "completed" and resumed.best_metric == 0.1 and resumed.validation == first.validation
    prov = json.loads((resumed.artifact_dir / "provenance.json").read_text("utf-8"))
    assert prov["evaluation"]["validation"]["strict"]["overall"]["cer"] == 0.1
    assert prov["training_summary"]["best_step"] == 3


def test_a_resumed_detector_keeps_the_result_of_its_best_checkpoint(tmp_path, tiny_pages_dataset, monkeypatch):
    """The layout, table and classification trainers share this code."""
    import strataocr.training.detection as det_mod

    cfg = det_mod.DetectionTrainConfig.model_validate({
        "experiment": {"name": "det-best", "seed": 3, "output_dir": str(tmp_path / "exp"),
                       "artifact_root": str(tmp_path / "art"), "smoke_test": True},
        "model": {"channels": [8, 8, 16, 16, 16], "fpn_channels": 16},
        "data": {"train_manifest": str(tiny_pages_dataset), "validation_manifest": str(tiny_pages_dataset),
                 "crop_size": 128, "batch_size": 2, "max_validation_pages": 1},
        "training": {"epochs": 3, "max_steps": 4, "warmup_steps": 1, "log_interval_steps": 100,
                     "eval_interval_steps": 2, "checkpoint_interval_steps": 2, "device": "cpu"},
        "evaluation": {"max_side": 320},
    })
    real = det_mod.DetectionTrainer.validate
    monkeypatch.setattr(det_mod.DetectionTrainer, "validate",
                        lambda self: {**real(self), "f_score": 0.9 if self.step == 2 else 0.5})
    trainer = det_mod.DetectionTrainer(cfg, repo_root=REPO)
    with monkeypatch.context() as m:
        m.setattr(det_mod, "_StopFlag", _stop_after(trainer, 2))
        first = trainer.train()
    assert first.status == "interrupted" and first.best_metric == 0.9 and first.validation["step"] == 2
    again = det_mod.DetectionTrainer(cfg, repo_root=REPO, run_dir=first.run_dir)
    resumed = again.train(resume=True)
    assert resumed.status == "completed" and resumed.validation == first.validation
    prov = json.loads((resumed.artifact_dir / "provenance.json").read_text("utf-8"))
    assert prov["evaluation"]["validation"]["f_score"] == 0.9 and prov["training_summary"]["best_step"] == 2
    # a run started before the result was stored still resumes
    (first.run_dir / "checkpoints" / "best_validation.json").unlink()
    again.best_validation = None
    again.load_state(first.run_dir / "checkpoints" / "last.pt")
    assert again.best_metric == 0.9 and again.best_validation is None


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
