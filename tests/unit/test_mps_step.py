"""Queued training steps on MPS must do what the plain step does, and never move the weights on a bad step."""

from __future__ import annotations

import copy
import json
import math

import pytest
import torch
from torch import nn

import strataocr.training.recognition as rec_mod
from strataocr.training.config import RecognitionTrainConfig
from strataocr.training.mps_step import MetalCTCLoss, QueuedAdamW
from tests.conftest import REPO

mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")


@mps
def test_ctc_equals_pytorch_including_impossible_and_empty_targets():
    torch.manual_seed(0)
    x = torch.randn(20, 6, 9) * 3
    steps = torch.tensor([20, 3, 12, 20, 1, 7])
    lengths = torch.tensor([6, 5, 0, 9, 1, 3])  # sample 1 cannot fit: infinite loss, zeroed
    targets = torch.randint(1, 4, (int(lengths.sum()),))
    results = []
    for dev, loss_fn in (("cpu", nn.CTCLoss(blank=0, zero_infinity=True)), ("mps", MetalCTCLoss(0))):
        logits = x.to(dev, copy=True).requires_grad_()
        loss = loss_fn(logits.log_softmax(-1), targets, steps, lengths)
        loss.backward()
        results.append((loss.detach().cpu(), logits.grad.cpu()))
    assert torch.allclose(results[0][0], results[1][0], rtol=1e-5)
    assert torch.allclose(results[0][1], results[1][1], atol=1e-5)
    assert not results[1][1][:, 1].any()


@mps
def test_ctc_refuses_lengths_that_do_not_fit():
    lp = torch.zeros(4, 2, 5, device="mps").log_softmax(-1)
    ctc = MetalCTCLoss(0)
    with pytest.raises(ValueError):
        ctc(lp, torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([1, 2]))
    with pytest.raises(ValueError):
        ctc(lp, torch.tensor([1, 2]), torch.tensor([4, 4]), torch.tensor([1, 2]))
    with pytest.raises(ValueError):
        ctc(lp, torch.tensor([1, 2, 5]), torch.tensor([4, 4]), torch.tensor([1, 2]))


def _nets():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(6, 40), nn.Tanh(), nn.Linear(40, 3)).to("mps")
    return net, copy.deepcopy(net)


def _backward(net, k: int, scale: float = 1.0):
    x = torch.randn(8, 6, generator=torch.Generator().manual_seed(k)).to("mps")
    loss = (net(x) ** 2).sum() * scale
    loss.backward()
    return loss


@mps
def test_optimizer_equals_clipping_and_adamw_and_exchanges_checkpoints():
    a, b = _nets()
    plain = torch.optim.AdamW(a.parameters(), lr=1e-2, weight_decay=1e-2)
    queued = QueuedAdamW(b.parameters(), lr=1e-2, weight_decay=1e-2)
    for k in range(12):
        if k == 6:  # each continues from the other's checkpoint
            sa, sb = copy.deepcopy(plain.state_dict()), copy.deepcopy(queued.state_dict())
            assert sa["param_groups"] == sb["param_groups"]
            for i, s in sa["state"].items():
                assert list(s) == list(sb["state"][i]) and torch.equal(s["step"], sb["state"][i]["step"])
                assert s["step"].device == sb["state"][i]["step"].device
            plain.load_state_dict(sb)
            queued.load_state_dict(sa)
        _backward(a, k)
        norm = nn.utils.clip_grad_norm_(a.parameters(), 1.0)
        plain.step()
        loss = _backward(b, k)
        got = queued.step(loss=loss, max_norm=1.0).read()
        assert got == pytest.approx((loss.item(), norm.item()), rel=1e-4)
        plain.zero_grad()
        queued.zero_grad()
    for p, q in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.allclose(p, q, atol=1e-5)


@mps
@pytest.mark.parametrize("bad", ["loss", "gradient"])
def test_a_non_finite_step_changes_nothing(bad):
    net, _ = _nets()
    opt = QueuedAdamW(net.parameters(), lr=1e-2, weight_decay=1e-2)
    opt.step(loss=_backward(net, 0), max_norm=1.0)
    opt.zero_grad()
    before = [p.detach().clone() for p in net.parameters()]
    state = copy.deepcopy(opt.state_dict())
    loss = _backward(net, 1)
    if bad == "loss":
        loss = loss * math.nan
    else:
        net[0].weight.grad[0, 0] = math.inf
    values = opt.step(loss=loss, max_norm=1.0).read()
    opt.uncount()
    assert not all(math.isfinite(v) for v in values)
    assert all(torch.equal(p, q) for p, q in zip(net.parameters(), before, strict=True))
    for i, s in opt.state_dict()["state"].items():
        assert all(torch.equal(s[k], state["state"][i][k]) for k in s)


def test_stepping_the_schedule_back_restores_it():
    p = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=0.5)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 1 / (k + 1))
    for _ in range(3):
        opt.step()
        sched.step()
    state = {k: copy.copy(v) for k, v in sched.state_dict().items()}
    sched.step()
    rec_mod._step_back(sched)
    assert sched.state_dict() == state and opt.param_groups[0]["lr"] == pytest.approx(0.5 / 4)


def _config(tmp_path, dataset, device: str, **training) -> RecognitionTrainConfig:
    return RecognitionTrainConfig.model_validate({
        "experiment": {"name": "rec-queued", "seed": 3, "output_dir": str(tmp_path / "exp"),
                       "artifact_root": str(tmp_path / "art"), "smoke_test": True},
        "model": {"channels": [8, 16, 24, 32], "hidden_size": 32, "sequence_layers": 1, "dropout": 0.0},
        "tokenizer": {"vocabulary": str(REPO / "configs/recognition/vocab-v1.json")},
        "data": {"train_manifest": str(dataset), "validation_manifest": str(dataset), "batch_size": 8},
        "training": {"epochs": 20, "max_steps": 8, "warmup_steps": 1, "log_interval_steps": 4,
                     "eval_interval_steps": 100, "checkpoint_interval_steps": 100, "device": device, **training},
    })


def _events(run_dir) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]


def _spoil(trainer, calls: set[int]) -> None:
    """Make the loss of these calls NaN."""
    real, seen = trainer._loss, [0]

    def loss(batch):
        seen[0] += 1
        return real(batch) * (math.nan if seen[0] in calls else 1.0)

    trainer._loss = loss


@mps
@pytest.mark.parametrize("bad", [{2}, {4}, {4, 5}, {8}])
def test_training_drops_bad_steps_and_still_takes_all_steps(tmp_path, tiny_lines_dataset, bad):
    ends = {}
    for device in ("cpu", "mps"):
        cfg = _config(tmp_path / device, tiny_lines_dataset, device)
        trainer = rec_mod.RecognitionTrainer(cfg, repo_root=REPO)
        _spoil(trainer, bad)
        result = trainer.train()
        assert result.status == "completed" and result.steps == 8 and trainer.nonfinite == len(bad)
        assert all(torch.isfinite(v).all() for v in trainer.model.state_dict().values())
        assert float(trainer.opt.state_dict()["state"][0]["step"]) == 8
        events = [(e["event"], e["step"], tuple(e["ids"])) for e in _events(result.run_dir)
                  if e["event"] == "nonfinite_loss"]
        ends[device] = (events, trainer.sched.state_dict()["last_epoch"], trainer.batch_in_epoch, trainer.epoch)
    assert ends["cpu"] == ends["mps"]


@mps
def test_training_gives_up_after_too_many_bad_steps(tmp_path, tiny_lines_dataset):
    trainer = rec_mod.RecognitionTrainer(
        _config(tmp_path, tiny_lines_dataset, "mps", max_nonfinite_steps=1), repo_root=REPO)
    _spoil(trainer, {2, 3})
    assert trainer.train().status == "failed_nonfinite" and trainer.nonfinite == 2


@mps
def test_failed_gpu_work_stops_training_before_anything_is_logged_or_saved(tmp_path, tiny_lines_dataset):
    """A verdict cannot tell: PyTorch raises errors of queued work only at a blocking wait."""
    trainer = rec_mod.RecognitionTrainer(_config(tmp_path, tiny_lines_dataset, "mps"), repo_root=REPO)
    real, seen = trainer._loss, [0]
    four, inside, outside = torch.zeros(4, device="mps"), *(torch.tensor([k], device="mps") for k in (0, 77))

    def loss(batch):
        seen[0] += 1
        return real(batch) + four[outside if seen[0] == 2 else inside].sum()

    trainer._loss = loss
    with pytest.raises(RuntimeError, match="out of bounds"):
        trainer.train()
    assert seen[0] == 4 and not (trainer.run_dir / "metrics.jsonl").exists()  # the log step is step 4
    assert not (trainer.run_dir / "checkpoints" / "last.pt").exists()


@mps
def test_a_checkpoint_of_the_plain_step_resumes_with_the_queued_one(tmp_path, tiny_lines_dataset, monkeypatch):
    """The stop and the plain optimizer stand for a run started before queued steps existed."""
    cfg = _config(tmp_path, tiny_lines_dataset, "mps")
    build = rec_mod.RecognitionTrainer.build
    trainer = rec_mod.RecognitionTrainer(cfg, repo_root=REPO)

    def plain_build(self):
        build(self)
        self.queued = False
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.training.learning_rate,
                                     weight_decay=cfg.training.weight_decay)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, rec_mod._lr_lambda(cfg, self.total_steps))

    class StopAt3:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        @property
        def stop(self):
            return trainer.step >= 3

    monkeypatch.setattr(rec_mod.RecognitionTrainer, "build", plain_build)
    monkeypatch.setattr(rec_mod, "_StopFlag", StopAt3)
    first = trainer.train()
    assert first.status == "interrupted" and first.steps == 3
    monkeypatch.undo()
    second = rec_mod.RecognitionTrainer(cfg, repo_root=REPO, run_dir=first.run_dir)
    result = second.train(resume=True)
    assert second.queued and result.status == "completed" and result.steps == 8
    assert float(second.opt.state_dict()["state"][0]["step"]) == 8
