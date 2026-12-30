"""Recognition batches come in a few fixed shapes (each new shape costs memory for good on MPS)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from strataocr.core.device import TRAIN_SOFT_LIMIT, set_training_gpu_limit, trim_device_cache
from strataocr.recognition.inference import BATCH_ROWS, BATCH_WIDTHS, Recognizer, batch_shape
from strataocr.recognition.model import TIME_STRIDE, RecognizerConfig, StrataRecNet
from strataocr.recognition.tokenizer import build_standard_vocab


def _reader() -> Recognizer:
    tok = build_standard_vocab()
    torch.manual_seed(3)
    cfg = RecognizerConfig(vocab_size=len(tok), input_height=32, channels=[8, 8, 8, 8], hidden_size=16,
                           sequence_layers=1, dropout=0.0)
    return Recognizer(StrataRecNet(cfg), tok, None, "cpu", 1024)  # type: ignore[arg-type]


def test_every_batch_fits_and_few_shapes_exist():
    shapes = set()
    for rows in range(1, 65):
        for width in range(TIME_STRIDE, 1025, TIME_STRIDE):
            n, w = batch_shape(rows, width)
            assert n >= rows and w >= width and w % TIME_STRIDE == 0
            shapes.add((n, w))
    assert len(shapes) <= len(BATCH_ROWS) * len(BATCH_WIDTHS)
    assert batch_shape(65, 1025) == (128, 2048)


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_the_model_only_sees_fixed_shapes_and_padding_rows_are_not_returned(device, monkeypatch):
    """Empty rows only where a new shape costs memory: other devices would only spend time on them."""
    reader = _reader()
    seen = []
    forward = reader.model.forward
    reader.model.forward = lambda x, w=None: (seen.append(tuple(x.shape)), forward(x, w))[1]  # type: ignore
    reader.device = device
    monkeypatch.setattr(torch.Tensor, "to", lambda x, *a, **k: x)  # no GPU here, only its shapes
    rng = np.random.default_rng(0)
    for count in (1, 3, 9, 40, 70):
        images = [rng.integers(0, 255, (32, int(rng.integers(8, 400))), dtype=np.uint8) for _ in range(count)]
        assert len(reader.recognize(images, batch_size=64)) == count
    assert [s[0] for s in seen] == ([1, 3, 9, 40, 64, 6] if device == "cpu" else [8, 8, 16, 64, 64, 8])
    assert all(s[3] in BATCH_WIDTHS for s in seen)


def test_a_word_reads_the_same_alone_and_among_others():
    reader = _reader()
    rng = np.random.default_rng(1)
    word = rng.integers(0, 255, (32, 60), dtype=np.uint8)
    others = [rng.integers(0, 255, (32, 60), dtype=np.uint8) for _ in range(11)]
    alone, among = reader.recognize([word])[0], reader.recognize([word, *others])[0]
    assert alone.text == among.text and abs(alone.score - among.score) < 1e-5


def test_unused_device_memory_is_released_only_when_large(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 100)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append(1))
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 1100)
    assert not trim_device_cache("mps", 1000) and not trim_device_cache("cpu", 0) and not calls
    assert trim_device_cache("mps", 999) and calls == [1]


def test_training_sets_a_soft_gpu_limit_and_keeps_the_users_own(monkeypatch):
    name = "PYTORCH_MPS_LOW_WATERMARK_RATIO"
    monkeypatch.setenv(name, "0.7")
    set_training_gpu_limit()
    assert os.environ[name] == "0.7"
    monkeypatch.delenv(name)
    set_training_gpu_limit()
    assert 0 < float(os.environ[name]) < 1.4  # above 1.4 PyTorch's default would be stricter


@pytest.mark.parametrize(("task", "loader"), [
    (None, "config.load_train_config"), ("recognition", "config.load_train_config"),
    ("detection", "detection.load_detection_config"), ("layout", "layout.load_layout_config"),
    ("table", "tables.load_table_config"), ("classification", "classification.load_classification_config"),
])
def test_only_the_recognizer_trainer_gets_the_soft_gpu_limit(monkeypatch, tmp_path, task, loader):
    """The others were never measured with it, so they keep PyTorch's own limit."""
    from strataocr.cli.main import cmd_train

    name = "PYTORCH_MPS_LOW_WATERMARK_RATIO"
    monkeypatch.setenv(name, "")
    monkeypatch.delenv(name)
    limits = []

    def load(path):
        limits.append(os.environ.get(name))
        raise InterruptedError

    monkeypatch.setattr(f"strataocr.training.{loader}", load)
    config = tmp_path / "config.yaml"
    config.write_text(f"task: {task}" if task else "model: {}", encoding="utf-8")
    with pytest.raises(InterruptedError):
        cmd_train(SimpleNamespace(config=config))
    assert limits == [str(TRAIN_SOFT_LIMIT) if task in (None, "recognition") else None]


def test_a_trainer_empties_the_gpu_cache_rarely(monkeypatch):
    """Emptying deletes the compiled programs: a trainer above its limit for good must not do it at every log step."""
    from strataocr.training import recognition

    asked: list[int] = []
    trainer = SimpleNamespace(device="mps", step=0, _trimmed_at=None)
    full = True
    monkeypatch.setattr(recognition, "trim_device_cache", lambda *_: asked.append(trainer.step) or full)
    for trainer.step in range(50, 6001, 50):
        recognition.RecognitionTrainer._trim_gpu_memory(trainer)
    assert asked == [50, 2050, 4050]
    asked.clear()
    full, trainer._trimmed_at = False, None  # below the limit: only looking costs nothing
    for trainer.step in (50, 100, 150):
        recognition.RecognitionTrainer._trim_gpu_memory(trainer)
    assert asked == [50, 100, 150]


def test_training_batches_come_in_few_widths():
    from strataocr.training.data import batch_width

    widths = {batch_width(w) for w in range(1, 1025)}
    assert len(widths) == 32 and max(widths) == 1024 and all(w % TIME_STRIDE == 0 for w in widths)
    assert all(0 <= batch_width(w) - w < 64 for w in range(1, 1025))


def test_collated_lines_are_padded_with_white_to_the_batch_width():
    from strataocr.training.data import PAD_VALUE, LineSample, collate_lines

    def line(width):
        return LineSample(image=np.zeros((48, width), np.float32), target=[1], text="a", language="en", id=str(width))

    batch = collate_lines([line(30), line(70)])
    assert batch.images.shape == (2, 1, 48, 80) and batch.widths.tolist() == [30, 70]
    assert (batch.images[0, 0, :, 30:] == PAD_VALUE).all() and (batch.images[1, 0, :, 70:] == PAD_VALUE).all()
