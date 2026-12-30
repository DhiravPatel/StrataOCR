"""Language shares of an epoch: exact, reproducible, fair within a language, and nothing changes without them."""

import hashlib
import os
import subprocess
import sys
from collections import Counter

import pytest
import torch
from pydantic import ValidationError

import strataocr.training.recognition as rec_mod
from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_json
from strataocr.recognition.tokenizer import build_standard_vocab
from strataocr.training.config import DataCfg, RecognitionTrainConfig, load_train_config
from strataocr.training.data import BucketBatchSampler, LanguageShares
from strataocr.training.recognition import RecognitionTrainer

LANGUAGES = ["en"] * 50 + ["hi"] * 30 + ["ta"] * 20
WIDTHS = [16 + (i * 37) % 200 for i in range(100)]


def _cfg(shares) -> DataCfg:
    return DataCfg(train_manifest="a", validation_manifest="b", language_shares=shares)


def test_quotas_are_exact_and_the_others_share_the_rest():
    assert LanguageShares(LANGUAGES, {"ta": 0.39}, 1).quotas == {"en": 38, "hi": 23, "ta": 39}  # 38.125, 22.875, 39
    assert LanguageShares(LANGUAGES, {"en": 0.1, "hi": 0.2, "ta": 0.7}, 1).quotas == {"en": 10, "hi": 20, "ta": 70}
    thirds = LanguageShares(LANGUAGES, dict.fromkeys(("en", "hi", "ta"), 1 / 3), 1)
    assert sum(thirds.quotas.values()) == len(thirds) == 100
    counts = {"en": 1_000_000, "hi": 600_000, "ta": 400_000}
    for off in (-9e-7, 0.0, 9e-7):  # shares written with few digits do not add up to exactly 1
        quotas = LanguageShares._quotas(counts, {"en": 0.5, "hi": 0.3, "ta": 0.2 + off})
        assert sum(quotas.values()) == 2_000_000
        assert abs(quotas["ta"] - 400_000) <= 2


def test_samples_of_a_language_take_turns_over_epochs():
    shares = LanguageShares(LANGUAGES, {"ta": 0.5}, 7)
    seen: Counter = Counter()
    for epoch in range(4):
        drawn = shares(epoch)
        assert len(drawn) == 100
        assert Counter(LANGUAGES[i] for i in drawn) == shares.quotas
        seen.update(drawn)
        for language in ("en", "hi", "ta"):  # never two draws ahead of another sample of the language
            times = [seen[i] for i in range(100) if LANGUAGES[i] == language]
            assert max(times) - min(times) <= 1
    assert shares(0) != shares(1)
    assert LanguageShares(LANGUAGES, {"ta": 0.5}, 7)(3) == shares(3)  # a resumed run needs no earlier epoch
    assert LanguageShares(LANGUAGES, {"ta": 0.5}, 8)(3) != shares(3)


def test_batches_hold_the_drawn_samples():
    shares = LanguageShares(LANGUAGES, {"ta": 0.5}, 7)
    sampler = BucketBatchSampler(WIDTHS, 8, 7, draw=shares)
    sampler.set_epoch(2)
    batches = list(sampler)
    assert len(batches) == len(sampler)
    assert sorted(i for b in batches for i in b) == sorted(shares(2))
    assert batches == list(sampler)


def test_order_is_the_same_in_every_process():
    code = ("import hashlib; from strataocr.training.data import LanguageShares as L;"
            "s = L(['en'] * 50 + ['hi'] * 30 + ['ta'] * 20, {'ta': 0.4, 'en': 0.35}, 3);"
            "print(hashlib.sha256(repr([s(e) for e in range(3)]).encode()).hexdigest())")
    digests = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                              env={**os.environ, "PYTHONHASHSEED": seed}).stdout.strip() for seed in ("0", "1")}
    here = LanguageShares(LANGUAGES, {"en": 0.35, "ta": 0.4}, 3)  # the order of the names in the config is no matter
    assert digests == {hashlib.sha256(repr([here(e) for e in range(3)]).encode()).hexdigest()}


@pytest.mark.parametrize("shares", [{}, {"en": 0.0}, {"en": -0.1}, {"en": 1.2}, {"en": 0.6, "hi": 0.5},
                                    {"en": float("nan")}])
def test_bad_shares_are_rejected_by_the_config(shares):
    with pytest.raises(ValidationError):
        _cfg(shares)


@pytest.mark.parametrize(("shares", "message"), [
    ({"bn": 0.1}, "without training samples"),
    ({"en": 0.5, "hi": 0.5}, "leave nothing"),
    ({"en": 0.5, "hi": 0.2, "ta": 0.2}, "add up to 1"),
])
def test_shares_that_do_not_fit_the_data_are_rejected(shares, message):
    with pytest.raises(ValidationFailed, match=message):
        LanguageShares(LANGUAGES, shares, 1)


def test_config_hash_is_unchanged_without_shares():
    """The hash decides whether a run may resume; this is the one its run of 2026-12-26 was started with."""
    dump = load_train_config("configs/recognition/v20-wide.yaml").model_dump(mode="json")
    assert "language_shares" not in dump["data"]
    assert sha256_json(dump) == "4ef15c5c61e043fdcdf9695eb91cc4c7e9140fa79938b67a7310f59e6c1c93fe"
    assert _cfg({"en": 0.2}).model_dump()["language_shares"] == {"en": 0.2}


def _trainer(root, manifest, shares, epochs=1, dropout=0.1):
    vocab = root / "vocab.json"
    root.mkdir()
    build_standard_vocab().save(vocab)
    cfg = RecognitionTrainConfig.model_validate({
        "experiment": {"name": "shares", "seed": 5, "output_dir": str(root / "exp"),
                       "artifact_root": str(root / "artifacts"), "smoke_test": True},
        "model": {"version": "0.0.1", "input_height": 32, "max_width": 256, "channels": [8, 8, 8, 8],
                  "hidden_size": 16, "sequence_layers": 1, "dropout": dropout},
        "tokenizer": {"vocabulary": str(vocab)},
        "data": {"train_manifest": str(manifest), "validation_manifest": str(manifest), "batch_size": 4,
                 **({"language_shares": shares} if shares else {})},
        "training": {"epochs": epochs, "device": "cpu"},
    })
    return RecognitionTrainer(cfg, repo_root=root)


def _train(root, manifest, shares):
    trainer = _trainer(root, manifest, shares)
    return trainer, trainer.train()


def test_trainer_uses_and_records_the_shares(tmp_path, tiny_lines_dataset):
    plain, _ = _train(tmp_path / "plain", tiny_lines_dataset, None)
    assert plain.shares is None
    languages = Counter(r.language for r in plain.train_ds.parts[0].records)
    first = min(languages)
    shares = {first: 1.0} if len(languages) == 1 else {first: 0.5}
    trainer, result = _train(tmp_path / "shares", tiny_lines_dataset, shares)
    assert result.status == "completed"
    assert result.steps == trainer.total_steps == plain.total_steps
    assert trainer.shares.quotas[first] == round(shares[first] * len(trainer.train_ds))
    assert '"language_shares"' in (trainer.run_dir / "events.jsonl").read_text(encoding="utf-8")


def test_a_run_with_shares_resumes_to_the_same_weights(tmp_path, tiny_lines_dataset, monkeypatch):
    """Stopped inside the second epoch, whose draw goes on from the first one. No dropout: a new loader takes a random
    number, so its masks differ after any resume."""
    whole = _trainer(tmp_path / "whole", tiny_lines_dataset, {"ta": 0.5}, epochs=2, dropout=0.0)
    assert whole.train().status == "completed"
    stop_at = whole.total_steps // 2 + 3
    stopped = _trainer(tmp_path / "parts", tiny_lines_dataset, {"ta": 0.5}, epochs=2, dropout=0.0)

    class StopFlag:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        @property
        def stop(self):
            return stopped.step >= stop_at

    with monkeypatch.context() as m:
        m.setattr(rec_mod, "_StopFlag", StopFlag)
        first = stopped.train()
    assert first.status == "interrupted" and first.steps == stop_at and stopped.epoch == 1
    resumed = RecognitionTrainer(stopped.cfg, repo_root=tmp_path / "parts", run_dir=first.run_dir)
    assert resumed.train(resume=True).steps == whole.total_steps
    weights = whole.model.state_dict()
    assert all(torch.equal(v, weights[k]) for k, v in resumed.model.state_dict().items())
