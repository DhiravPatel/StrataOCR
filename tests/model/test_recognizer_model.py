"""Model-level tests: shapes, gradients, CTC, decoding, checkpoint round-trip, overfit, backends."""

import math
from datetime import UTC, datetime

import numpy as np
import pytest
import torch

from strataocr.core.errors import IntegrityError, ProvenanceError
from strataocr.recognition.decode import beam_decode, greedy_decode
from strataocr.recognition.model import RecognizerConfig, StrataRecNet, count_parameters
from strataocr.recognition.tokenizer import build_standard_vocab
from strataocr.registry.checkpoint import export_artifact, load_artifact, load_training_state, save_training_state

TOK = build_standard_vocab()
SMALL = dict(channels=[8, 16, 24, 32], hidden_size=32, sequence_layers=1, dropout=0.0)


def small_model(seed=0, **kw):
    torch.manual_seed(seed)
    return StrataRecNet(RecognizerConfig(vocab_size=len(TOK), **{**SMALL, **kw}))


def test_forward_shapes_and_lengths():
    m = small_model().eval()
    x = torch.rand(3, 1, 48, 200)
    widths = torch.tensor([200, 120, 37])
    out = m(x, widths)
    assert out.shape == (50, 3, len(TOK))
    assert torch.allclose(out.exp().sum(-1), torch.ones(50, 3), atol=1e-4)
    assert StrataRecNet.output_lengths(widths).tolist() == [50, 30, 9]


def test_packing_makes_outputs_independent_of_padding_amount():
    """With true widths, extra right padding must not change outputs inside the true length."""
    m = small_model().eval()
    x = torch.rand(1, 1, 48, 100)
    short = torch.ones(1, 1, 48, 200)
    long = torch.ones(1, 1, 48, 400)
    short[..., :100] = x
    long[..., :100] = x
    w = torch.tensor([100])
    assert torch.allclose(m(short, w)[:25], m(long, w)[:25], atol=1e-5)
    # Without lengths the backward LSTM runs over padding, so outputs differ: packing is doing real work.
    assert not torch.allclose(m(short)[:25], m(long)[:25], atol=1e-5)


def test_input_height_validation():
    with pytest.raises(ValueError):
        StrataRecNet(RecognizerConfig(vocab_size=10, input_height=40))


def test_gradients_reach_every_parameter():
    m = small_model()
    x = torch.rand(2, 1, 48, 160)
    w = torch.tensor([160, 100])
    lp = m(x, w)
    tgt = torch.tensor(TOK.encode("abc") + TOK.encode("de"))
    loss = torch.nn.functional.ctc_loss(lp, tgt, StrataRecNet.output_lengths(w), torch.tensor([3, 2]))
    loss.backward()
    assert math.isfinite(loss.item())
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_random_init_is_seeded_and_not_pretrained():
    a, b, c = small_model(1), small_model(1), small_model(2)
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert any(not torch.equal(sa[k], sc[k]) for k in sa if sa[k].dtype.is_floating_point)


def _peaked(seq, vocab, t_per=2):
    T = len(seq) * t_per
    lp = torch.full((T, 1, vocab), -20.0)
    for i, k in enumerate(seq):
        lp[i * t_per, 0, k] = 0.0
        lp[i * t_per + 1, 0, 0] = 0.0
    return lp


def test_greedy_and_beam_decode_collapse_repeats():
    ids = TOK.encode("aab")
    lp = _peaked(ids, len(TOK))
    lens = torch.tensor([lp.shape[0]])
    assert greedy_decode(lp, lens, TOK)[0].text == "aab"
    assert beam_decode(lp, lens, TOK, 4)[0].text == "aab"
    # Repeated frames without blank collapse to one symbol.
    lp2 = torch.full((4, 1, len(TOK)), -20.0)
    for t in range(4):
        lp2[t, 0, ids[0]] = 0.0
    d = greedy_decode(lp2, torch.tensor([4]), TOK)[0]
    assert d.text == "a" and 0.99 < d.score <= 1.0


def _provenance_fields(model):
    return {
        "model_name": "test",
        "model_family": "strataocr-recognition-ctc",
        "model_version": "0.0.1+test",
        "task": "recognition",
        "track": "strataocr-scratch",
        "architecture": "strata-rec-ctc",
        "architecture_version": "0.1.0",
        "initialization_method": "random",
        "pretrained_weights_used": False,
        "datasets": [
            {
                "id": "d",
                "version": "1.0.0",
                "manifest_sha256": "a" * 64,
                "splits_used": {"train": "b" * 64},
                "license_purpose": "training-commercial",
                "license_allowed": True,
            }
        ],
        "training_config": {},
        "training_config_sha256": "c" * 64,
        "git_commit": "unknown",
        "seed": 0,
        "framework_versions": {"torch": torch.__version__},
        "device": {"selected": "cpu"},
        "tokenizer_sha256": TOK.sha256,
        "parameter_count": count_parameters(model),
        "created_at": datetime.now(UTC),
        "smoke_test": True,
    }


def test_artifact_round_trip_and_integrity(tmp_path):
    m = small_model().eval()
    export_artifact(
        tmp_path / "art", m.state_dict(), m.cfg.to_dict(), {"vocab.json": TOK.to_dict()}, _provenance_fields(m)
    )
    state, cfg, prov = load_artifact(tmp_path / "art")
    m2 = StrataRecNet(RecognizerConfig.from_dict(cfg)).eval()
    m2.load_state_dict(state, strict=True)
    x = torch.rand(2, 1, 48, 96)
    w = torch.tensor([96, 64])
    assert torch.equal(m(x, w), m2(x, w))
    assert prov.initialization_method == "random" and prov.pretrained_weights_used is False

    weights = tmp_path / "art" / "model.safetensors"
    data = bytearray(weights.read_bytes())
    data[-1] ^= 1
    weights.write_bytes(bytes(data))
    with pytest.raises(IntegrityError):
        load_artifact(tmp_path / "art")


def test_contradictory_provenance_rejected(tmp_path):
    m = small_model()
    for bad in (
        {"pretrained_weights_used": True},
        {"initialization_method": "pretrained:imagenet"},
        {"external_weights_source": "https://example.org/weights"},
    ):
        with pytest.raises(ValueError):
            export_artifact(tmp_path / "bad", m.state_dict(), m.cfg.to_dict(), {}, {**_provenance_fields(m), **bad})
    (tmp_path / "noprov").mkdir()
    with pytest.raises(ProvenanceError):
        load_artifact(tmp_path / "noprov")


def test_training_state_round_trip(tmp_path):
    m = small_model()
    opt = torch.optim.AdamW(m.parameters())
    m(torch.rand(1, 1, 48, 64), torch.tensor([64])).sum().backward()
    opt.step()
    save_training_state(
        tmp_path / "s.pt",
        {"model": m.state_dict(), "optimizer": opt.state_dict(), "step": 3, "rng": torch.get_rng_state()},
    )
    s = load_training_state(tmp_path / "s.pt")
    assert s["step"] == 3
    m2 = small_model(9)
    m2.load_state_dict(s["model"])
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values()))


def _render_batch(texts):
    from strataocr.synthetic.fonts import FontRegistry
    from strataocr.synthetic.render import render_line_mask, segment_runs
    from strataocr.training.data import prepare_line_image

    reg = FontRegistry.load()
    lat = reg.by_id["notosans-regular"]
    imgs = []
    for t in texts:
        mask = render_line_mask(segment_runs(t, {"Latin": lat}, lat), 32)
        canvas = np.pad(1.0 - mask, 6, constant_values=1.0)
        imgs.append(prepare_line_image((canvas * 255).astype(np.uint8), 48, 512))
    wmax = max(i.shape[1] for i in imgs)
    wmax = (wmax + 3) // 4 * 4
    x = np.ones((len(imgs), 1, 48, wmax), np.float32)
    for k, im in enumerate(imgs):
        x[k, 0, :, : im.shape[1]] = im
    return torch.from_numpy(x), torch.tensor([i.shape[1] for i in imgs])


@pytest.mark.slow
def test_tiny_dataset_overfit():
    """The model must be able to memorize a tiny controlled dataset (proves learning works end to end)."""
    texts = ["cat 12", "Invoice", "total 9.50", "date", "hello world", "ABC-77", "river", "₹1,200"]
    x, w = _render_batch(texts)
    targets = [TOK.encode(t) for t in texts]
    flat = torch.tensor([i for t in targets for i in t])
    tl = torch.tensor([len(t) for t in targets])
    torch.manual_seed(0)
    m = StrataRecNet(
        RecognizerConfig(vocab_size=len(TOK), channels=[16, 32, 64, 64], hidden_size=64, sequence_layers=1, dropout=0.0)
    )
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    lens = StrataRecNet.output_lengths(w)
    for step in range(1500):
        m.train()
        loss = torch.nn.functional.ctc_loss(m(x, w), flat, lens, tl, zero_infinity=True)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        opt.step()
        if step % 50 == 49:
            m.eval()
            with torch.no_grad():
                preds = [d.text for d in greedy_decode(m(x, w), lens, TOK)]
            if preds == texts:
                break
    assert preds == texts, f"failed to overfit after {step + 1} steps: {preds}"


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_mps_matches_cpu():
    m = small_model().eval()
    x = torch.rand(2, 1, 48, 128)
    w = torch.tensor([128, 80])
    tgt = torch.tensor(TOK.encode("abcd") + TOK.encode("xyz"))
    tl = torch.tensor([4, 3])
    cpu_lp = m(x, w)
    cpu_loss = torch.nn.functional.ctc_loss(cpu_lp, tgt, StrataRecNet.output_lengths(w), tl)
    mm = m.to("mps")
    mps_lp = mm(x.to("mps"), w)
    mps_loss = torch.nn.functional.ctc_loss(mps_lp, tgt.to("mps"), StrataRecNet.output_lengths(w), tl)
    assert torch.allclose(cpu_lp, mps_lp.cpu(), atol=1e-3)
    assert abs(cpu_loss.item() - mps_loss.item()) < 1e-2


def test_concat_height_features_v03_see_the_row_of_a_mark():
    old, new = small_model(0, stem_downsample=True), small_model(0, stem_downsample=True, height_features="concat")
    assert new.cfg.architecture_version == "0.3.0" and old.cfg.architecture_version == "0.2.0"
    x, w = torch.rand(2, 1, 48, 256), torch.tensor([256, 180])
    assert new.eval()(x, w).shape == old.eval()(x, w).shape
    assert new.proj[0].in_features == 3 * old.proj[0].in_features
    # feature rows swapped top to bottom: an average cannot tell, separate rows can
    for m, same in ((old, True), (new, False)):
        stages = m.stages
        a = m(x, w)
        m.stages = torch.nn.Sequential(stages, torch.nn.Module())
        m.stages[1].forward = lambda f: f.flip(2)
        assert torch.allclose(a, m(x, w), atol=1e-5) is same
    d = old.cfg.to_dict()
    del d["height_features"]  # artifacts from before the option
    assert RecognizerConfig.from_dict(d).height_features == "mean"
    assert RecognizerConfig.from_dict(new.cfg.to_dict()) == new.cfg
    with pytest.raises(ValueError, match="height_features"):
        small_model(0, height_features="max")


def test_stem_downsample_v02_same_time_axis_fewer_flops():
    from torch.utils.flop_counter import FlopCounterMode

    v1 = small_model(0)
    v2 = small_model(0, stem_downsample=True)
    assert v1.cfg.architecture_version == "0.1.0" and v2.cfg.architecture_version == "0.2.0"
    x = torch.rand(2, 1, 48, 256)
    w = torch.tensor([256, 180])
    o1, o2 = v1.eval()(x, w), v2.eval()(x, w)
    assert o1.shape == o2.shape  # identical CTC time axis and vocabulary
    flops = []
    for m in (v1, v2):
        with FlopCounterMode(display=False) as fc:
            m(x, w)
        flops.append(fc.get_total_flops())
    assert flops[1] < 0.7 * flops[0], flops
    # round trip through config dicts (artifact loading path)
    cfg = RecognizerConfig.from_dict(v2.cfg.to_dict())
    assert cfg.stem_downsample is True and RecognizerConfig.from_dict(v1.cfg.to_dict()).stem_downsample is False
