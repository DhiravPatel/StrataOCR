"""The fast MPS sequence path must equal the packed bidirectional LSTM it replaces."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from strataocr.recognition.model import RecognizerConfig, StrataRecNet, bilstm_by_length

LENGTHS = torch.tensor([13, 1, 7, 20, 20, 2])


def _packed(lstm: nn.LSTM, x: torch.Tensor) -> torch.Tensor:
    p = nn.utils.rnn.pack_padded_sequence(x, LENGTHS, batch_first=True, enforce_sorted=False)
    return nn.utils.rnn.pad_packed_sequence(lstm(p)[0], batch_first=True, total_length=x.shape[1])[0]


def _device(name: str) -> str:
    if name == "mps" and not torch.backends.mps.is_available():
        pytest.skip("no MPS")
    return name


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_outputs_and_gradients_equal_the_packed_lstm(device):
    dev = _device(device)
    torch.manual_seed(0)
    lstm = nn.LSTM(12, 8, num_layers=2, bidirectional=True, batch_first=True)
    x = torch.randn(6, 20, 12)
    goal = torch.randn(6, 20, 16)
    want = _packed(lstm, x)
    (want * goal).sum().backward()
    grads = {n: p.grad.clone() for n, p in lstm.named_parameters()}
    lstm.zero_grad()
    lstm.to(dev)
    got = bilstm_by_length(lstm, x.to(dev), LENGTHS)
    (got * goal.to(dev)).sum().backward()
    assert torch.allclose(got.detach().cpu(), want.detach(), atol=1e-5)
    for n, p in lstm.named_parameters():
        assert p.grad is not None and torch.allclose(p.grad.cpu(), grads[n], atol=1e-4), n


def test_padding_never_changes_a_word():
    lstm = nn.LSTM(12, 8, num_layers=2, bidirectional=True, batch_first=True)
    x = torch.randn(6, 20, 12)
    noisy = x.clone()
    for b, n in enumerate(LENGTHS.tolist()):
        noisy[b, n:] = 99.0
    a, b2 = bilstm_by_length(lstm, x, LENGTHS), bilstm_by_length(lstm, noisy, LENGTHS)
    assert torch.equal(a, b2) and not a[1, 1:].any()


def test_the_whole_recognizer_reads_the_same_on_mps():
    dev = _device("mps")
    torch.manual_seed(1)
    net = StrataRecNet(RecognizerConfig(vocab_size=30, input_height=48, channels=[8, 8, 16, 16], hidden_size=32)).eval()
    images, widths = torch.rand(5, 1, 48, 128), torch.tensor([128, 12, 60, 96, 4])
    with torch.no_grad():
        cpu, mps = net(images, widths), net.to(dev)(images.to(dev), widths).cpu()
    for b, n in enumerate(StrataRecNet.output_lengths(widths).tolist()):
        assert torch.allclose(cpu[:n, b], mps[:n, b], atol=1e-3)
