"""The in-place batch normalization used for reading on Apple GPUs gives PyTorch's numbers."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from strataocr.pipeline.mps_batch_norm import InferenceBatchNorm, replace_batch_norm


def _net() -> nn.Sequential:
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1, bias=False), nn.BatchNorm2d(8), nn.ReLU(inplace=True),
                        nn.Sequential(nn.Conv2d(8, 4, 3, padding=1, bias=False), nn.BatchNorm2d(4)))
    for _ in range(3):  # running mean and variance away from 0 and 1
        net(torch.randn(4, 1, 24, 40) * 3 + 1)
    return net


def test_other_devices_and_training_models_are_left_alone():
    net = _net()
    assert replace_batch_norm(net.eval()) == 0 and isinstance(net[1], nn.BatchNorm2d)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_same_numbers_on_the_gpu():
    x = torch.randn(3, 1, 24, 40) * 2
    net = _net().to("mps")
    assert replace_batch_norm(net.train()) == 0
    with torch.no_grad():
        before = net.eval()(x.to("mps")).cpu()
        assert replace_batch_norm(net) == 2 and isinstance(net[3][1], InferenceBatchNorm)
        after = net(x.to("mps")).cpu()
    # Bit-identical on macOS 27 with torch 2.15; another version may round one step differently.
    assert torch.allclose(before, after, rtol=0, atol=1e-5)
