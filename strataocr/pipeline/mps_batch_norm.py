"""Batch normalization for reading on Apple GPUs: PyTorch's numbers at a lower cost.

PyTorch runs ``BatchNorm2d`` on MPS through MPSGraph: a program is compiled and kept for every layer size and input
shape, every call takes CPU time to set up, and the result needs a buffer of its own. The page models hold 126
such layers. In a model that only reads, the layer is ``(x - mean) / sqrt(var + eps) * weight + bias`` with fixed
numbers per channel. One small Metal kernel does that in place for every shape.

The kernel rounds in the same places as MPSGraph, so results are bit-identical (macOS 27, torch 2.15;
``tests/unit/test_mps_batch_norm.py`` compares them on the machine it runs on). Folding the layer into the convolution
before it is hardly faster and moves the detector's map by up to 5e-6, which can move a box.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
from torch import nn

_SOURCE = """
#include <metal_stdlib>
using namespace metal;

kernel void inverse_root(device const float* var [[buffer(0)]], device float* out [[buffer(1)]],
                         constant float& eps [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = precise::rsqrt(var[i] + eps);
}

// The grid is (pixels of a channel, channels, images).
kernel void normalize(device float* x [[buffer(0)]], constant float* mean [[buffer(1)]],
                      constant float* scale [[buffer(2)]], constant float* weight [[buffer(3)]],
                      constant float* bias [[buffer(4)]], uint3 at [[thread_position_in_grid]],
                      uint3 size [[threads_per_grid]]) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    ulong i = (ulong(at.z) * size.y + at.y) * size.x + at.x;
    float t = x[i] - mean[at.y];
    t = t * scale[at.y];
    t = t * weight[at.y];
    x[i] = t + bias[at.y];
}
"""


@lru_cache(maxsize=1)
def _kernels() -> Any:
    return torch.mps.compile_shader(_SOURCE)


class InferenceBatchNorm(nn.Module):
    """``norm`` (a ``BatchNorm2d`` on MPS, in evaluation mode) as an in-place operation without gradients. The input
    is overwritten: it must be the output of the layer before, used by nothing else."""

    def __init__(self, norm: nn.BatchNorm2d):
        super().__init__()
        assert norm.running_mean is not None and norm.running_var is not None
        self.register_buffer("mean", norm.running_mean.detach())
        self.register_buffer("weight", norm.weight.detach())
        self.register_buffer("bias", norm.bias.detach())
        self.register_buffer("scale", torch.empty_like(norm.running_var))
        _kernels().inverse_root(norm.running_var, self.scale, norm.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n, channels, h, w = x.shape
        _kernels().normalize(x, self.mean, self.scale, self.weight, self.bias, threads=(h * w, channels, n))
        return x


def replace_batch_norm(model: nn.Module) -> int:
    """Replace the batch normalization layers of a model that is only used for reading. Returns how many: none
    unless the model is on an Apple GPU in single precision."""
    count = 0
    for parent in list(model.modules()):
        for name, layer in list(parent.named_children()):
            if (type(layer) is nn.BatchNorm2d and not layer.training and layer.affine
                    and layer.running_mean is not None and layer.running_mean.device.type == "mps"
                    and layer.running_mean.dtype == torch.float32):
                setattr(parent, name, InferenceBatchNorm(layer))
                count += 1
    return count
