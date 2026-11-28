"""StrataDetNet: StrataOCR's original word-level text detector (ADR-0006).

Architecture v0.1 ("strata-det-seg"):
    grayscale page (B, 1, H, W), H and W multiples of 32
    -> residual CNN backbone with features at strides 4, 8, 16, 32
    -> FPN-style top-down fusion (lateral 1x1 + upsample-add + 3x3 smooth), all levels upsampled to stride 4
       and concatenated
    -> fusion conv -> transposed conv to stride 2 -> 1-channel logit map of *shrunk* word regions
Postprocessing (``postprocess.py``) thresholds the map, extracts rotated rectangles and expands them back
("unshrink") to word polygons. Randomly initialized; no pretrained backbone.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

ARCHITECTURE_NAME = "strata-det-seg"
ARCHITECTURE_VERSION = "0.1.0"
INIT_METHOD = "random"
INIT_DETAIL = "kaiming_normal(conv, fan_out, relu); BN gamma=1 beta=0; head bias=-2 (prior ~0.12)"
OUTPUT_STRIDE = 2
INPUT_MULTIPLE = 32


@dataclass
class DetectorConfig:
    channels: list[int] = field(default_factory=lambda: [24, 48, 96, 160, 224])
    fpn_channels: int = 64
    shrink_ratio: float = 0.6
    max_shrink_fraction: float = 0.25

    def to_dict(self) -> dict:
        return {"architecture": ARCHITECTURE_NAME, "architecture_version": ARCHITECTURE_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, d: dict) -> DetectorConfig:
        d = dict(d)
        if d.pop("architecture", ARCHITECTURE_NAME) != ARCHITECTURE_NAME:
            raise ValueError("unsupported detector architecture")
        ver = d.pop("architecture_version", ARCHITECTURE_VERSION)
        if ver.split(".")[0] != ARCHITECTURE_VERSION.split(".")[0]:
            raise ValueError(f"incompatible detector architecture version {ver}")
        return cls(**d)


def _conv_bn(cin: int, cout: int, k: int = 3, s: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = (
            nn.Identity()
            if cin == cout and stride == 1
            else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        return F.relu(self.b2(self.c2(y)) + self.skip(x), inplace=True)


class StrataDetNet(nn.Module):
    def __init__(self, cfg: DetectorConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or DetectorConfig()
        c1, c2, c3, c4, c5 = cfg.channels
        self.stem = nn.Sequential(_conv_bn(1, c1, 3, 2), _conv_bn(c1, c1))  # stride 2
        self.s2 = nn.Sequential(ResBlock(c1, c2, 2), ResBlock(c2, c2))  # stride 4
        self.s3 = nn.Sequential(ResBlock(c2, c3, 2), ResBlock(c3, c3))  # stride 8
        self.s4 = nn.Sequential(ResBlock(c3, c4, 2), ResBlock(c4, c4))  # stride 16
        self.s5 = nn.Sequential(ResBlock(c4, c5, 2), ResBlock(c5, c5))  # stride 32
        f = cfg.fpn_channels
        self.lat = nn.ModuleList([nn.Conv2d(c, f, 1) for c in (c2, c3, c4, c5)])
        self.smooth = nn.ModuleList([_conv_bn(f, f) for _ in range(4)])
        self.fuse = _conv_bn(4 * f, f)
        self.up = nn.Sequential(nn.ConvTranspose2d(f, f // 2, 2, 2), nn.BatchNorm2d(f // 2), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(f // 2, 1, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.head.weight, std=0.01)
        assert self.head.bias is not None
        nn.init.constant_(self.head.bias, -2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return shrunk-region logits at stride 2: (B, 1, H/2, W/2)."""
        if x.shape[-1] % INPUT_MULTIPLE or x.shape[-2] % INPUT_MULTIPLE:
            raise ValueError(f"input H and W must be multiples of {INPUT_MULTIPLE}")
        c2 = self.s2(self.stem(x))
        c3 = self.s3(c2)
        c4 = self.s4(c3)
        c5 = self.s5(c4)
        feats = [lat(c) for lat, c in zip(self.lat, (c2, c3, c4, c5), strict=True)]
        for i in range(3, 0, -1):
            feats[i - 1] = feats[i - 1] + F.interpolate(feats[i], size=feats[i - 1].shape[-2:], mode="nearest")
        size = feats[0].shape[-2:]
        outs = [
            F.interpolate(s(p), size=size, mode="bilinear", align_corners=False) if i else s(p)
            for i, (s, p) in enumerate(zip(self.smooth, feats, strict=True))
        ]
        return self.head(self.up(self.fuse(torch.cat(outs, dim=1))))
