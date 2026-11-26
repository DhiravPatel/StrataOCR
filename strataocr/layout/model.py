"""StrataLayoutNet: StrataOCR's original page-layout region model (Track A, random init).

Architecture v0.1 ("strata-layout-seg"):
    whole page, grayscale, resized so the long side = ``input_long_side`` and padded to /32
    -> residual CNN backbone (strides 4..32) -> FPN fusion at stride 4
    -> transposed conv to stride 2 -> per-pixel logits over (background + layout classes) at stride 2
Postprocessing turns each class map into connected regions (``postprocess.py``).
Layout needs page-level context, so it runs on the whole downscaled page, not on crops.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from strataocr.detection.model import ResBlock, _conv_bn

ARCHITECTURE_NAME = "strata-layout-seg"
ARCHITECTURE_VERSION = "0.1.0"
INIT_METHOD = "random"
INIT_DETAIL = "kaiming_normal(conv, fan_out, relu); BN gamma=1 beta=0; head normal(0.01), zero bias"
OUTPUT_STRIDE = 2
INPUT_MULTIPLE = 32
DEFAULT_CLASSES = (
    "title",
    "heading",
    "paragraph",
    "list",
    "table",
    "figure",
    "caption",
    "header",
    "page_number",
    "form_field",
)


@dataclass
class LayoutConfig:
    classes: list[str] = field(default_factory=lambda: list(DEFAULT_CLASSES))
    channels: list[int] = field(default_factory=lambda: [24, 48, 96, 160, 224])
    fpn_channels: int = 64
    input_long_side: int = 768

    @property
    def num_outputs(self) -> int:
        return len(self.classes) + 1  # + background (index 0)

    def to_dict(self) -> dict:
        return {"architecture": ARCHITECTURE_NAME, "architecture_version": ARCHITECTURE_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, d: dict) -> LayoutConfig:
        d = dict(d)
        if d.pop("architecture", ARCHITECTURE_NAME) != ARCHITECTURE_NAME:
            raise ValueError("unsupported layout architecture")
        ver = d.pop("architecture_version", ARCHITECTURE_VERSION)
        if ver.split(".")[0] != ARCHITECTURE_VERSION.split(".")[0]:
            raise ValueError(f"incompatible layout architecture version {ver}")
        return cls(**d)


class StrataLayoutNet(nn.Module):
    def __init__(self, cfg: LayoutConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or LayoutConfig()
        c1, c2, c3, c4, c5 = cfg.channels
        self.stem = nn.Sequential(_conv_bn(1, c1, 3, 2), _conv_bn(c1, c1))
        self.s2 = nn.Sequential(ResBlock(c1, c2, 2), ResBlock(c2, c2))
        self.s3 = nn.Sequential(ResBlock(c2, c3, 2), ResBlock(c3, c3))
        self.s4 = nn.Sequential(ResBlock(c3, c4, 2), ResBlock(c4, c4))
        self.s5 = nn.Sequential(ResBlock(c4, c5, 2), ResBlock(c5, c5), ResBlock(c5, c5))
        f = cfg.fpn_channels
        self.lat = nn.ModuleList([nn.Conv2d(c, f, 1) for c in (c2, c3, c4, c5)])
        self.smooth = nn.ModuleList([_conv_bn(f, f) for _ in range(4)])
        self.fuse = nn.Sequential(_conv_bn(4 * f, f), _conv_bn(f, f))
        self.up = nn.Sequential(nn.ConvTranspose2d(f, f // 2, 2, 2), nn.BatchNorm2d(f // 2), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(f // 2, cfg.num_outputs, 1)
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
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits (B, 1 + num_classes, H/2, W/2)."""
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
