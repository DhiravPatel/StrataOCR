"""StrataRecNet: StrataOCR's original line-recognition network (ADR-0005).

Architecture v0.1 ("strata-rec-ctc"):
    input (B, 1, H, W) grayscale, H fixed (default 48), W variable (padded)
    -> 4 residual conv stages (channels configurable) with pooling 2x2, 2x2, 2x1, 2x1
       => horizontal stride 4, vertical stride 16
    -> mean over the remaining 3 rows -> (B, T=W/4, C), or with ``height_features: concat`` all rows -> (B, T, 3C)
    -> linear projection -> sequence model (BiLSTM, packed by true widths, or none)
    -> linear CTC head over vocabulary (index 0 = blank)

All parameters are randomly initialized (Kaiming / Xavier / orthogonal) from the configured seed.
No pretrained weights are ever loaded by this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
from torch import nn

ARCHITECTURE_NAME = "strata-rec-ctc"
ARCHITECTURE_VERSION = "0.1.0"
INIT_METHOD = "random"
INIT_DETAIL = "kaiming_normal(conv, fan_out, relu); xavier_uniform(linear); orthogonal(lstm hh), xavier(lstm ih)"
TIME_STRIDE = 4


@dataclass
class RecognizerConfig:
    vocab_size: int
    input_height: int = 48
    channels: list[int] = field(default_factory=lambda: [32, 64, 128, 256])
    hidden_size: int = 256
    sequence_layers: int = 2
    sequence_model: str = "bilstm"  # "bilstm" | "none"
    dropout: float = 0.1
    # v0.2 option (T-042): stride-(2,1) stem halves the height before the most expensive full-resolution stage.
    # Horizontal stride (CTC time steps) is unchanged. Default False = the v0.1 architecture exactly.
    stem_downsample: bool = False
    # v0.3 option (T-104): "concat" keeps the rows apart instead of averaging them, so the sequence model is told
    # whether a mark is above, on or below the line (Indic vowel signs). "mean" = v0.1/v0.2 exactly.
    height_features: str = "mean"  # "mean" | "concat"

    @property
    def architecture_version(self) -> str:
        if self.height_features != "mean":
            return "0.3.0"
        return "0.2.0" if self.stem_downsample else ARCHITECTURE_VERSION

    def to_dict(self) -> dict:
        return {"architecture": ARCHITECTURE_NAME, "architecture_version": self.architecture_version, **asdict(self)}

    @classmethod
    def from_dict(cls, d: dict) -> RecognizerConfig:
        d = dict(d)
        arch = d.pop("architecture", ARCHITECTURE_NAME)
        ver = d.pop("architecture_version", ARCHITECTURE_VERSION)
        if arch != ARCHITECTURE_NAME:
            raise ValueError(f"unsupported architecture {arch}")
        if ver.split(".")[0] != ARCHITECTURE_VERSION.split(".")[0]:
            raise ValueError(f"incompatible architecture version {ver}")
        return cls(**d)


class ResidualBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.skip = (
            nn.Identity() if cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(y + self.skip(x))


class StrataRecNet(nn.Module):
    def __init__(self, cfg: RecognizerConfig):
        super().__init__()
        if cfg.input_height % 16 != 0:
            raise ValueError("input_height must be a multiple of 16")
        if len(cfg.channels) != 4:
            raise ValueError("channels must list 4 stage widths")
        if cfg.height_features not in ("mean", "concat"):
            raise ValueError(f"unknown height_features {cfg.height_features}")
        self.cfg = cfg
        c1, c2, c3, c4 = cfg.channels
        stem_stride = (2, 1) if cfg.stem_downsample else 1
        self.stem = nn.Sequential(
            nn.Conv2d(1, c1, 3, stride=stem_stride, padding=1, bias=False), nn.BatchNorm2d(c1), nn.ReLU(inplace=True)
        )
        layers: list[nn.Module] = [
            ResidualBlock(c1, c1),
            nn.MaxPool2d(2, 2),
            ResidualBlock(c1, c2),
            nn.MaxPool2d(2, 2),
            ResidualBlock(c2, c3),
            nn.MaxPool2d((2, 1), (2, 1)),
            ResidualBlock(c3, c4),
        ]
        if not cfg.stem_downsample:  # v0.1: the last vertical halving happens here instead of in the stem
            layers.append(nn.MaxPool2d((2, 1), (2, 1)))
        self.stages = nn.Sequential(*layers)
        rows = cfg.input_height // 16 if cfg.height_features == "concat" else 1
        self.proj = nn.Sequential(nn.Linear(c4 * rows, cfg.hidden_size), nn.ReLU(inplace=True), nn.Dropout(cfg.dropout))
        if cfg.sequence_model == "bilstm":
            self.seq: nn.LSTM | None = nn.LSTM(
                cfg.hidden_size,
                cfg.hidden_size // 2,
                num_layers=cfg.sequence_layers,
                bidirectional=True,
                batch_first=True,
                dropout=cfg.dropout if cfg.sequence_layers > 1 else 0.0,
            )
        elif cfg.sequence_model == "none":
            self.seq = None
        else:
            raise ValueError(f"unknown sequence_model {cfg.sequence_model}")
        self.dropout = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(cfg.hidden_size, cfg.vocab_size)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Random initialization (the only initialization StrataRecNet supports)."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, p in m.named_parameters():
                    if "weight_hh" in name:
                        nn.init.orthogonal_(p)
                    elif "weight_ih" in name:
                        nn.init.xavier_uniform_(p)
                    elif "bias" in name:
                        nn.init.zeros_(p)
                        # forget-gate bias = 1 helps early training
                        n = p.shape[0] // 4
                        p.data[n : 2 * n] = 1.0

    @staticmethod
    def output_lengths(widths: torch.Tensor) -> torch.Tensor:
        """CTC input lengths for images of true widths ``widths`` (two floor-halvings)."""
        return torch.clamp((widths // 2) // 2, min=1)

    def forward(self, images: torch.Tensor, widths: torch.Tensor | None = None) -> torch.Tensor:
        """Return log-probabilities shaped (T, B, vocab) as expected by ``nn.CTCLoss``."""
        feats = self.stages(self.stem(images))  # (B, C, H', T)
        if self.cfg.height_features == "concat":
            feats = feats.flatten(1, 2).transpose(1, 2)  # (B, T, C * H')
        else:
            feats = feats.mean(dim=2).transpose(1, 2)  # (B, T, C)
        x = self.proj(feats)
        if self.seq is not None:
            t = x.shape[1]
            if widths is not None:
                lengths = torch.clamp(self.output_lengths(widths), max=t).cpu()
                if x.device.type == "mps":
                    x = bilstm_by_length(self.seq, x, lengths)
                else:
                    packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
                    out, _ = self.seq(packed)
                    x, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=t)
            else:
                x, _ = self.seq(x)
        logits = self.head(self.dropout(x))
        return logits.log_softmax(-1).transpose(0, 1)


def bilstm_by_length(lstm: nn.LSTM, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """What a bidirectional ``lstm`` gives for sequences of these ``lengths`` packed together, zeros after each end.

    MPS runs a packed batch one time step at a time, in many small operations. Here each direction is one whole-batch
    call: the backward direction reads every sequence reversed within its own length, so trailing padding never
    reaches a real position. Same weights and same mathematics as the packed call."""
    b, t, _ = x.shape
    ends = lengths.clone().to(x.device, non_blocking=True).unsqueeze(1)  # a blocking copy waits for all queued work
    steps = torch.arange(t, device=x.device).expand(b, t)
    inside = steps < ends
    turned = torch.where(inside, ends - 1 - steps, steps).unsqueeze(-1)
    mask = inside.unsqueeze(-1)
    zero = x.new_zeros(1, b, lstm.hidden_size)
    for layer in range(lstm.num_layers):
        if layer and lstm.dropout:
            x = nn.functional.dropout(x, lstm.dropout, lstm.training)
        halves = []
        for suffix in ("", "_reverse"):
            names = ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
            weights = [getattr(lstm, f"{n}_l{layer}{suffix}") for n in names]
            y = x if not suffix else x.gather(1, turned.expand(-1, -1, x.shape[2]))
            y = torch._VF.lstm(y, (zero, zero), weights, True, 1, 0.0, lstm.training, False, True)[0]
            halves.append(y if not suffix else y.gather(1, turned.expand(-1, -1, y.shape[2])))
        x = torch.cat(halves, dim=2) * mask
    return x


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
