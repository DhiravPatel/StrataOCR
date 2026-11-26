"""StrataDocNet: StrataOCR's original document-type classifier (Track A, random init).

Architecture v0.1 ("strata-doc-cls"): grayscale page resized to ``input_side`` (long side) on a white square
canvas -> residual CNN (strides 2..32) -> global average + max pooling -> dropout -> linear over classes.
Scores are raw softmax outputs (uncalibrated). Trained only on synthetic templates so far, which makes the
task far easier than real-world document classification.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from strataocr.core.device import detect_device
from strataocr.core.errors import ProvenanceError
from strataocr.detection.model import ResBlock, _conv_bn
from strataocr.registry.checkpoint import load_artifact
from strataocr.registry.provenance import ModelProvenance

ARCHITECTURE_NAME = "strata-doc-cls"
ARCHITECTURE_VERSION = "0.1.0"
INIT_METHOD = "random"
INIT_DETAIL = "kaiming_normal(conv, fan_out, relu); xavier_uniform(linear); BN gamma=1 beta=0"
PREPROCESSING_VERSION = "doccls-pre-v1"
DEFAULT_DOC_CLASSES = ("article", "invoice", "receipt", "form", "table_document", "letter", "book")
LAYOUT_TO_DOC_CLASS = {
    "paragraphs": "article",
    "invoice": "invoice",
    "receipt": "receipt",
    "form": "form",
    "table": "table_document",
    "letter": "letter",
    "book": "book",
}


@dataclass
class DocClassifierConfig:
    classes: list[str] = field(default_factory=lambda: list(DEFAULT_DOC_CLASSES))
    channels: list[int] = field(default_factory=lambda: [16, 32, 64, 96, 128])
    input_side: int = 384
    dropout: float = 0.2

    def to_dict(self) -> dict:
        return {"architecture": ARCHITECTURE_NAME, "architecture_version": ARCHITECTURE_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, d: dict) -> DocClassifierConfig:
        d = dict(d)
        if d.pop("architecture", ARCHITECTURE_NAME) != ARCHITECTURE_NAME:
            raise ValueError("unsupported classifier architecture")
        ver = d.pop("architecture_version", ARCHITECTURE_VERSION)
        if ver.split(".")[0] != ARCHITECTURE_VERSION.split(".")[0]:
            raise ValueError(f"incompatible classifier architecture version {ver}")
        return cls(**d)


class StrataDocNet(nn.Module):
    def __init__(self, cfg: DocClassifierConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or DocClassifierConfig()
        c1, c2, c3, c4, c5 = cfg.channels
        self.features = nn.Sequential(
            _conv_bn(1, c1, 3, 2),
            ResBlock(c1, c2, 2),
            ResBlock(c2, c3, 2),
            ResBlock(c3, c4, 2),
            ResBlock(c4, c5, 2),
            ResBlock(c5, c5),
        )
        self.dropout = nn.Dropout(cfg.dropout)
        self.fc = nn.Linear(2 * c5, len(cfg.classes))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        pooled = torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1)
        return self.fc(self.dropout(pooled))


def prepare_doc_page(gray_u8: np.ndarray, side: int) -> np.ndarray:
    h, w = gray_u8.shape[:2]
    s = side / max(h, w)
    img = cv2.resize(gray_u8, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.ones((side, side), np.float32)
    out[: img.shape[0], : img.shape[1]] = img.astype(np.float32) / 255.0
    return out


class DocClassifier:
    def __init__(self, model: StrataDocNet, prov: ModelProvenance, device: str):
        self.model = model.eval()
        self.provenance = prov
        self.device = device

    @classmethod
    def from_artifact(cls, artifact_dir: str | Path, device: str = "auto") -> DocClassifier:
        state, cfg_dict, prov = load_artifact(artifact_dir)
        if prov.task != "classification":
            raise ProvenanceError(f"artifact task is {prov.task}, expected classification")
        model = StrataDocNet(DocClassifierConfig.from_dict(cfg_dict))
        model.load_state_dict(state, strict=True)
        dev = detect_device(device).selected
        return cls(model.to(dev), prov, dev)

    @torch.no_grad()
    def classify(self, gray_u8: np.ndarray) -> list[tuple[str, float]]:
        x = torch.from_numpy(prepare_doc_page(gray_u8, self.model.cfg.input_side))[None, None].to(self.device)
        probs = torch.softmax(self.model(x), dim=1)[0].cpu().numpy()
        return sorted(
            ((c, round(float(p), 4)) for c, p in zip(self.model.cfg.classes, probs, strict=True)), key=lambda t: -t[1]
        )
