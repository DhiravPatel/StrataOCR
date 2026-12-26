"""Layout inference: page preprocessing, class-map postprocessing to regions, artifact loading."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from strataocr.core.device import detect_device
from strataocr.core.errors import ProvenanceError
from strataocr.layout.model import INPUT_MULTIPLE, OUTPUT_STRIDE, LayoutConfig, StrataLayoutNet
from strataocr.registry.checkpoint import load_artifact
from strataocr.registry.provenance import ModelProvenance

PREPROCESSING_VERSION = "layout-pre-v1"  # grayscale [0,1]; resize long side to input_long_side; white pad to /32


def prepare_layout_page(gray_u8: np.ndarray, long_side: int) -> tuple[np.ndarray, float]:
    h, w = gray_u8.shape[:2]
    scale = long_side / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    img = cv2.resize(gray_u8, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    ph, pw = math.ceil(nh / INPUT_MULTIPLE) * INPUT_MULTIPLE, math.ceil(nw / INPUT_MULTIPLE) * INPUT_MULTIPLE
    out = np.ones((ph, pw), np.float32)
    out[:nh, :nw] = img.astype(np.float32) / 255.0
    return out, scale


@dataclass
class LayoutRegion:
    category: str
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in original page pixels
    score: float  # mean class probability over the region (raw, uncalibrated)

    @property
    def polygon(self) -> list[tuple[float, float]]:
        x0, y0, x1, y1 = self.box
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


# Smallest layout region kept, in output pixels (stride 2). 2 let 1-3 px speckles along block edges become regions
# (e.g. a receipt price column fringed with tiny `list` regions); 8 was chosen on the VALIDATION splits of layout-r2 and
# layout-v2: F up for every model checked and page_number recall unchanged (16 started to lose page numbers).
# ADR-0015 amendment 2026-12-06.
MIN_AREA_PX = 8


def regions_from_probs(
    probs: np.ndarray,
    classes: list[str],
    *,
    scale: float,
    image_size: tuple[int, int],
    min_area_px: int = MIN_AREA_PX,
    min_score: float = 0.4,
) -> list[LayoutRegion]:
    """probs: (1 + C, h, w) softmax at OUTPUT_STRIDE. Connected components of the argmax map per class; components
    smaller than ``min_area_px`` output pixels are dropped."""
    arg = probs.argmax(axis=0)
    w_img, h_img = image_size
    out: list[LayoutRegion] = []
    for ci, name in enumerate(classes, start=1):
        mask = (arg == ci).astype(np.uint8)
        if not mask.any():
            continue
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for k in range(1, n):
            x, y, bw, bh, area = stats[k]
            if area < min_area_px:
                continue
            box = (slice(y, y + bh), slice(x, x + bw))
            score = float(probs[ci][box][labels[box] == k].mean())
            if score < min_score:
                continue
            f = OUTPUT_STRIDE / scale
            # Targets are shrunk by 1 output px when large enough (training.layout.SHRINK_MIN); undo it here.
            # Components span pixel indices [x, x + bw - 1]; the target box edges were x0 and x1 = x0 + bw - 1.
            pad = 1.0 if min(bw, bh) >= 2 else 0.0
            x0, y0, x1, y1 = x - pad, y - pad, x + bw - 1 + pad, y + bh - 1 + pad
            corners = (max(0.0, x0 * f), max(0.0, y0 * f), min(float(w_img), x1 * f), min(float(h_img), y1 * f))
            out.append(LayoutRegion(name, corners, round(score, 4)))
    return out


class LayoutModel:
    def __init__(self, model: StrataLayoutNet, prov: ModelProvenance, device: str):
        self.model = model.eval()
        self.provenance = prov
        self.device = device
        self.cfg = model.cfg

    @classmethod
    def from_artifact(cls, artifact_dir: str | Path, device: str = "auto") -> LayoutModel:
        state, cfg_dict, prov = load_artifact(artifact_dir)
        if prov.task != "layout":
            raise ProvenanceError(f"artifact task is {prov.task}, expected layout")
        model = StrataLayoutNet(LayoutConfig.from_dict(cfg_dict))
        model.load_state_dict(state, strict=True)
        dev = detect_device(device).selected
        return cls(model.to(dev), prov, dev)

    @torch.no_grad()
    def predict(self, gray_u8: np.ndarray, min_area_px: int = MIN_AREA_PX) -> list[LayoutRegion]:
        page, scale = prepare_layout_page(gray_u8, self.cfg.input_long_side)
        logits = self.model(torch.from_numpy(page)[None, None].to(self.device))
        probs = torch.softmax(logits, dim=1)[0].float().cpu().numpy()
        h, w = gray_u8.shape[:2]
        return regions_from_probs(probs, self.cfg.classes, scale=scale, image_size=(w, h), min_area_px=min_area_px)
