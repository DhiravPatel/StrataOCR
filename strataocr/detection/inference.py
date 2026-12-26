"""Detector inference from a verified artifact, and the shared resize/pad preprocessing."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import torch

from strataocr.core.device import KEEP_BYTES, detect_device, trim_device_cache
from strataocr.core.errors import ProvenanceError
from strataocr.detection.model import INPUT_MULTIPLE, OUTPUT_STRIDE, DetectorConfig, StrataDetNet
from strataocr.detection.postprocess import DetectedBox, boxes_from_probability
from strataocr.detection.split_lines import split_tall_components
from strataocr.registry.checkpoint import load_artifact
from strataocr.registry.provenance import ModelProvenance

PREPROCESSING_VERSION = "det-pre-v1"  # grayscale [0,1]; downscale so long side <= max_side; white pad to /32


def prepare_page(gray_u8: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = gray_u8.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(gray_u8, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        img = gray_u8
    nh, nw = img.shape
    ph = math.ceil(nh / INPUT_MULTIPLE) * INPUT_MULTIPLE
    pw = math.ceil(nw / INPUT_MULTIPLE) * INPUT_MULTIPLE
    out = np.ones((ph, pw), np.float32)
    out[:nh, :nw] = img.astype(np.float32) / 255.0
    return out, scale


class Detector:
    def __init__(self, model: StrataDetNet, prov: ModelProvenance, device: str):
        self.model = model.eval()
        self.provenance = prov
        self.device = device
        self.cfg = model.cfg
        self.keep_bytes = KEEP_BYTES  # the pipeline raises it when several recognizers read along

    @classmethod
    def from_artifact(cls, artifact_dir: str | Path, device: str = "auto") -> Detector:
        state, cfg_dict, prov = load_artifact(artifact_dir)
        if prov.task != "detection":
            raise ProvenanceError(f"artifact task is {prov.task}, expected detection")
        model = StrataDetNet(DetectorConfig.from_dict(cfg_dict))
        model.load_state_dict(state, strict=True)
        dev = detect_device(device).selected
        return cls(model.to(dev), prov, dev)

    @torch.no_grad()
    def probability(self, page: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(page)[None, None].to(self.device)
        out = torch.sigmoid(self.model(x))[0, 0].float().cpu().numpy()
        trim_device_cache(self.device, self.keep_bytes)
        return out

    def detect(
        self, gray_u8: np.ndarray, *, max_side: int = 1280, threshold: float = 0.3, box_threshold: float = 0.5,
        split_tall: float | None = None,
    ) -> list[DetectedBox]:
        """``split_tall``: cut components over this x the page's word height that join text lines (split_lines.py)."""
        page, scale = prepare_page(gray_u8, max_side)
        prob = self.probability(page)
        if split_tall is not None:
            prob, _ = split_tall_components(prob, threshold, split_tall)
        h, w = gray_u8.shape[:2]
        return boxes_from_probability(
            prob,
            output_stride=OUTPUT_STRIDE,
            scale=scale,
            shrink_ratio=self.cfg.shrink_ratio,
            max_shrink_fraction=self.cfg.max_shrink_fraction,
            threshold=threshold,
            box_threshold=box_threshold,
            image_size=(w, h),
        )
