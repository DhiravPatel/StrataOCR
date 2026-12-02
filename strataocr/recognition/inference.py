"""Recognition inference from a verified StrataOCR artifact."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from strataocr.core.device import detect_device
from strataocr.core.errors import ProvenanceError
from strataocr.recognition.decode import Decoded, beam_decode, greedy_decode, script_consistent_decode
from strataocr.recognition.model import TIME_STRIDE, RecognizerConfig, StrataRecNet
from strataocr.recognition.tokenizer import CodepointTokenizer
from strataocr.registry.checkpoint import load_artifact
from strataocr.registry.provenance import ModelProvenance
from strataocr.training.data import PAD_VALUE, prepare_line_image

PREPROCESSING_VERSION = "rec-pre-v1"  # grayscale, [0,1], resize to height keeping aspect, white right-pad


@dataclass
class RecognitionOutput:
    text: str
    score: float
    min_char_score: float
    char_scores: list[float]


class Recognizer:
    def __init__(
        self, model: StrataRecNet, tok: CodepointTokenizer, prov: ModelProvenance, device: str, max_width: int
    ):
        self.model = model.eval()
        self.tok = tok
        self.provenance = prov
        self.device = device
        self.max_width = max_width
        self.height = model.cfg.input_height

    @classmethod
    def from_artifact(cls, artifact_dir: str | Path, device: str = "auto") -> Recognizer:
        state, cfg_dict, prov = load_artifact(artifact_dir)
        if prov.task != "recognition":
            raise ProvenanceError(f"artifact task is {prov.task}, expected recognition")
        tok = CodepointTokenizer.load(Path(artifact_dir) / "vocab.json")
        if prov.tokenizer_sha256 and tok.sha256 != prov.tokenizer_sha256:
            raise ProvenanceError("vocabulary does not match provenance tokenizer_sha256")
        cfg = RecognizerConfig.from_dict(cfg_dict)
        model = StrataRecNet(cfg)
        model.load_state_dict(state, strict=True)
        dev = detect_device(device).selected
        max_width = int(prov.training_config.get("model", {}).get("max_width", 2048))
        return cls(model.to(dev), tok, prov, dev, max_width)

    @torch.no_grad()
    def recognize(self, images: list[np.ndarray], batch_size: int = 32, beam_width: int = 0,
                  script_consistent: bool = True,
                  allowed_scripts: frozenset[str] | None = None) -> list[RecognitionOutput]:
        """images: grayscale uint8 line crops (H, W). Returns outputs in input order.

        Greedy decoding is script-consistent by default (``decode.script_consistent_decode``): on validation it
        changed only outputs containing a mixed-script word, 62 better vs 8 worse, sign test
        p = 1.8e-11 (2026-12-01). Pass ``script_consistent=False`` for the plain best path.
        ``allowed_scripts`` restricts the output to those scripts (plus Common/Inherited); greedy decoding only."""
        if allowed_scripts is not None and (beam_width > 1 or not script_consistent):
            raise ValueError("allowed_scripts needs script-consistent greedy decoding")
        prepared = [prepare_line_image(im, self.height, self.max_width) for im in images]
        order = sorted(range(len(prepared)), key=lambda i: prepared[i].shape[1])
        results: list[RecognitionOutput | None] = [None] * len(prepared)
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            wmax = int(math.ceil(max(prepared[i].shape[1] for i in idx) / TIME_STRIDE) * TIME_STRIDE)
            batch = np.full((len(idx), 1, self.height, wmax), PAD_VALUE, dtype=np.float32)
            for k, i in enumerate(idx):
                batch[k, 0, :, : prepared[i].shape[1]] = prepared[i]
            widths = torch.tensor([prepared[i].shape[1] for i in idx])
            log_probs = self.model(torch.from_numpy(batch).to(self.device), widths)
            lens = torch.clamp(StrataRecNet.output_lengths(widths), max=log_probs.shape[0])
            decoded: list[Decoded]
            if beam_width > 1:
                decoded = beam_decode(log_probs, lens, self.tok, beam_width)
            elif script_consistent:
                decoded = script_consistent_decode(log_probs, lens, self.tok, allowed_scripts)
            else:
                decoded = greedy_decode(log_probs, lens, self.tok)
            for i, d in zip(idx, decoded, strict=True):
                results[i] = RecognitionOutput(d.text, d.score, d.min_score, d.char_scores)
        return [r for r in results if r is not None]
