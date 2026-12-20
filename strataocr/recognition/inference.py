"""Recognition inference from a verified StrataOCR artifact."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from strataocr.core.device import detect_device
from strataocr.core.errors import ProvenanceError
from strataocr.recognition.decode import (
    Decoded,
    _token_scripts,
    beam_decode,
    greedy_decode,
    script_consistent_decode,
)
from strataocr.recognition.language_model import CONFIDENT, WordLanguageModel, aligned_scores
from strataocr.recognition.model import TIME_STRIDE, RecognizerConfig, StrataRecNet
from strataocr.recognition.tokenizer import Tokenizer, load_tokenizer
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
        self, model: StrataRecNet, tok: Tokenizer, prov: ModelProvenance, device: str, max_width: int
    ):
        self.model = model.eval()
        self.tok = tok
        self.provenance = prov
        self.device = device
        self.max_width = max_width
        self.height = model.cfg.input_height
        self._scripts: list[str] | None = None

    @classmethod
    def from_artifact(cls, artifact_dir: str | Path, device: str = "auto") -> Recognizer:
        state, cfg_dict, prov = load_artifact(artifact_dir)
        if prov.task != "recognition":
            raise ProvenanceError(f"artifact task is {prov.task}, expected recognition")
        tok = load_tokenizer(Path(artifact_dir) / "vocab.json")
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
                  allowed_scripts: frozenset[str] | None = None,
                  language_model: WordLanguageModel | None = None,
                  partner: Recognizer | None = None) -> list[RecognitionOutput]:
        """images: grayscale uint8 line crops (H, W). Returns outputs in input order.

        Greedy decoding is script-consistent by default (``decode.script_consistent_decode``): on validation it
        changed only outputs containing a mixed-script word, 62 better vs 8 worse, sign test
        p = 1.8e-11 (2026-12-01). Pass ``script_consistent=False`` for the plain best path.
        ``allowed_scripts`` restricts the output to those scripts (plus Common/Inherited); greedy decoding only.
        ``language_model`` re-ranks uncertain words (images must be single words); scores stay the recognizer's.
        ``partner`` (ADR-0041, with ``language_model``) is a second recognizer that reads the same crops: uncertain
        words, and words the two read differently, go to the reading both and the language model like best."""
        if partner is not None:
            if language_model is None:
                raise ValueError("partner needs language_model")
            self.check_partner(partner)
        if language_model is not None and beam_width > 1:
            raise ValueError("language_model needs greedy decoding")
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
            pixels = torch.from_numpy(batch).to(self.device)
            log_probs = self.model(pixels, widths)
            lens = torch.clamp(StrataRecNet.output_lengths(widths), max=log_probs.shape[0])
            decoded: list[Decoded]
            if beam_width > 1:
                decoded = beam_decode(log_probs, lens, self.tok, beam_width)
            elif script_consistent:
                decoded = script_consistent_decode(log_probs, lens, self.tok, allowed_scripts)
            else:
                decoded = greedy_decode(log_probs, lens, self.tok)
            if language_model is not None:
                second = partner.model(pixels, widths) if partner is not None else None
                decoded = self._rerank(decoded, log_probs, lens, language_model, second, allowed_scripts)
            for i, d in zip(idx, decoded, strict=True):
                results[i] = RecognitionOutput(d.text, d.score, d.min_score, d.char_scores)
        return [r for r in results if r is not None]

    def check_partner(self, partner: Recognizer) -> None:
        """Both recognizers must see the same pixels and share letters and time steps."""
        if (partner.tok.tokens != self.tok.tokens or partner.height != self.height
                or partner.device != self.device):
            raise ValueError("the partner recognizer needs the same vocabulary, input height and device")

    def _rerank(self, decoded: list[Decoded], log_probs: torch.Tensor, lens: torch.Tensor,
                language_model: WordLanguageModel, second: torch.Tensor | None = None,
                allowed_scripts: frozenset[str] | None = None) -> list[Decoded]:
        if self._scripts is None:
            self._scripts = _token_scripts(self.tok)
        rows = [x.detach().float().cpu() for x in (log_probs, second) if x is not None]
        other = script_consistent_decode(rows[1], lens, self.tok, allowed_scripts) if len(rows) > 1 else decoded
        out = []
        for b, d in enumerate(decoded):
            if d.text and (d.min_score < CONFIDENT or d.text != other[b].text):
                text = language_model.choose(d.text, [r[: int(lens[b]), b] for r in rows], self.tok.tokens,
                                             self._scripts, self.tok.blank_index)
                if text != d.text:
                    scores = aligned_scores(d.text, text, d.char_scores)
                    d = Decoded(text, d.ids, scores, d.score, d.min_score)
            out.append(d)
        return out
