"""Recognition inference from a verified StrataOCR artifact."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

from strataocr.core.device import detect_device
from strataocr.core.errors import Cancelled, ProvenanceError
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

# Batches are padded up to these widths and row counts. The MPS backend compiles and keeps a program for every input
# shape it meets and never frees it: with free shapes memory grew by about 20 MB per batch in a test, and to 23 GB
# after about 1,000 pages of word cutting; compiling also cost time. A few shapes are compiled once and reused.
# Other devices only use the widths: a word's reading depends a little on the white beside it, but on empty rows only
# in rounding.
BATCH_WIDTHS = (64, 96, 128, 192, 256, 384, 512, 768, 1024)
BATCH_ROWS = (8, 16, 32, 64)
# Readings kept for the second look. An ordinary page stays far below it; a page made of thousands of wide boxes would
# need 10 GB, so its words get their second look in parts.
SECOND_LOOK_BYTES = 1 << 30


def batch_shape(rows: int, width: int) -> tuple[int, int]:
    """(rows, width) a batch of ``rows`` images up to ``width`` pixels wide is padded to."""
    w = next((b for b in BATCH_WIDTHS if b >= width), math.ceil(width / BATCH_WIDTHS[-1]) * BATCH_WIDTHS[-1])
    n = next((b for b in BATCH_ROWS if b >= rows), math.ceil(rows / BATCH_ROWS[-1]) * BATCH_ROWS[-1])
    return n, w


@dataclass
class RecognitionOutput:
    text: str
    score: float
    min_char_score: float
    char_scores: list[float]
    seen: bool = True  # False: the recognizer itself read only blanks; ``text`` may still come from the language model


def _steps(ids: Sequence[int]) -> int:
    """The fewest time steps these tokens can be read in: the same token twice needs a blank in between."""
    return len(ids) + sum(a == b for a, b in pairwise(ids))


@dataclass(frozen=True)
class SecondLook:
    """Another crop of every image, read as well where the first one leaves a word uncertain (ADR-0041 am.)."""

    crop: Callable[[int], np.ndarray]  # the other crop of image i; only asked for words that need it
    max_score: float | None = None  # only words with a lower score; None = every uncertain word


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
                  partner: Recognizer | Sequence[Recognizer] | None = None,
                  second_look: SecondLook | None = None,
                  cancel: threading.Event | None = None,
                  extra_rows: Sequence[torch.Tensor | None] | None = None) -> list[RecognitionOutput]:
        """images: grayscale uint8 line crops (H, W). Returns outputs in input order.

        Greedy decoding is script-consistent by default (``decode.script_consistent_decode``): on validation it
        changed only outputs containing a mixed-script word, 62 better vs 8 worse, sign test
        p = 1.8e-11 (2026-12-01). Pass ``script_consistent=False`` for the plain best path.
        ``allowed_scripts`` restricts the output to those scripts (plus Common/Inherited); greedy decoding only.
        ``language_model`` re-ranks uncertain words (images must be single words); scores stay the recognizer's.
        ``partner`` (ADR-0041, with ``language_model``) is one more recognizer, or several, that read the same crops:
        uncertain words, and words not all of them read alike, go to the reading they and the language model like best.
        ``second_look`` (with ``language_model``): all recognizers read these words again from another crop, and every
        reading of it counts as one more recognizer. ``cancel``, when set, stops before the next batch.
        ``extra_rows`` (with ``language_model``): for every image None or its (time, tokens) log-probabilities from
        elsewhere, on the CPU (``rows``; ADR-0051). They count as one more recognizer that read the image, unless they
        have too few time steps for the letters read."""
        partners = tuple(partner) if isinstance(partner, Sequence) else (partner,) if partner is not None else ()
        if partners and language_model is None:
            raise ValueError("partner needs language_model")
        for p in partners:
            self.check_partner(p)
        if second_look is not None and language_model is None:
            raise ValueError("second_look needs language_model")
        if extra_rows is not None and (language_model is None or len(extra_rows) != len(images)):
            raise ValueError("extra_rows needs language_model and one entry for every image")
        if language_model is not None and beam_width > 1:
            raise ValueError("language_model needs greedy decoding")
        if allowed_scripts is not None and (beam_width > 1 or not script_consistent):
            raise ValueError("allowed_scripts needs script-consistent greedy decoding")
        readers = (self, *partners)
        results: list[RecognitionOutput | None] = [None] * len(images)
        again: list[tuple[int, Decoded, list[torch.Tensor]]] = []  # words for the second look, with their first rows
        kept = 0  # bytes of these rows

        def look_again() -> None:
            nonlocal kept
            if again and second_look is not None and language_model is not None:
                crops = [second_look.crop(i) for i, _, _ in again]
                for idx, log_probs, lens in self.log_probs(readers, crops, batch_size, cancel):
                    for b, k in enumerate(idx):
                        i, d, rows = again[k]
                        seen = bool(d.text.strip())
                        d = self._rerank(d, [*rows, *(x[: int(lens[b]), b] for x in log_probs)], language_model)
                        results[i] = RecognitionOutput(d.text, d.score, d.min_score, d.char_scores, seen)
            again.clear()
            kept = 0

        for idx, log_probs, lens in self.log_probs(readers, images, batch_size, cancel):
            decoded: list[Decoded]
            if beam_width > 1:
                decoded = beam_decode(log_probs[0], lens, self.tok, beam_width)
            elif script_consistent:
                decoded = script_consistent_decode(log_probs[0], lens, self.tok, allowed_scripts)
            else:
                decoded = greedy_decode(log_probs[0], lens, self.tok)
            others = [script_consistent_decode(x, lens, self.tok, allowed_scripts) for x in log_probs[1:]]
            for b, (i, d) in enumerate(zip(idx, decoded, strict=True)):
                seen = bool(d.text.strip())
                extra = extra_rows[i] if extra_rows is not None else None
                if extra is not None and len(extra) < _steps(d.ids):
                    extra = None  # it would rule the word out however well the others read it
                if language_model is not None and d.text and (
                        d.min_score < CONFIDENT or any(o[b].text != d.text for o in others)
                        or (extra is not None and self._text(extra, allowed_scripts) != d.text)):
                    rows = [x[: int(lens[b]), b] for x in log_probs]
                    if extra is not None:
                        rows.append(extra)
                    if second_look is not None and (second_look.max_score is None or d.score < second_look.max_score):
                        again.append((i, d, [r.clone() for r in rows]))  # a copy: the batch itself can be freed
                        kept += sum(r.nbytes for r in rows)
                        continue
                    d = self._rerank(d, rows, language_model)
                results[i] = RecognitionOutput(d.text, d.score, d.min_score, d.char_scores, seen)
            if kept > SECOND_LOOK_BYTES:
                look_again()
        look_again()
        return [r for r in results if r is not None]

    @torch.no_grad()
    def rows(self, images: list[np.ndarray], batch_size: int = 32,
             cancel: threading.Event | None = None) -> Iterator[tuple[int, torch.Tensor]]:
        """This recognizer's (time, tokens) log-probabilities for every image, on the CPU, with the image's number, in
        no special order. Each is a view into its batch: copy what is kept."""
        for idx, log_probs, lens in self.log_probs((self,), images, batch_size, cancel):
            for b, i in enumerate(idx):
                yield i, log_probs[0][: int(lens[b]), b]

    def _text(self, row: torch.Tensor, allowed_scripts: frozenset[str] | None) -> str:
        return script_consistent_decode(row[:, None], torch.tensor([len(row)]), self.tok, allowed_scripts)[0].text

    @torch.no_grad()
    def log_probs(self, readers: Sequence[Recognizer], images: list[np.ndarray], batch_size: int,
                  cancel: threading.Event | None) -> Iterator[tuple[list[int], torch.Tensor, torch.Tensor]]:
        """Read ``images`` in batches of similar width: the indexes of a batch, its log-probabilities on the CPU
        (reader, time, image, token) and the time steps of every image."""
        prepared = [prepare_line_image(im, self.height, self.max_width) for im in images]
        order = sorted(range(len(prepared)), key=lambda i: prepared[i].shape[1])
        for start in range(0, len(order), batch_size):
            if cancel is not None and cancel.is_set():
                raise Cancelled("job cancelled")
            idx = order[start : start + batch_size]
            rows, wmax = batch_shape(len(idx), max(prepared[i].shape[1] for i in idx))
            if self.device != "mps":  # only that backend keeps a program for every shape; empty rows cost time
                rows = len(idx)
            batch = np.full((rows, 1, self.height, wmax), PAD_VALUE, dtype=np.float32)
            for k, i in enumerate(idx):
                batch[k, 0, :, : prepared[i].shape[1]] = prepared[i]
            padded = torch.tensor([prepared[i].shape[1] for i in idx] + [TIME_STRIDE] * (rows - len(idx)))
            pixels = torch.from_numpy(batch).to(self.device)
            # all readings are copied from the GPU at once: every copy waits for it
            log_probs = torch.stack([r.model(pixels, padded)[:, : len(idx)] for r in readers]).float().cpu()
            lens = torch.clamp(StrataRecNet.output_lengths(padded[: len(idx)]), max=log_probs.shape[1])
            yield idx, log_probs, lens

    def check_partner(self, partner: Recognizer) -> None:
        """All recognizers must see the same pixels and share letters and time steps."""
        if (partner.tok.tokens != self.tok.tokens or partner.height != self.height
                or partner.device != self.device):
            raise ValueError("the partner recognizer needs the same vocabulary, input height and device")

    def _rerank(self, d: Decoded, rows: list[torch.Tensor], language_model: WordLanguageModel) -> Decoded:
        """``d`` with the reading ``language_model`` chooses. ``rows``: one (time, tokens) of log-probabilities per
        recognizer and crop, on the CPU."""
        text = language_model.choose(d.text, rows, self.tok.tokens, _token_scripts(self.tok), self.tok.blank_index)
        if text == d.text:
            return d
        return Decoded(text, d.ids, aligned_scores(d.text, text, d.char_scores), d.score, d.min_score)
