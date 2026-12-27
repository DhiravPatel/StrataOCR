"""A memory for one page: several pipelines in one process do not repeat each other's work (ADR-0052).

Evaluation runs often differ in one recognizer, one partner or one setting, and give their models the same input again.
``PageMemory`` keeps what a calculation gave for exactly that input. The input of a recognizer is a whole batch. A
word's scores depend a little on the other words of its batch (ADR-0046), so nothing is ever taken from another batch.
The caller empties the memory after every page."""

from __future__ import annotations

import copy
import hashlib
from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from strataocr.pipeline.ocr import OCRPipeline


def _identity(value: Any) -> Any:
    """A key for ``value``: the content of arrays and lists. Numbers and texts, and any other object, stand for
    themselves."""
    if isinstance(value, torch.Tensor):
        value = value.cpu().numpy()
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, hashlib.sha256(np.ascontiguousarray(value)).digest()
    if isinstance(value, list | tuple):
        texts = set(map(type, value)) == {str}  # a vocabulary: hundreds of tokens, for every word
        return tuple(value) if texts else tuple(_identity(v) for v in value)
    return value


class PageMemory:
    def __init__(self) -> None:
        self._known: dict[tuple, Any] = {}
        self._joined: list[Any] = []  # kept, so that no other object gets the ``id`` of one of them
        self.needed: Counter[str] = Counter()  # calculations asked for, by kind
        self.run: Counter[str] = Counter()  # those that were not known yet

    def clear(self) -> None:
        self._known.clear()

    def join(self, pipe: OCRPipeline) -> None:
        """Put the memory around the models of ``pipe`` and around the word search of its language model."""
        self._wrap("detector", pipe.detector, "detect")
        self._wrap("layout", pipe.layout, "predict")
        self._wrap("classifier", pipe.classifier, "classify")
        for reader in (pipe.recognizer, *pipe.partners):
            self._wrap("recognizer batch", reader.model, "forward")
        lm = pipe._lm()
        if lm is not None and lm.counts is not None:  # without counts it is a new one for every page
            self._wrap("word search", lm, "search")

    def _wrap(self, kind: str, owner: Any, method: str) -> None:
        if owner is None or any(owner is known for known in self._joined):
            return
        self._joined.append(owner)
        calculate = getattr(owner, method)

        def remembered(*args: Any, **options: Any) -> Any:
            key = id(owner), _identity(args), _identity(sorted(options.items()))
            self.needed[kind] += 1
            if key in self._known:
                out, device = self._known[key]
                return out.to(device) if device is not None else copy.deepcopy(out)
            self.run[kind] += 1
            out = calculate(*args, **options)
            # Tensors wait on the CPU: many of them on the GPU would leave as many unused buffers behind (ADR-0046).
            self._known[key] = (out.cpu(), out.device) if isinstance(out, torch.Tensor) else (copy.deepcopy(out), None)
            return out

        setattr(owner, method, remembered)
