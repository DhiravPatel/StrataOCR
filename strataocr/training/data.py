"""Line-recognition data loading: manifest-driven dataset, width bucketing and CTC collation."""

from __future__ import annotations

import contextlib
import copy
import gc
import itertools
import json
import math
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from strataocr.core.errors import ValidationFailed
from strataocr.core.io import safe_join
from strataocr.data.manifest import LineRecord, load_manifest, manifest_data_root
from strataocr.preprocessing.input import read_gray
from strataocr.recognition.model import TIME_STRIDE
from strataocr.recognition.tokenizer import Tokenizer
from strataocr.synthetic.degrade import DegradationConfig, degrade
from strataocr.training.config import SHARES_TOLERANCE

PAD_VALUE = 1.0  # white paper


@contextlib.contextmanager
def _gc_paused() -> Iterator[None]:
    """Building millions of long-lived records triggers full garbage collections that free nothing; pause them."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def load_line_records(
    manifest_path: str | Path, split: str, max_samples: int | None = None
) -> tuple[Path, list[LineRecord]]:
    manifest = load_manifest(manifest_path)
    if manifest.annotation.format != "strata-lines-jsonl":
        raise ValidationFailed("recognition training requires a strata-lines-jsonl dataset")
    if split not in manifest.splits:
        raise ValidationFailed(f"split {split!r} not in manifest {manifest.dataset.id}")
    root = manifest_data_root(manifest_path, manifest)
    ann = safe_join(root, manifest.splits[split].annotations)
    records = []
    with open(ann, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(LineRecord.model_validate(json.loads(line)))
                if max_samples and len(records) >= max_samples:
                    break
    return root, records


def resize_to_height(img: np.ndarray, height: int, max_width: int) -> np.ndarray:
    """Resize a grayscale float image to ``height`` keeping aspect; squeeze if wider than max_width."""
    h, w = img.shape[:2]
    new_w = max(TIME_STRIDE, int(round(w * height / max(h, 1))))
    new_w = min(new_w, max_width)
    interp = cv2.INTER_AREA if h > height else cv2.INTER_LINEAR
    return cv2.resize(img, (new_w, height), interpolation=interp)


def prepare_line_image(gray_u8: np.ndarray, height: int, max_width: int) -> np.ndarray:
    """uint8 grayscale -> float32 in [0, 1] resized to the model height (shared by train + inference)."""
    img = gray_u8.astype(np.float32) / 255.0
    return resize_to_height(img, height, max_width)


@dataclass
class LineSample:
    image: np.ndarray  # (H, W) float32
    target: list[int]
    text: str
    language: str
    id: str


class _Rows:
    """An array cut into rows of different length. It lies in shared memory: a loader worker is only sent its name. That
    fits into the pipe to the worker, so the next one is started without waiting until this one has imported torch."""

    def __init__(self, data: np.ndarray, lengths: Iterable[int]):
        ends = np.cumsum([0, *lengths], dtype=np.int64)
        self.__setstate__((torch.from_numpy(data).share_memory_(), torch.from_numpy(ends).share_memory_()))

    def __getstate__(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.tensors

    def __setstate__(self, tensors: tuple[torch.Tensor, torch.Tensor]) -> None:
        self.tensors = tensors
        self.data, self.ends = (t.numpy() for t in tensors)

    def __getitem__(self, i: int) -> np.ndarray:
        return self.data[self.ends[i]:self.ends[i + 1]]


class _Strings:
    def __init__(self, strings: Iterable[str]):
        encoded = [s.encode("utf-8", "surrogatepass") for s in strings]
        self.rows = _Rows(np.frombuffer(bytearray().join(encoded), np.uint8), map(len, encoded))

    def __getitem__(self, i: int) -> str:
        return self.rows[i].tobytes().decode("utf-8", "surrogatepass")


class _Targets:
    def __init__(self, targets: list[list[int]]):
        lengths = [len(t) for t in targets]
        self.rows = _Rows(np.fromiter((t for target in targets for t in target), np.int32, sum(lengths)), lengths)

    def __getitem__(self, i: int) -> list[int]:
        return self.rows[i].tolist()


class _SampleFields(NamedTuple):
    image: str
    text: str
    language: str
    id: str


class _Records:
    """What a training sample needs of its record, without an object per record."""

    def __init__(self, records: list[LineRecord]):
        self.columns = [_Strings(getattr(r, field) for r in records) for field in _SampleFields._fields]
        self.count = len(records)

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, i: int) -> _SampleFields:
        return _SampleFields(*(column[i] for column in self.columns))


class LineDataset(Dataset):
    records: Any  # list[LineRecord], or _Records in a loader worker
    targets: Any  # list[list[int]], or _Targets in a loader worker

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        tokenizer: Tokenizer,
        height: int,
        max_width: int,
        max_samples: int | None = None,
        augment_probability: float = 0.0,
        seed: int = 0,
    ):
        with _gc_paused():
            self.root, self.records = load_line_records(manifest_path, split, max_samples)
        self.tok = tokenizer
        self.height = height
        self.max_width = max_width
        self.augment = DegradationConfig(probability=augment_probability, max_ops=2) if augment_probability else None
        self.seed = seed
        self.epoch = 0
        bad = {r.id: self.tok.unknown_chars(r.text) for r in self.records}
        bad = {k: v for k, v in bad.items() if v}
        if bad:
            sample = dict(list(bad.items())[:5])
            raise ValidationFailed(f"{len(bad)} labels contain code points outside the vocabulary, e.g. {sample}")
        with _gc_paused():
            self.targets = [self.tok.encode(r.text) for r in self.records]

    def for_workers(self) -> LineDataset:
        """A copy that gives the same samples and is quick to send to loader workers. As objects, two million records
        are pickled, unpickled and kept (3 GB) once per worker; here all workers read the same few arrays. The copy has
        no widths, so it cannot order batches."""
        if isinstance(self.records, _Records):
            return self
        ds = copy.copy(self)
        with _gc_paused():
            ds.records, ds.targets = _Records(self.records), _Targets(self.targets)
        return ds

    def leave_out_books(self, books: set[str]) -> list[str]:
        """Drop the records of ``books`` (``meta.cluster``) and return the book of each dropped record."""
        dropped = [r.meta["cluster"] for r in self.records if r.meta.get("cluster") in books]
        if dropped:
            keep = [i for i, r in enumerate(self.records) if r.meta.get("cluster") not in books]
            self.records, self.targets = [self.records[i] for i in keep], [self.targets[i] for i in keep]
        return dropped

    def __len__(self) -> int:
        return len(self.records)

    def scaled_width(self, i: int) -> int:
        r = self.records[i]
        return min(self.max_width, max(TIME_STRIDE, int(round(r.width * self.height / r.height))))

    def __getitem__(self, key) -> LineSample:
        i, epoch = split_key(key)
        epoch = self.epoch if epoch is None else epoch
        r = self.records[i]
        gray = read_gray(safe_join(self.root, r.image))
        img = gray.astype(np.float32) / 255.0
        if self.augment is not None:
            rng = np.random.default_rng([self.seed, epoch, i])
            img, _, _ = degrade(img, rng, self.augment, allow_geometric=True)
        img = resize_to_height(img, self.height, self.max_width)
        return LineSample(img, self.targets[i], r.text, r.language, r.id)


def split_key(key) -> tuple[int, int | None]:
    """Dataset keys are ``index`` or ``(index, epoch)``; the epoch travels with the key so persistent workers
    (which hold their own dataset copies) still use the right per-epoch augmentation seed."""
    if isinstance(key, tuple):
        return int(key[0]), int(key[1])
    return int(key), None


class EpochKeyedBatches(Sampler[list[tuple[int, int]]]):
    """Batch sampler for a persistent DataLoader: yields ``[(index, epoch), ...]`` for the current epoch and skips
    the first ``skip`` batches once (resume). ``order_fn(epoch)`` returns that epoch's list of index batches."""

    def __init__(self, order_fn):
        self.order_fn = order_fn
        self.epoch = 0
        self.skip = 0

    def set_epoch(self, epoch: int, skip: int = 0) -> None:
        self.epoch, self.skip = epoch, skip

    def __iter__(self):
        epoch, skip = self.epoch, self.skip
        self.skip = 0
        for batch in self.order_fn(epoch)[skip:]:
            yield [(i, epoch) for i in batch]

    def __len__(self) -> int:
        return max(0, len(self.order_fn(self.epoch)) - self.skip)


class ConcatLineDataset(Dataset):
    """Concatenation of LineDatasets that keeps width/target metadata and propagates the epoch."""

    def __init__(self, parts: list[LineDataset]):
        self.parts = parts
        self.targets = [t for p in parts for t in p.targets]

    def for_workers(self) -> ConcatLineDataset:
        """See ``LineDataset.for_workers``."""
        ds = copy.copy(self)
        ds.parts, ds.targets = [p.for_workers() for p in self.parts], []
        return ds

    @cached_property
    def starts(self) -> list[int]:
        """Number of the first sample of each part, and the number of samples."""
        return list(itertools.accumulate(map(len, self.parts), initial=0))

    def _locate(self, i: int) -> tuple[int, int]:
        """(part, record in that part) of sample ``i``."""
        if not 0 <= i < len(self):
            raise IndexError(i)
        k = bisect_right(self.starts, i) - 1
        return k, i - self.starts[k]

    @property
    def epoch(self) -> int:
        return self.parts[0].epoch

    @epoch.setter
    def epoch(self, value: int) -> None:
        for p in self.parts:
            p.epoch = value

    def __len__(self) -> int:
        return self.starts[-1]

    def scaled_width(self, i: int) -> int:
        k, j = self._locate(i)
        return self.parts[k].scaled_width(j)

    def __getitem__(self, key) -> LineSample:
        i, epoch = split_key(key)
        k, j = self._locate(i)
        return self.parts[k][j if epoch is None else (j, epoch)]


@dataclass
class Batch:
    images: torch.Tensor  # (B, 1, H, Wmax)
    widths: torch.Tensor  # (B,) true widths
    targets: torch.Tensor  # concatenated target ids
    target_lengths: torch.Tensor
    texts: list[str]
    languages: list[str]
    ids: list[str]

    def to(self, device: str) -> Batch:
        self.images = self.images.to(device, non_blocking=True)
        return self


def batch_width(width: int) -> int:
    """Width a batch is padded to: multiples of 16 up to 256, of 32 up to 512, then of 64 (all multiples of the time
    stride). The MPS backend compiles and keeps a program for every new width: about 50 MB and some seconds each. With
    multiples of 4 a training process reached 17 GB within 700 steps (ADR-0046)."""
    step = 16 if width <= 256 else 32 if width <= 512 else 64
    return math.ceil(width / step) * step


def collate_lines(samples: list[LineSample]) -> Batch:
    h = samples[0].image.shape[0]
    wmax = batch_width(max(s.image.shape[1] for s in samples))
    images = np.full((len(samples), 1, h, wmax), PAD_VALUE, dtype=np.float32)
    for k, s in enumerate(samples):
        images[k, 0, :, : s.image.shape[1]] = s.image
    targets = [t for s in samples for t in s.target]
    return Batch(
        images=torch.from_numpy(images),
        widths=torch.tensor([s.image.shape[1] for s in samples], dtype=torch.long),
        targets=torch.tensor(targets, dtype=torch.long),
        target_lengths=torch.tensor([len(s.target) for s in samples], dtype=torch.long),
        texts=[s.text for s in samples],
        languages=[s.language for s in samples],
        ids=[s.id for s in samples],
    )


class LanguageShares:
    """Which samples an epoch holds when languages have fixed shares of it (``data.language_shares``). An epoch is as
    long as the training set. Each language goes through its samples in random order, again and again, and the next
    epoch goes on where this one stopped: no sample is drawn a second time before all others of its language were drawn.
    The draw depends only on the seed, the epoch, the language and the number of its samples."""

    def __init__(self, languages: Sequence[str], shares: Mapping[str, float], seed: int):
        self.seed = seed
        by_language: dict[str, list[int]] = {}
        for i, language in enumerate(languages):
            by_language.setdefault(language, []).append(i)
        self.samples = {k: np.asarray(by_language[k], dtype=np.int64) for k in sorted(by_language)}
        self.quotas = self._quotas({k: len(v) for k, v in self.samples.items()}, shares)

    @staticmethod
    def _quotas(counts: dict[str, int], shares: Mapping[str, float]) -> dict[str, int]:
        """Samples per epoch of each language; they add up to the number of samples (largest remainders)."""
        if missing := sorted(set(shares) - set(counts)):
            raise ValidationFailed(f"data.language_shares names languages without training samples: {missing}")
        total, rest = sum(counts.values()), 1.0 - math.fsum(shares.values())
        others = sum(n for k, n in counts.items() if k not in shares)
        if others and rest <= SHARES_TOLERANCE:
            raise ValidationFailed("data.language_shares leave nothing for "
                                   f"{sorted(set(counts) - set(shares))}; name every language or leave room")
        if not others and abs(rest) > SHARES_TOLERANCE:
            raise ValidationFailed("data.language_shares name every language, so they must add up to 1")
        part = {k: shares[k] if k in shares else rest * n / others for k, n in counts.items()}
        whole = math.fsum(part.values())  # 1 but for rounding, which is several samples in two million
        exact = {k: total * p / whole for k, p in part.items()}
        quotas = {k: math.floor(v) for k, v in exact.items()}
        by_remainder = sorted(exact, key=lambda k: (quotas[k] - exact[k], k))
        for k in by_remainder[: total - sum(quotas.values())]:
            quotas[k] += 1
        return quotas

    def _draw(self, language: str, epoch: int) -> np.ndarray:
        samples, quota = self.samples[language], self.quotas[language]
        first, last = epoch * quota, (epoch + 1) * quota
        parts = [np.empty(0, dtype=np.int64)]
        for turn in range(first // len(samples), math.ceil(last / len(samples))):
            order = np.random.default_rng([self.seed, *language.encode(), turn]).permutation(samples)
            start = turn * len(samples)
            parts.append(order[max(0, first - start) : last - start])
        return np.concatenate(parts)

    def __call__(self, epoch: int) -> list[int]:
        return np.concatenate([self._draw(k, epoch) for k in self.samples]).tolist()

    def __len__(self) -> int:
        return sum(self.quotas.values())


class BucketBatchSampler(Sampler[list[int]]):
    """Shuffle, then group similar widths to reduce padding. Deterministic per (seed, epoch). ``draw`` chooses the
    samples of an epoch; without it an epoch is every sample once."""

    def __init__(self, widths: list[int], batch_size: int, seed: int, shuffle: bool = True, bucket_factor: int = 50,
                 draw: LanguageShares | None = None):
        self.widths = widths
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.bucket = batch_size * bucket_factor
        self.draw = draw
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[list[int]]:
        n = len(self.widths)
        if not self.shuffle:
            order = sorted(range(n), key=lambda i: self.widths[i])
            yield from (order[i : i + self.batch_size] for i in range(0, n, self.batch_size))
            return
        g = torch.Generator().manual_seed(self.seed * 1000 + self.epoch)
        perm = torch.randperm(n, generator=g).tolist()
        if self.draw is not None:  # as many samples as the training set has
            drawn = self.draw(self.epoch)
            perm = [drawn[i] for i in perm]
        batches: list[list[int]] = []
        for start in range(0, n, self.bucket):
            chunk = sorted(perm[start : start + self.bucket], key=lambda i: self.widths[i])
            batches.extend(chunk[i : i + self.batch_size] for i in range(0, len(chunk), self.batch_size))
        for j in torch.randperm(len(batches), generator=g).tolist():
            yield batches[j]

    def __len__(self) -> int:
        return math.ceil(len(self.widths) / self.batch_size)


def ctc_feasible(target: list[int], time_steps: int) -> bool:
    """CTC needs T >= L + number of adjacent repeats (a blank must separate repeats)."""
    repeats = sum(1 for a, b in zip(target, target[1:], strict=False) if a == b)
    return time_steps >= len(target) + repeats
