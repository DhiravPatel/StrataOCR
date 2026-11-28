"""Line-recognition data loading: manifest-driven dataset, width bucketing and CTC collation."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from strataocr.core.errors import ValidationFailed
from strataocr.core.io import safe_join
from strataocr.data.manifest import LineRecord, load_manifest, manifest_data_root
from strataocr.recognition.model import TIME_STRIDE
from strataocr.recognition.tokenizer import CodepointTokenizer
from strataocr.synthetic.degrade import DegradationConfig, degrade

PAD_VALUE = 1.0  # white paper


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


class LineDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        tokenizer: CodepointTokenizer,
        height: int,
        max_width: int,
        max_samples: int | None = None,
        augment_probability: float = 0.0,
        seed: int = 0,
    ):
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
        self.targets = [self.tok.encode(r.text) for r in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def scaled_width(self, i: int) -> int:
        r = self.records[i]
        return min(self.max_width, max(TIME_STRIDE, int(round(r.width * self.height / r.height))))

    def __getitem__(self, key) -> LineSample:
        i, epoch = split_key(key)
        epoch = self.epoch if epoch is None else epoch
        r = self.records[i]
        path = safe_join(self.root, r.image)
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValidationFailed(f"cannot decode image for record {r.id}")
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
        self.index: list[tuple[int, int]] = [(k, i) for k, p in enumerate(parts) for i in range(len(p))]
        self.targets = [t for p in parts for t in p.targets]

    @property
    def epoch(self) -> int:
        return self.parts[0].epoch

    @epoch.setter
    def epoch(self, value: int) -> None:
        for p in self.parts:
            p.epoch = value

    def __len__(self) -> int:
        return len(self.index)

    def scaled_width(self, i: int) -> int:
        k, j = self.index[i]
        return self.parts[k].scaled_width(j)

    def __getitem__(self, key) -> LineSample:
        i, epoch = split_key(key)
        k, j = self.index[i]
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


def collate_lines(samples: list[LineSample]) -> Batch:
    h = samples[0].image.shape[0]
    wmax = max(s.image.shape[1] for s in samples)
    wmax = int(math.ceil(wmax / TIME_STRIDE) * TIME_STRIDE)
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


class BucketBatchSampler(Sampler[list[int]]):
    """Shuffle, then group similar widths to reduce padding. Deterministic per (seed, epoch)."""

    def __init__(self, widths: list[int], batch_size: int, seed: int, shuffle: bool = True, bucket_factor: int = 50):
        self.widths = widths
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.bucket = batch_size * bucket_factor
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
