"""Honest compute-backend detection (CPU / Apple MPS / CUDA)."""

from __future__ import annotations

import os
import platform
from dataclasses import asdict, dataclass

import psutil


@dataclass(frozen=True)
class DeviceInfo:
    requested: str
    selected: str
    reason: str
    cuda_available: bool
    cuda_device_name: str | None
    mps_available: bool
    mps_built: bool
    cpu_count: int
    total_memory_gb: float
    platform: str
    machine: str

    def to_dict(self) -> dict:
        return asdict(self)


def detect_device(requested: str = "auto") -> DeviceInfo:
    """Resolve ``requested`` ("auto"|"cpu"|"mps"|"cuda") to an available backend.

    Never silently claims an accelerator: if an explicit accelerator is requested and missing,
    raises RuntimeError. "auto" prefers CUDA, then MPS, then CPU and records why.
    """
    import torch

    requested = requested.lower()
    cuda = torch.cuda.is_available()
    mps_built = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_built())
    mps = bool(mps_built and torch.backends.mps.is_available())
    if requested == "auto":
        if cuda:
            selected, reason = "cuda", "auto: CUDA available"
        elif mps:
            selected, reason = "mps", "auto: Apple MPS available"
        else:
            selected, reason = "cpu", "auto: no accelerator available"
    elif requested == "cuda":
        if not cuda:
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        selected, reason = "cuda", "explicit"
    elif requested == "mps":
        if not mps:
            raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False")
        selected, reason = "mps", "explicit"
    elif requested == "cpu":
        selected, reason = "cpu", "explicit"
    else:
        raise ValueError(f"unknown device {requested!r}; expected auto|cpu|mps|cuda")
    return DeviceInfo(
        requested=requested,
        selected=selected,
        reason=reason,
        cuda_available=cuda,
        cuda_device_name=torch.cuda.get_device_name(0) if cuda else None,
        mps_available=mps,
        mps_built=mps_built,
        cpu_count=os.cpu_count() or 1,
        total_memory_gb=round(psutil.virtual_memory().total / 1e9, 2),
        platform=platform.platform(),
        machine=platform.machine(),
    )


KEEP_BYTES = 1_500_000_000  # unused MPS buffers a process may hold


TRAIN_SOFT_LIMIT = 0.3  # of the GPU memory Apple recommends (19 GB on a 24 GB machine)
TRAIN_KEEP_BYTES = 8_000_000_000  # a trainer empties the cache only beyond this


def set_training_gpu_limit(ratio: float = TRAIN_SOFT_LIMIT) -> None:
    """Let the MPS allocator return unused buffers by itself above ``ratio`` of the recommended GPU memory.

    ``torch.mps.empty_cache`` also deletes every compiled program, and they count as unused memory. A trainer that
    emptied the cache at every log step spent most of its time compiling the same programs again (ADR-0046). PyTorch
    reads the variable when the process first uses the GPU. A value set by the user is kept."""
    os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", str(ratio))


def trim_device_cache(device: str, keep_bytes: int = KEEP_BYTES) -> bool:
    """Give unused MPS buffers back when the allocator holds more than ``keep_bytes`` beyond what is in use.

    The allocator keeps freed buffers for reuse, but a page of another size needs other buffers: each new page size
    left about 1 GB behind. Emptying also deletes all compiled programs, which take seconds to build again: do not call
    this often with a small limit. Returns True when the cache was emptied."""
    if device != "mps":
        return False
    import torch

    if torch.mps.driver_allocated_memory() - torch.mps.current_allocated_memory() <= keep_bytes:
        return False
    torch.mps.empty_cache()
    return True
