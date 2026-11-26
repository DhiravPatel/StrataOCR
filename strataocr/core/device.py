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
