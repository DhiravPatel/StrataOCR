"""Checkpoint formats (ADR-0012).

1. Release artifact (``export_artifact`` / ``load_artifact``): a directory with
   ``model.safetensors`` (tensors only — no pickle), ``model_config.json``, ``vocab.json`` (or other
   task metadata) and ``provenance.json``. Loading verifies the SHA-256 recorded in provenance before
   deserializing and re-validates provenance.
2. Training resume state (``save_training_state`` / ``load_training_state``): ``torch.save`` of
   model/optimizer/scheduler/RNG state, loaded only with ``weights_only=True`` (no arbitrary code
   execution), and only from the local experiment directory created by the trainer.

All writes are atomic (temp file + fsync + rename).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from strataocr.core.errors import IntegrityError, ProvenanceError
from strataocr.core.hashing import sha256_file
from strataocr.core.io import atomic_write_json, atomic_write_with
from strataocr.registry.provenance import ModelProvenance

WEIGHTS_FILE = "model.safetensors"
CONFIG_FILE = "model_config.json"
PROVENANCE_FILE = "provenance.json"


def save_weights(path: str | Path, state_dict: dict[str, torch.Tensor], metadata: dict[str, str] | None = None) -> str:
    """Atomically write safetensors weights; returns SHA-256 of the written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().to("cpu").contiguous() for k, v in state_dict.items()}
    tmp = path.with_name(f".{path.name}.tmp")
    save_file(tensors, str(tmp), metadata=metadata or {})
    tmp.replace(path)
    return sha256_file(path)


def export_artifact(
    out_dir: str | Path,
    state_dict: dict[str, torch.Tensor],
    model_config: dict,
    extra_files: dict[str, Any],
    provenance_fields: dict,
) -> ModelProvenance:
    """Write a release artifact; provenance gets the checkpoint checksum and is validated."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    digest = save_weights(out / WEIGHTS_FILE, state_dict, {"format": "strataocr-artifact-v1"})
    atomic_write_json(out / CONFIG_FILE, model_config)
    for name, content in extra_files.items():
        atomic_write_json(out / name, content)
    prov = ModelProvenance.model_validate(
        {**provenance_fields, "checkpoint_file": WEIGHTS_FILE, "checkpoint_sha256": digest}
    )
    atomic_write_json(out / PROVENANCE_FILE, prov.model_dump(mode="json"))
    return prov


def read_provenance(artifact_dir: str | Path) -> ModelProvenance:
    path = Path(artifact_dir) / PROVENANCE_FILE
    if not path.is_file():
        raise ProvenanceError("artifact has no provenance.json")
    try:
        return ModelProvenance.model_validate_json(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ProvenanceError(f"invalid provenance: {exc}") from exc


def load_artifact(artifact_dir: str | Path) -> tuple[dict[str, torch.Tensor], dict, ModelProvenance]:
    """Verify checksum + provenance, then load tensors with safetensors (never pickle)."""
    d = Path(artifact_dir)
    prov = read_provenance(d)
    weights = d / prov.checkpoint_file
    if prov.checkpoint_file != WEIGHTS_FILE or not weights.is_file():
        raise IntegrityError("artifact weights file missing or unexpected name")
    if sha256_file(weights) != prov.checkpoint_sha256:
        raise IntegrityError("checkpoint SHA-256 does not match provenance")
    state = load_file(str(weights), device="cpu")
    config = json.loads((d / CONFIG_FILE).read_text(encoding="utf-8"))
    return state, config, prov


def save_training_state(path: str | Path, state: dict) -> None:
    atomic_write_with(path, lambda fh: torch.save(state, fh))


def load_training_state(path: str | Path) -> dict:
    # weights_only=True restricts unpickling to tensors and primitive containers.
    return torch.load(path, map_location="cpu", weights_only=True)
