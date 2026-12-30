"""Validated YAML training configuration for the recognition model."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SerializerFunctionWrapHandler, model_serializer, model_validator

from strataocr.core.errors import ValidationFailed

SHARES_TOLERANCE = 1e-6


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExperimentCfg(_Cfg):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{2,63}$")
    seed: int = 42
    output_dir: str = "artifacts/experiments"
    artifact_root: str = Field("artifacts", description="models/ and tracking.sqlite live here")
    smoke_test: bool = False


class RecModelCfg(_Cfg):
    family: str = "strataocr-recognition-ctc"
    version: str = Field("0.1.0", pattern=r"^\d+\.\d+\.\d+$")
    track: Literal["strataocr-scratch"] = "strataocr-scratch"
    initialization: Literal["random"] = "random"
    pretrained_weights: Literal[False] = False
    input_height: int = 48
    max_width: int = 1024
    channels: list[int] = Field(default_factory=lambda: [32, 64, 128, 256])
    hidden_size: int = 256
    sequence_layers: int = 2
    sequence_model: Literal["bilstm", "none"] = "bilstm"
    dropout: float = Field(0.1, ge=0, lt=1)
    stem_downsample: bool = False  # architecture v0.2 (T-042)
    height_features: Literal["mean", "concat"] = "mean"  # architecture v0.3 (T-104)


class TokenizerCfg(_Cfg):
    type: Literal["unicode_codepoint", "hybrid_aksara"] = "unicode_codepoint"
    vocabulary: str


class DataSource(_Cfg):
    manifest: str
    split: str = "train"
    max_samples: int | None = None


class DataCfg(_Cfg):
    train_manifest: str
    train_split: str = "train"
    validation_manifest: str
    validation_split: str = "validation"
    license_purpose: Literal["training-commercial", "training-research"] = "training-commercial"
    verify_images: bool = True
    workers: int = Field(0, ge=0, le=16)
    batch_size: int = Field(32, ge=1)
    max_samples: int | None = None
    max_validation_samples: int | None = None
    augment_probability: float = Field(0.0, ge=0, le=1)
    extra_train: list[DataSource] = Field(default_factory=list, description="additional training sources")
    extra_validation: list[DataSource] = Field(default_factory=list, description="additional validation sources")
    language_shares: dict[str, float] | None = Field(
        None, description="part of each epoch drawn from a language, e.g. {en: 0.18}; languages that are not named "
                          "share the rest by their record counts. An epoch keeps its length.")

    @model_validator(mode="after")
    def _shares(self) -> DataCfg:
        shares = self.language_shares
        if shares is not None:
            if not shares or not all(0 < s <= 1 for s in shares.values()):
                raise ValueError("data.language_shares must name at least one language, each with a share in (0, 1]")
            if math.fsum(shares.values()) > 1 + SHARES_TOLERANCE:
                raise ValueError("data.language_shares add up to more than 1")
        return self

    @model_serializer(mode="wrap")
    def _dump(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Without shares the dump, and so the config's hash, is that of older versions: their runs still resume."""
        out = handler(self)
        if self.language_shares is None:
            out.pop("language_shares", None)
        return out


class TrainingCfg(_Cfg):
    epochs: int = Field(10, ge=1)
    max_steps: int | None = None
    learning_rate: float = Field(1e-3, gt=0)
    optimizer: Literal["adamw", "adam", "sgd"] = "adamw"
    weight_decay: float = 1e-4
    scheduler: Literal["cosine", "constant"] = "cosine"
    warmup_steps: int = 200
    gradient_clip_norm: float = 5.0
    grad_accum_steps: int = Field(1, ge=1)
    log_interval_steps: int = 20
    eval_interval_steps: int = 500
    checkpoint_interval_steps: int = 250
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    mixed_precision: bool = False
    max_nonfinite_steps: int = 20


class EvalCfg(_Cfg):
    metrics: list[str] = Field(default_factory=lambda: ["cer", "wer", "ger", "exact_line_accuracy"])
    normalize_unicode: Literal["NFC"] = "NFC"
    samples_to_log: int = 16


class RecognitionTrainConfig(_Cfg):
    task: Literal["recognition"] = "recognition"
    experiment: ExperimentCfg
    model: RecModelCfg = RecModelCfg()
    tokenizer: TokenizerCfg
    data: DataCfg
    training: TrainingCfg = TrainingCfg()
    evaluation: EvalCfg = EvalCfg()

    @model_validator(mode="after")
    def _checks(self) -> RecognitionTrainConfig:
        if self.model.input_height % 16:
            raise ValueError("model.input_height must be a multiple of 16")
        if self.model.max_width % 4:
            raise ValueError("model.max_width must be a multiple of 4")
        return self


def load_train_config(path: str | Path) -> RecognitionTrainConfig:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return RecognitionTrainConfig.model_validate(raw)
    except Exception as exc:
        raise ValidationFailed(f"invalid training config {path}: {exc}") from exc
