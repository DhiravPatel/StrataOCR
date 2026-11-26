"""Model artifact provenance (ADR-0003).

Track A ("strataocr-scratch") artifacts MUST declare ``initialization_method == "random"`` and
``pretrained_weights_used is False``. Any contradiction (e.g. a parent checkpoint, or
pretrained flags) is rejected at construction time, so invalid provenance cannot be serialized.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROVENANCE_VERSION = 1


class DatasetRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    version: str
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    splits_used: dict[str, str] = Field(description="split -> annotation sha256")
    license_purpose: str
    license_allowed: bool
    research_only: bool = False


class ModelProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provenance_version: int = PROVENANCE_VERSION
    model_name: str
    model_family: str
    model_version: str = Field(pattern=r"^\d+\.\d+\.\d+([-+][0-9A-Za-z.-]+)?$")
    task: Literal["recognition", "detection", "layout", "table", "handwriting", "classification"]
    track: Literal["strataocr-scratch", "research-external"]
    architecture: str
    architecture_version: str
    initialization_method: str
    initialization_detail: str | None = None
    pretrained_weights_used: bool
    parent_checkpoint_sha256: str | None = None
    external_weights_source: str | None = None
    datasets: list[DatasetRef] = Field(min_length=1)
    training_config: dict
    training_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    git_commit: str
    seed: int
    framework_versions: dict[str, str]
    device: dict
    tokenizer_sha256: str | None = None
    checkpoint_file: str
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    parameter_count: int = Field(gt=0)
    created_at: datetime
    training_summary: dict = Field(default_factory=dict)
    evaluation: dict = Field(default_factory=dict)
    research_only: bool = False
    smoke_test: bool = Field(
        default=False, description="True for laptop smoke runs: proves the pipeline, not useful accuracy"
    )

    @model_validator(mode="after")
    def _track_rules(self) -> ModelProvenance:
        if self.track == "strataocr-scratch":
            if self.initialization_method != "random":
                raise ValueError("strataocr-scratch artifacts require initialization_method == 'random'")
            if self.pretrained_weights_used:
                raise ValueError("strataocr-scratch artifacts must have pretrained_weights_used == false")
            if self.external_weights_source:
                raise ValueError("strataocr-scratch artifacts cannot declare external_weights_source")
        else:
            if self.pretrained_weights_used and not self.external_weights_source:
                raise ValueError("research-external artifacts using pretrained weights must name the source")
        if any(d.research_only for d in self.datasets) and not self.research_only:
            raise ValueError("artifact trained on research-only data must be marked research_only")
        if any(not d.license_allowed for d in self.datasets):
            raise ValueError("artifact references a dataset whose license check did not pass")
        return self
