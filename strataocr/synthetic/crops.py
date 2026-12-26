"""Word-crop recognition dataset cut from synthetic *pages* (T-031).

Line images (``lines.py``) are rendered and degraded at line scale. At inference, however, the recognizer
sees crops cut from whole pages that were blurred, downscaled, warped, etc. at page scale, through the
pipeline's own ``crop_word``. This generator reproduces that exactly. Pages come from ``render_page``,
crops from ``strataocr.pipeline.ocr.crop_word`` with the pipeline's padding, and box jitter simulates
detector localization error. The labels are the exact word texts.
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from strataocr import __version__
from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_file, sha256_json
from strataocr.core.io import atomic_write_text
from strataocr.core.unicode import LANGUAGE_SCRIPTS
from strataocr.data.manifest import (
    AnnotationFormat,
    DatasetInfo,
    DatasetManifest,
    LicenseInfo,
    Origin,
    OriginType,
    Permission,
    Privacy,
    SplitEntry,
    SplitPolicy,
    Task,
    dump_manifest,
)
from strataocr.synthetic.fonts import require_complex_shaping
from strataocr.synthetic.pages import GENERATOR_ID as PAGES_GENERATOR_ID
from strataocr.synthetic.pages import (
    LAYOUTS,
    SPLIT_ORDER,
    PagesDatasetMeta,
    config_dict,
    license_evidence,
    render_page,
    text_components,
)

# Crops are cut from pages rendered by the pages generator, so its revision is part of this generator's identity.
GENERATOR_ID = f"strataocr.synthetic.crops {__version__} via [{PAGES_GENERATOR_ID}]"


class CropsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    generator: str = "crops"
    seed: int = 4242
    dataset: PagesDatasetMeta
    output_dir: str
    languages: dict[str, float]
    mix_language: str = "en"
    mix_prob: float = Field(0.1, ge=0, le=1)
    layouts: dict[str, float] = Field(default_factory=lambda: {k: 1.0 for k in LAYOUTS})
    pages: dict[str, int] = Field(description="pages rendered per split")
    words_per_page: int = Field(40, ge=1, description="max crops sampled per page")
    page_width: tuple[int, int] = (760, 960)
    body_font_size: tuple[int, int] = (14, 24)
    degradation_probability: float = 0.7
    geometric_probability: float = 0.3
    crop_pad: float = 0.25
    crop_pad_x: float = 0.0
    jitter: float = Field(0.08, ge=0, le=0.3, description="box jitter as a fraction of word height")
    font_inventory: str | None = None  # T-062; see PagesConfig.font_inventory
    print_realism: float | None = Field(None, ge=0, le=1)  # T-062; see PagesConfig.print_realism
    letter_spacing: float | None = Field(None, ge=0, le=1)  # T-062; see PagesConfig.letter_spacing
    oblique: float | None = Field(None, ge=0, le=1)  # T-066; see PagesConfig.oblique
    syllables: Literal["v2"] | None = None  # T-066; see PagesConfig.syllables
    long_s: float | None = Field(None, ge=0, le=1)  # T-089; see PagesConfig.long_s
    text: Literal["v2", "v3", "v4"] | None = None  # ADR-0037; see PagesConfig.text
    old_print: float | None = Field(None, ge=0, le=1)  # T-103; see PagesConfig.old_print
    worn_print: float | None = Field(None, ge=0, le=1)  # see PagesConfig.worn_print
    # T-096 / ADR-0032: cut word boxes taller than wide upright, as the served pipeline reads them
    # (PipelineConfig.tall_words="upright"). False keeps every earlier dataset byte-identical; set it for new
    # recognizer training data.
    upright_tall_words: bool = False
    workers: int = Field(4, ge=1, le=32)


def _page_config(cfg: CropsConfig) -> dict:
    return {
        "generator": "pages",
        "seed": cfg.seed,
        "dataset": cfg.dataset.model_dump(),
        "output_dir": cfg.output_dir,
        "languages": cfg.languages,
        "mix_language": cfg.mix_language,
        "mix_prob": cfg.mix_prob,
        "layouts": cfg.layouts,
        "splits": cfg.pages,
        "page_width": list(cfg.page_width),
        "body_font_size": list(cfg.body_font_size),
        "degradation_probability": cfg.degradation_probability,
        "geometric_probability": cfg.geometric_probability,
        "workers": 1,
        **({"font_inventory": cfg.font_inventory} if cfg.font_inventory else {}),
        **({"print_realism": cfg.print_realism} if cfg.print_realism else {}),
        **({"letter_spacing": cfg.letter_spacing} if cfg.letter_spacing else {}),
        **({"oblique": cfg.oblique} if cfg.oblique else {}),
        **({"syllables": cfg.syllables} if cfg.syllables else {}),
        **({"long_s": cfg.long_s} if cfg.long_s else {}),
        **({"text": cfg.text} if cfg.text else {}),
        **({"old_print": cfg.old_print} if cfg.old_print else {}),
        **({"worn_print": cfg.worn_print} if cfg.worn_print else {}),
    }


def _job(args: tuple[dict, dict, str, int, int, str]) -> list[dict]:
    from strataocr.pipeline.ocr import crop_word  # imported lazily: keeps worker start-up light

    cfg_dict, page_cfg, split, split_idx, index, out_dir = args
    cfg = CropsConfig.model_validate(cfg_dict)
    img, regions, meta = render_page(page_cfg, split_idx, index)
    rng = np.random.default_rng([cfg.seed, split_idx, index, 7])
    words = [r for r in regions if r.get("text") and r.get("level") == "word"]
    if len(words) > cfg.words_per_page:
        pick = rng.choice(len(words), size=cfg.words_per_page, replace=False)
        words = [words[int(k)] for k in sorted(pick)]
    out = []
    for k, r in enumerate(words):
        poly = np.array(r["polygon"], np.float64)
        h = float(np.ptp(poly[:, 1])) or 1.0
        if cfg.jitter:
            poly = poly + rng.uniform(-cfg.jitter * h, cfg.jitter * h, size=poly.shape)
        crop = crop_word(img, poly, cfg.crop_pad, cfg.crop_pad_x, upright=cfg.upright_tall_words)
        if min(crop.shape) < 4:
            continue
        rid = f"{split}-{index:06d}-{k:03d}"
        rel = f"images/{split}/{rid}.png"
        path = Path(out_dir) / rel
        if not cv2.imwrite(str(path), crop):
            raise OSError(f"failed to write {path}")
        out.append(
            {
                "id": rid,
                "image": rel,
                "sha256": sha256_file(path),
                "text": r["text"],
                "language": r["language"],
                "width": int(crop.shape[1]),
                "height": int(crop.shape[0]),
                "meta": {
                    "page": f"{split}-{index:06d}",
                    "layout": meta["layout"],
                    "category": r["category"],
                    "page_degradations": meta["degradations"],
                },
            }
        )
    return out


def generate_crops(cfg: CropsConfig, *, overwrite: bool = False, repo_root: Path | None = None) -> Path:
    require_complex_shaping()
    out = ((repo_root or Path.cwd()) / cfg.output_dir).resolve()
    if out.exists():
        if not overwrite:
            raise ValidationFailed(f"output directory {cfg.output_dir} exists; pass overwrite to replace it")
        if not (out / "manifest.yaml").exists() and any(out.iterdir()):
            raise ValidationFailed("refusing to overwrite a non-empty directory that is not a StrataOCR dataset")
    final_out, out = out, out.parent / f".{out.name}.partial"
    if out.exists():
        shutil.rmtree(out)
    cfg_dict, page_cfg = config_dict(cfg), _page_config(cfg)
    jobs = []
    for split in SPLIT_ORDER:
        if cfg.pages.get(split):
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            jobs += [
                (cfg_dict, page_cfg, split, SPLIT_ORDER.index(split), i, str(out)) for i in range(cfg.pages[split])
            ]
    if cfg.workers > 1:
        with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
            results = list(pool.map(_job, jobs, chunksize=2))
    else:
        results = [_job(j) for j in jobs]
    records = [r for rs in results for r in rs]
    splits = {}
    for split in SPLIT_ORDER:
        recs = [r for r in records if r["id"].startswith(f"{split}-")]
        if recs:
            ann = out / f"{split}.jsonl"
            ann.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in recs), "utf-8")
            splits[split] = SplitEntry(annotations=f"{split}.jsonl", sha256=sha256_file(ann), count=len(recs))
    langs = sorted({r["language"] for r in records})
    config_hash = sha256_json(cfg_dict)
    manifest = DatasetManifest(
        dataset=DatasetInfo(
            id=cfg.dataset.id,
            name=cfg.dataset.name,
            version=cfg.dataset.version,
            description=cfg.dataset.description,
            maintainer=cfg.dataset.maintainer,
            collection_date=date.today(),
        ),
        origin=Origin(
            type=OriginType.synthetic,
            generator=GENERATOR_ID,
            generator_config_sha256=config_hash,
            source_description="Word crops cut with the inference crop function from synthetic pages "
            "rendered from repository-authored lexicons and approved OFL-1.1 fonts.",
        ),
        license=LicenseInfo(
            spdx="LicenseRef-StrataOCR-Synthetic",
            license_url="docs/data-governance/license-policy.md",
            evidence=license_evidence(cfg.text),
            verified=True,
            verified_by=f"automated: {GENERATOR_ID}",
            verified_on=date.today(),
            commercial_use=Permission.allowed,
            redistribution=Permission.allowed,
            derivatives=Permission.allowed,
            model_weights_redistribution=Permission.allowed,
            attribution_required=bool(cfg.text),
            components=[f"OFL-1.1: {'Noto fonts' if not cfg.font_inventory else 'fonts'} "
                        f"({cfg.font_inventory or 'configs/fonts/inventory.yaml'})", "CC0-1.0: StrataOCR lexicons",
                        *text_components(cfg.text)],
        ),
        privacy=Privacy(contains_personal_data=False, consent_status="not_applicable"),
        tasks=[Task.recognition],
        languages=langs,
        scripts=sorted({LANGUAGE_SCRIPTS[k] for k in langs}),
        annotation=AnnotationFormat(format="strata-lines-jsonl", version=1),
        split_policy=SplitPolicy(
            description="Crops of a page stay within one split (pages are rendered from "
            "per-split seeds); words from the small lexicons recur across splits.",
            isolate_by=["image"],
        ),
        splits=splits,
        notes=f"seed={cfg.seed}; generator config sha256={config_hash}",
        known_limitations=["Synthetic pages only.", "Word-level crops: no inter-word context."],
    )
    atomic_write_text(out / "manifest.yaml", dump_manifest(manifest))
    if final_out.exists():
        shutil.rmtree(final_out)
    out.rename(final_out)
    return final_out / "manifest.yaml"
