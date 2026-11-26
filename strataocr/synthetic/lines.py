"""Synthetic text-line dataset generator (recognition).

Determinism: texts and per-sample parameters are drawn sequentially from
``np.random.default_rng([seed, split_idx, i, attempt])``; rendering uses an independent stream
``[seed, split_idx, i, 1_000_000]``. Output is identical for any worker count.

Split isolation: test texts are drawn first, then validation, then train; a text is never reused
in any other split (``isolate_by: [image, text]``).
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from strataocr import __version__
from strataocr.core.errors import ValidationFailed
from strataocr.core.hashing import sha256_file, sha256_json
from strataocr.core.io import atomic_write_text
from strataocr.core.unicode import LANGUAGE_SCRIPTS, scripts_in, validate_label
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
from strataocr.synthetic.corpus import CORPUS_VERSION, TextSampler
from strataocr.synthetic.degrade import DegradationConfig, degrade
from strataocr.synthetic.fonts import DEFAULT_FONT_DIR, DEFAULT_INVENTORY, FontRegistry, require_complex_shaping
from strataocr.synthetic.render import compose, render_line_mask, segment_runs, to_uint8

SPLIT_ORDER = ("test", "validation", "train")
GENERATOR_ID = f"strataocr.synthetic.lines {__version__}"


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetMeta(_Cfg):
    id: str
    name: str
    version: str = "0.1.0"
    description: str
    maintainer: str = "StrataOCR contributors"


class TextCfg(_Cfg):
    min_words: int = Field(1, ge=1)
    max_words: int = Field(5, ge=1)
    lexicon_weight: float = 0.65
    syllable_weight: float = 0.2
    numeric_weight: float = 0.15
    mix_language: str | None = "en"
    mix_prob: float = Field(0.0, ge=0, le=1)


class RenderCfg(_Cfg):
    font_size: tuple[int, int] = (22, 44)
    bold_prob: float = 0.3


class DegradeCfg(_Cfg):
    probability: float = 0.6
    max_ops: int = 3
    weights: dict[str, float] | None = None


class LinesConfig(_Cfg):
    generator: str = "lines"
    seed: int = 1234
    dataset: DatasetMeta
    output_dir: str
    languages: dict[str, float]
    splits: dict[str, int]
    text: TextCfg = TextCfg()
    render: RenderCfg = RenderCfg()
    degradation: DegradeCfg = DegradeCfg()
    workers: int = Field(4, ge=1, le=32)
    font_inventory: str | None = None
    font_dir: str | None = None


def load_lines_config(path: str | Path) -> LinesConfig:
    return LinesConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class SampleSpec:
    split: str
    index: int
    sample_id: str
    text: str
    language: str
    font_size: int
    font_ids: dict[str, str]  # script -> font id
    fallback_font_id: str
    render_seed: tuple[int, ...]


_REGISTRY: FontRegistry | None = None


def _registry(inventory: str, font_dir: str) -> FontRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = FontRegistry.load(inventory, font_dir)
    return _REGISTRY


def _pick_fonts(
    reg: FontRegistry, text: str, lang: str, rng: np.random.Generator, bold: bool
) -> tuple[dict[str, str], str]:
    weight = "bold" if bold else "regular"
    chosen: dict[str, str] = {}
    for script in sorted(set(scripts_in(text)) | {LANGUAGE_SCRIPTS[lang]}):
        options = reg.for_script(script, weight)
        if not options:
            raise ValidationFailed(f"no approved font for script {script}")
        chosen[script] = options[int(rng.integers(0, len(options)))].id
    latin = reg.for_script("Latin", weight)
    fallback = chosen.get("Latin") or latin[int(rng.integers(0, len(latin)))].id
    return chosen, fallback


def plan_samples(cfg: LinesConfig, reg: FontRegistry) -> list[SampleSpec]:
    cmaps = {}
    for script in sorted({LANGUAGE_SCRIPTS[lang] for lang in cfg.languages}):
        fonts = reg.for_script(script)
        if not fonts:
            raise ValidationFailed(f"no approved font for script {script}")
        cmaps[script] = frozenset.intersection(*[f.cmap for f in fonts])
    sampler = TextSampler(cfg.text.lexicon_weight, cfg.text.syllable_weight, cfg.text.numeric_weight, cmaps=cmaps)
    langs = sorted(cfg.languages)
    probs = np.array([cfg.languages[lang] for lang in langs], dtype=np.float64)
    probs /= probs.sum()
    used: set[str] = set()
    specs: list[SampleSpec] = []
    for split in SPLIT_ORDER:
        n = cfg.splits.get(split, 0)
        split_idx = SPLIT_ORDER.index(split)
        for i in range(n):
            for attempt in range(200):
                rng = np.random.default_rng([cfg.seed, split_idx, i, attempt])
                lang = langs[int(rng.choice(len(langs), p=probs))]
                mix = cfg.text.mix_language if cfg.text.mix_language != lang else None
                text = sampler.line(lang, rng, cfg.text.min_words, cfg.text.max_words, mix, cfg.text.mix_prob)
                if text in used or validate_label(text):
                    continue
                present = scripts_in(text)
                if present and LANGUAGE_SCRIPTS[lang] not in present:
                    continue  # a line labeled with language L must contain L's script (or be script-neutral)
                size = int(rng.integers(cfg.render.font_size[0], cfg.render.font_size[1] + 1))
                font_ids, fallback = _pick_fonts(reg, text, lang, rng, bool(rng.random() < cfg.render.bold_prob))
                try:
                    segment_runs(text, {sc: reg.by_id[f] for sc, f in font_ids.items()}, reg.by_id[fallback])
                except ValidationFailed:
                    continue
                used.add(text)
                specs.append(
                    SampleSpec(
                        split,
                        i,
                        f"{split}-{i:07d}",
                        text,
                        lang,
                        size,
                        font_ids,
                        fallback,
                        (cfg.seed, split_idx, i, 1_000_000),
                    )
                )
                break
            else:
                raise ValidationFailed(
                    f"could not draw a unique valid text for {split}[{i}]; corpus too small for split size"
                )
    return specs


def _render_one(args: tuple[SampleSpec, str, str, str, dict]) -> dict:
    spec, out_dir, inventory, font_dir, deg = args
    reg = _registry(inventory, font_dir)
    primary = {s: reg.by_id[f] for s, f in spec.font_ids.items()}
    runs = segment_runs(spec.text, primary, reg.by_id[spec.fallback_font_id])
    rng = np.random.default_rng(list(spec.render_seed))
    mask = render_line_mask(runs, spec.font_size)
    img = compose(mask, rng)
    dcfg = DegradationConfig(probability=deg["probability"], max_ops=deg["max_ops"])
    if deg.get("weights"):
        dcfg.weights = deg["weights"]
    img, ops, _ = degrade(img, rng, dcfg, allow_geometric=True)
    arr = to_uint8(img)
    rel = f"images/{spec.split}/{spec.sample_id}.png"
    path = Path(out_dir) / rel
    if not cv2.imwrite(str(path), arr, [cv2.IMWRITE_PNG_COMPRESSION, 6]):
        raise OSError(f"failed to write {path}")
    return {
        "id": spec.sample_id,
        "image": rel,
        "sha256": sha256_file(path),
        "text": spec.text,
        "language": spec.language,
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "meta": {
            "font_ids": spec.font_ids,
            "fallback_font_id": spec.fallback_font_id,
            "font_size": spec.font_size,
            "degradations": ops,
            "text_source": CORPUS_VERSION,
        },
    }


def generate_lines(cfg: LinesConfig, *, overwrite: bool = False, repo_root: Path | None = None) -> Path:
    require_complex_shaping()
    root = repo_root or Path.cwd()
    out = (root / cfg.output_dir).resolve()
    if out.exists():
        if not overwrite:
            raise ValidationFailed(f"output directory {cfg.output_dir} exists; pass overwrite to replace it")
        if not (out / "manifest.yaml").exists() and any(out.iterdir()):
            raise ValidationFailed("refusing to overwrite a non-empty directory that is not a StrataOCR dataset")
    final_out = out
    out = out.parent / f".{out.name}.partial"
    if out.exists():
        shutil.rmtree(out)
    inventory = str(Path(cfg.font_inventory) if cfg.font_inventory else DEFAULT_INVENTORY)
    font_dir = str(Path(cfg.font_dir) if cfg.font_dir else DEFAULT_FONT_DIR)
    reg = _registry(inventory, font_dir)
    specs = plan_samples(cfg, reg)
    for split in cfg.splits:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
    deg = cfg.degradation.model_dump()
    jobs = [(s, str(out), inventory, font_dir, deg) for s in specs]
    if cfg.workers > 1:
        with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
            records = list(pool.map(_render_one, jobs, chunksize=32))
    else:
        records = [_render_one(j) for j in jobs]

    splits: dict[str, SplitEntry] = {}
    for split in SPLIT_ORDER:
        recs = sorted((r for r in records if r["id"].startswith(f"{split}-")), key=lambda r: r["id"])
        if not recs:
            continue
        ann = out / f"{split}.jsonl"
        ann.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in recs), "utf-8")
        splits[split] = SplitEntry(annotations=f"{split}.jsonl", sha256=sha256_file(ann), count=len(recs))

    langs = sorted(cfg.languages)
    scripts = sorted({LANGUAGE_SCRIPTS[lang] for lang in langs} | ({"Latin"} if cfg.text.mix_prob > 0 else set()))
    config_hash = sha256_json(cfg.model_dump(mode="json"))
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
            source_description="Rendered by the StrataOCR synthetic generator from repository-authored lexicons, "
            "Unicode syllable generators and structured tokens using approved OFL-1.1 fonts.",
            generator=GENERATOR_ID,
            generator_config_sha256=config_hash,
        ),
        license=LicenseInfo(
            spdx="LicenseRef-StrataOCR-Synthetic",
            evidence="All inputs are repository-authored (CC0-1.0 lexicons) or OFL-1.1 fonts pinned by SHA-256 in "
            "configs/fonts/inventory.yaml. OFL permits use of fonts to render documents/images.",
            license_url="docs/data-governance/license-policy.md",
            verified=True,
            verified_by=f"automated: {GENERATOR_ID}",
            verified_on=date.today(),
            commercial_use=Permission.allowed,
            redistribution=Permission.allowed,
            derivatives=Permission.allowed,
            model_weights_redistribution=Permission.allowed,
            attribution_required=False,
            components=["OFL-1.1: Noto fonts (configs/fonts/inventory.yaml)", "CC0-1.0: StrataOCR lexicons"],
        ),
        privacy=Privacy(
            contains_personal_data=False,
            consent_status="not_applicable",
            notes="Synthetic text; numbers/IDs are random and not real personal data.",
        ),
        tasks=[Task.recognition],
        languages=langs,
        scripts=scripts,
        annotation=AnnotationFormat(format="strata-lines-jsonl", version=1),
        split_policy=SplitPolicy(
            description="Texts are unique across all splits (test drawn first). Fonts are shared across splits; "
            "font-disjoint evaluation requires a separate config.",
            isolate_by=["image", "text"],
        ),
        root=".",
        splits=splits,
        notes=f"seed={cfg.seed}; generator config sha256={config_hash}",
        known_limitations=[
            "Synthetic only: not representative of real scanned documents; real held-out data is required "
            "before any accuracy claim.",
            "Lexicons are small; language models learned from them will be weak.",
            "Syllable-generated words may be orthographically implausible.",
        ],
    )
    atomic_write_text(out / "manifest.yaml", dump_manifest(manifest))
    atomic_write_text(out / "generator_config.yaml", yaml.safe_dump(cfg.model_dump(mode="json"), allow_unicode=True))
    # Swap the completed dataset into place; a crash earlier leaves only the .partial directory.
    if final_out.exists():
        shutil.rmtree(final_out)
    out.rename(final_out)
    return final_out / "manifest.yaml"
