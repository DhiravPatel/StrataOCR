"""`strataocr` command-line interface (argparse; no extra dependencies)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from strataocr import __version__
from strataocr.core.errors import StrataError


def _print(obj, as_json: bool) -> None:
    if as_json or isinstance(obj, (dict, list)):
        print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    else:
        print(obj)


def _confirm(prompt: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        return False
    return input(f"{prompt} [y/N] ").strip().lower() in ("y", "yes")


# ----------------------------------------------------------------------------- commands
def cmd_version(args) -> int:
    from strataocr.core.env import git_commit, runtime_versions

    _print({"strataocr": __version__, "git_commit": git_commit(), **runtime_versions()}, args.json)
    return 0


def cmd_doctor(args) -> int:
    import shutil

    from PIL import features

    from strataocr.core.device import detect_device

    checks = []
    dev = detect_device("auto")
    checks.append({"check": "compute_backend", "ok": True, "detail": dev.to_dict()})
    checks.append(
        {
            "check": "pillow_raqm_complex_shaping",
            "ok": bool(features.check("raqm")),
            "detail": "required for Indic synthetic rendering",
        }
    )
    try:
        from strataocr.synthetic.fonts import FontRegistry

        reg = FontRegistry.load()
        checks.append({"check": "approved_fonts", "ok": True, "detail": f"{len(reg.fonts)} fonts verified"})
    except StrataError as exc:
        checks.append({"check": "approved_fonts", "ok": False, "detail": exc.message})
    try:
        import pypdfium2  # noqa: F401

        checks.append({"check": "pdf_rasterizer", "ok": True, "detail": "pypdfium2 available"})
    except ImportError:
        checks.append({"check": "pdf_rasterizer", "ok": False, "detail": "pypdfium2 missing"})
    usage = shutil.disk_usage(".")
    checks.append({"check": "disk_free_gb", "ok": usage.free > 5e9, "detail": round(usage.free / 1e9, 1)})
    checks.append({"check": "docker", "ok": shutil.which("docker") is not None, "detail": shutil.which("docker")})
    from strataocr.registry.registry import ModelRegistry

    reg_models = ModelRegistry(args.artifacts)
    for fam in ("strataocr-recognition-ctc", "strataocr-detection-seg"):
        act = reg_models.active(fam)
        checks.append(
            {
                "check": f"active_model:{fam}",
                "ok": act is not None,
                "detail": f"{act['version']} ({act['status']})" if act else "none activated",
            }
        )
    ok = all(c["ok"] for c in checks if c["check"] in ("pillow_raqm_complex_shaping", "approved_fonts"))
    if args.json:
        _print({"ok": ok, "checks": checks}, True)
    else:
        for c in checks:
            print(f"[{'ok' if c['ok'] else '!!'}] {c['check']}: {c['detail']}")
    return 0 if ok else 1


def cmd_fonts_verify(args) -> int:
    from strataocr.synthetic.fonts import FontRegistry

    reg = FontRegistry.load()
    _print(
        [{"id": f.id, "license": f.license, "scripts": f.scripts, "glyphs": len(f.cmap)} for f in reg.fonts], args.json
    )
    return 0


def cmd_synthetic_generate(args) -> int:
    import yaml

    cfg_raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    gen = cfg_raw.get("generator", "lines")
    cfg: Any
    if gen == "lines":
        from strataocr.synthetic.lines import LinesConfig, generate_lines

        cfg = LinesConfig.model_validate(cfg_raw)
        if args.workers:
            cfg.workers = args.workers
        manifest = generate_lines(cfg, overwrite=args.overwrite)
    elif gen == "pages":
        from strataocr.synthetic.pages import PagesConfig, generate_pages

        cfg = PagesConfig.model_validate(cfg_raw)
        if args.workers:
            cfg.workers = args.workers
        manifest = generate_pages(cfg, overwrite=args.overwrite)
    elif gen == "crops":
        from strataocr.synthetic.crops import CropsConfig, generate_crops

        cfg = CropsConfig.model_validate(cfg_raw)
        if args.workers:
            cfg.workers = args.workers
        manifest = generate_crops(cfg, overwrite=args.overwrite)
    else:
        raise StrataError(f"unknown generator {gen}")
    print(f"dataset written: {manifest}")
    from strataocr.data.validate import validate_dataset

    rep = validate_dataset(manifest)
    print(
        f"validation: {'PASSED' if rep.passed else 'FAILED'} ({len(rep.errors)} errors, {len(rep.warnings)} warnings)"
    )
    return 0 if rep.passed else 3


def cmd_dataset_validate(args) -> int:
    from strataocr.data.validation_memory import validate_or_forget  # always in full

    rep = validate_or_forget(args.manifest, args.artifacts, purpose=args.purpose, verify_images=not args.skip_images)
    d = rep.to_dict()
    if args.json:
        _print(d, True)
    else:
        print(f"dataset: {d['dataset_id']} v{d['dataset_version']}  purpose: {d['purpose']}")
        print(f"license allowed: {d['license'].get('allowed')}  research_only: {d['license'].get('research_only')}")
        for split, s in d["stats"].get("splits", {}).items():
            print(f"  {split}: {s['records']} records, languages {s['languages']}")
        for i in d["issues"]:
            print(
                f"  [{i['severity']}] {i['code']}: {i['message']}"
                + (f" ({i.get('record_id')})" if i.get("record_id") else "")
            )
        print("RESULT:", "PASSED" if rep.passed else "FAILED (fail closed)")
    return 0 if rep.passed else 3  # spec §18: validation failure


def cmd_dataset_card(args) -> int:
    from strataocr.data.card import write_dataset_card

    print(write_dataset_card(args.manifest))
    return 0


def cmd_train(args) -> int:
    import yaml

    task = (yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}).get("task", "recognition")
    if task == "recognition":  # chosen and measured for this trainer only (ADR-0046)
        from strataocr.core.device import set_training_gpu_limit

        set_training_gpu_limit()  # before anything touches the GPU
    cfg: Any
    trainer_cls: Any
    if task == "detection":
        from strataocr.training.detection import DetectionTrainer, load_detection_config

        cfg = load_detection_config(args.config)
        trainer_cls = DetectionTrainer
    elif task == "layout":
        from strataocr.training.layout import LayoutTrainer, load_layout_config

        cfg = load_layout_config(args.config)
        trainer_cls = LayoutTrainer
    elif task == "table":
        from strataocr.training.tables import TableTrainer, load_table_config

        cfg = load_table_config(args.config)
        trainer_cls = TableTrainer
    elif task == "classification":
        from strataocr.training.classification import ClassificationTrainer, load_classification_config

        cfg = load_classification_config(args.config)
        trainer_cls = ClassificationTrainer
    elif task == "recognition":
        from strataocr.training.config import load_train_config
        from strataocr.training.recognition import RecognitionTrainer

        cfg = load_train_config(args.config)
        trainer_cls = RecognitionTrainer
    else:
        raise StrataError(f"unsupported training task {task!r}")
    if args.smoke_test:
        cfg.experiment.smoke_test = True
        cfg.training.max_steps = args.max_steps or 30
        cfg.training.eval_interval_steps = cfg.training.max_steps
        cfg.data.max_samples = min(cfg.data.max_samples or 512, 512)
        if task == "recognition":
            cfg.data.max_validation_samples = 128
        elif "max_validation_pages" in type(cfg.data).model_fields:
            cfg.data.max_validation_pages = 5
    elif args.max_steps:
        cfg.training.max_steps = args.max_steps
    if args.device:
        cfg.training.device = args.device
    run_dir = Path(args.resume).resolve() if args.resume else None
    trainer = trainer_cls(cfg, repo_root=Path.cwd(), run_dir=run_dir, full_validation=args.full_validation)
    result = trainer.train(resume=bool(args.resume), dry_run=args.dry_run)
    out = {
        "status": result.status,
        "run_dir": str(result.run_dir),
        "steps": result.steps,
        "best_validation_metric": result.best_metric, "metric": "cer" if task == "recognition" else "f_score",
        "artifact": str(result.artifact_dir) if result.artifact_dir else None,
    }
    if result.artifact_dir and not args.no_register:
        from strataocr.registry.model_card import write_model_card
        from strataocr.registry.registry import ModelRegistry

        write_model_card(result.artifact_dir)
        entry = ModelRegistry(cfg.experiment.artifact_root).register(result.artifact_dir)
        out["registered"] = f"{entry['family']}@{entry['version']} ({entry['status']})"
    _print(out, args.json)
    return 0 if result.status in ("completed", "dry_run") else 2


def _resolve_artifact(ref: str, artifacts: str, family: str = "strataocr-recognition-ctc") -> Path:
    if ref == "active":
        from strataocr.registry.registry import ModelRegistry

        act = ModelRegistry(artifacts).active(family)
        if act is None:
            raise StrataError(f"no active {family} model; run `strataocr models activate <version>`")
        return Path(act["artifact_dir"])
    p = Path(ref)
    if p.is_dir():
        return p
    from strataocr.registry.registry import ModelRegistry

    return Path(ModelRegistry(artifacts).find_version(ref)["artifact_dir"])


def cmd_evaluate(args) -> int:
    from strataocr.evaluation.recognition_eval import evaluate_recognizer
    from strataocr.registry.model_card import write_model_card

    if args.config:
        import yaml

        c = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        args.model = args.model or c["model"]
        args.manifest = args.manifest or c["manifest"]
        args.split = c.get("split", args.split)
    if not (args.model and args.manifest):
        raise StrataError("evaluate needs --model and --manifest (or --config)")
    from strataocr.registry.checkpoint import read_provenance

    art = _resolve_artifact(args.model, args.artifacts, args.family)
    if read_provenance(art).task == "layout":
        from strataocr.evaluation.layout_eval import evaluate_layout

        rep = evaluate_layout(art, args.manifest, args.split, args.device)
        write_model_card(art)
        _print(rep if args.json else rep["metrics"], True)
        return 0
    if read_provenance(art).task == "classification":
        from strataocr.document.classifier import DocClassifier
        from strataocr.evaluation.classification_eval import evaluate_doc_classifier

        rep = evaluate_doc_classifier(DocClassifier.from_artifact(art, args.device), art, args.manifest, args.split)
        write_model_card(art)
        _print({k: v for k, v in rep.items() if k != "confusion"} if not args.json else rep, True)
        return 0
    if read_provenance(art).task == "table":
        from strataocr.evaluation.table_eval import HEADLINE, evaluate_table_model
        from strataocr.tables.learned import TableStructureModel

        rep = evaluate_table_model(TableStructureModel.from_artifact(art, args.device), art, args.manifest,
                                   args.split, max_pages=args.max_samples)
        write_model_card(art)
        if args.json:
            _print(rep, True)
        else:
            print(f"{rep['model']['version']} on {rep['dataset']['id']}:{rep['split']} ({rep['samples']} tables)")
            for k in HEADLINE:
                print(f"  {k}: learned {rep['metrics'].get(k)}  hybrid {rep['hybrid']['metrics'].get(k)}  "
                      f"baseline {rep['baseline']['metrics'].get(k)}")
        return 0
    if read_provenance(art).task == "detection":
        from strataocr.evaluation.detection_eval import evaluate_detector

        rep = evaluate_detector(art, args.manifest, args.split, device=args.device, max_pages=args.max_samples)
        write_model_card(art)
        if args.json:
            _print(rep, True)
        else:
            m = rep["metrics"]
            print(f"{rep['model']['version']} on {rep['dataset']['id']}:{rep['split']} ({rep['samples']} pages)")
            print(f"  P {m['precision']}  R {m['recall']}  F {m['f_score']}  small-text R {m['small_text_recall']}")
            for k, v in rep["by_layout"].items():
                print(f"  [{k}] P {v['precision']} R {v['recall']} F {v['f_score']}")
            print(f"  latency {rep['performance']['page_latency_ms']} ms/page")
        return 0
    rep = evaluate_recognizer(
        art,
        args.manifest,
        args.split,
        device=args.device,
        batch_size=args.batch_size,
        beam_width=args.beam,
        max_samples=args.max_samples,
    )
    write_model_card(art)
    if args.json:
        _print(rep, True)
    else:
        o = rep["metrics"]["strict"]["overall"]
        print(f"{rep['model']['version']} on {rep['dataset']['id']}:{rep['split']} ({rep['samples']} samples)")
        print(f"  CER {o['cer']}  GER {o['ger']}  AER {o['aer']}  WER {o['wer']}  exact {o['exact_line_accuracy']}")
        for lang, m in rep["metrics"]["strict"]["by_language"].items():
            print(f"  [{lang}] CER {m['cer']}  WER {m['wer']}  exact {m['exact_line_accuracy']}  n={m['samples']}")
        print(
            f"  throughput {rep['performance']['lines_per_second']} lines/s, batch latency "
            f"{rep['performance']['batch_latency_ms']}"
        )
    return 0


def cmd_models_list(args) -> int:
    from strataocr.registry.registry import ModelRegistry

    rows = ModelRegistry(args.artifacts).list(args.family)
    if args.json:
        _print(rows, True)
    else:
        if not rows:
            print("no models registered")
        for r in rows:
            print(
                f"{'*' if r['active'] else ' '} {r['family']}@{r['version']}  [{r['status']}]  {r['task']}  "
                f"sha256:{r['checkpoint_sha256'][:12]}"
            )
    return 0


def cmd_models_inspect(args) -> int:
    from strataocr.registry.registry import ModelRegistry

    entry = ModelRegistry(args.artifacts).find_version(args.version)
    _print(entry, True)
    return 0


def cmd_models_register(args) -> int:
    from strataocr.registry.registry import ModelRegistry

    e = ModelRegistry(args.artifacts).register(args.artifact_dir)
    print(f"registered {e['family']}@{e['version']} as {e['status']}")
    return 0


def cmd_models_promote(args) -> int:
    from strataocr.registry.registry import ModelRegistry

    reg = ModelRegistry(args.artifacts)
    entry = reg.find_version(args.version)
    confirm = args.to != "stable" or _confirm(f"Promote {entry['family']}@{args.version} to STABLE?", args.yes)
    e = reg.promote(entry["family"], args.version, args.to, confirm=confirm)
    print(f"{e['family']}@{e['version']} is now {e['status']}")
    return 0


def cmd_models_rollback(args) -> int:
    from strataocr.registry.registry import ModelRegistry

    if not _confirm(f"Roll back active stable model of {args.family}?", args.yes):
        print("aborted")
        return 1
    e = ModelRegistry(args.artifacts).rollback(args.family)
    print(f"active stable for {args.family}: {e['version']}")
    return 0


def cmd_models_activate(args) -> int:
    from strataocr.registry.registry import ModelRegistry

    reg = ModelRegistry(args.artifacts)
    entry = reg.find_version(args.version)
    e = reg.activate(entry["family"], args.version)
    note = "" if e["status"] == "stable" else f"  WARNING: status is {e['status']} — results will be flagged"
    print(f"active {e['family']} = {e['version']}{note}")
    return 0


def cmd_models_deactivate(args) -> int:
    from strataocr.registry.registry import ModelRegistry

    if not _confirm(f"Stop using the active {args.family} model for inference?", args.yes):
        print("aborted")
        return 1
    v = ModelRegistry(args.artifacts).deactivate(args.family)
    print(f"deactivated {args.family} (was {v}); optional families fall back to the rule-based path")
    return 0


def cmd_dataset_import_wikisource(args) -> int:
    from strataocr.core.hashing import sha256_file
    from strataocr.data.validate import validate_dataset
    from strataocr.data.wikisource import blocked_books, import_language, load_review, write_dataset
    from strataocr.data.wikisource_training import import_training_language, kept_splits

    if args.keep_splits_from and not args.training:
        raise StrataError("--keep-splits-from is only for --training")
    out = Path(args.out)
    if out.exists() and any(p for p in out.iterdir() if p.name != "_cache"):
        raise StrataError(f"{out} is not empty; choose a new directory or version")
    out.mkdir(parents=True, exist_ok=True)
    records: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    reports = []
    blocked = blocked_books(Path(args.evaluation_manifest)) if args.training else None
    earlier = kept_splits([Path(m) for m in args.keep_splits_from])
    review, review_sha = load_review(Path(args.review) if args.review else None)
    for lang in [x.strip() for x in args.languages.split(",") if x.strip()]:
        if blocked is not None:
            splits, rep = import_training_language(lang, out, Path(args.cache), args.books_per_split,
                                                   args.pages_per_book, blocked, max_members=args.max_members,
                                                   offline=args.offline, exclude=review.get(lang), earlier=earlier)
        else:
            splits, rep = import_language(lang, out, Path(args.cache), args.books_per_split, args.pages_per_book,
                                          offline=args.offline, exclude=review.get(lang),
                                          max_members=args.max_members)
        for k, v in splits.items():
            records[k].extend(v)
        reports.append(rep)
        print(json.dumps(rep.to_dict(), ensure_ascii=False), flush=True)
    manifest = write_dataset(out, records, reports, args.id, args.version, review_sha, training=args.training,
                             splits_kept_from=[sha256_file(m) for m in args.keep_splits_from])
    purpose = "training-commercial" if args.training else "evaluation"
    vr = validate_dataset(manifest, purpose="training-commercial" if args.training else "evaluation")
    print(f"manifest: {manifest}  validation ({purpose} purpose): {'PASS' if vr.passed else 'FAIL'}")
    for issue in vr.issues[:20]:
        print(f"  {issue}")
    return 0 if vr.passed else 4


def cmd_dataset_repair_references(args) -> int:
    from strataocr.data.manifest import load_manifest
    from strataocr.data.reference_repair import repair_references
    from strataocr.data.validate import validate_dataset

    source = Path(args.manifest)
    out = Path(args.out) if args.out else source.parent.with_name(f"{source.parent.name}-{args.version}")
    manifest = repair_references(source, out, args.version, cache=Path(args.cache), review=Path(args.review))
    vr = validate_dataset(manifest, purpose="evaluation")
    print(f"manifest: {manifest}  validation (evaluation purpose): {'PASS' if vr.passed else 'FAIL'}")
    for split, c in json.loads(load_manifest(manifest).notes or "{}")["repaired"]["splits"].items():
        print(f"  {split}: {json.dumps(c)}")
    for issue in vr.issues[:20]:
        print(f"  {issue}")
    return 0 if vr.passed else 4


def _shard(value: str) -> tuple[int, int]:
    shard = tuple(int(x) for x in value.split("/"))
    if len(shard) != 2 or not 0 <= shard[0] < shard[1]:
        raise SystemExit(f"--shard needs k/n with 0 <= k < n, got {value!r}")
    return shard[0], shard[1]


def cmd_dataset_label_pages(args) -> int:
    from strataocr.data.detector_pages import build_detector_pages, reader_config
    from strataocr.data.validate import validate_dataset
    from strataocr.pipeline.ocr import OCRPipeline

    shard = _shard(args.shard)
    if args.pages_per_language is not None and args.pages_per_language < 1:
        raise SystemExit("--pages-per-language must be at least 1")
    pipe = OCRPipeline.from_registry(args.artifacts, device=args.device, recognizer_ref=args.recognizer,
                                     partner_ref=args.partner, config=reader_config(**_pipeline_options(args.set)))
    manifest = build_detector_pages(Path(args.manifest), Path(args.out), pipe, args.id, args.version,
                                    evaluation_manifest=Path(args.evaluation_manifest),
                                    pages_per_language=args.pages_per_language, shard=shard,
                                    skip_manifests=[Path(x) for x in args.skip_pages_from])
    vr = validate_dataset(manifest, purpose="training-commercial")
    print(f"manifest: {manifest}  validation (training-commercial purpose): {'PASS' if vr.passed else 'FAIL'}")
    for issue in vr.issues[:20]:
        print(f"  {issue}")
    return 0 if vr.passed else 4


def cmd_dataset_align_pages(args) -> int:
    from strataocr.data.page_alignment import build_crops
    from strataocr.data.validate import validate_dataset
    from strataocr.pipeline.ocr import OCRPipeline

    shard = _shard(args.shard)
    pipe = OCRPipeline.from_registry(args.artifacts, device=args.device, partner_ref=args.partner)
    manifest = build_crops(Path(args.manifest), Path(args.out), pipe, args.id, args.version,
                           evaluation_manifest=Path(args.evaluation_manifest), max_words=args.max_words,
                           seed=args.seed, shard=shard,
                           skip_manifests=[Path(x) for x in args.skip_pages_from])
    vr = validate_dataset(manifest, purpose="training-commercial")
    print(f"manifest: {manifest}  validation (training-commercial purpose): {'PASS' if vr.passed else 'FAIL'}")
    for issue in vr.issues[:20]:
        print(f"  {issue}")
    return 0 if vr.passed else 4


def cmd_dataset_cut_strips(args) -> int:
    from strataocr.data.validate import validate_dataset
    from strataocr.data.word_strips import build_strips

    manifest = build_strips(Path(args.manifest), [Path(x) for x in args.words], Path(args.out), args.id, args.version,
                            evaluation_manifests=[Path(x) for x in args.evaluation_manifest],
                            vocabulary=Path(args.vocabulary), seed=args.seed, shard=_shard(args.shard),
                            max_pages=args.max_pages, workers=args.workers)
    vr = validate_dataset(manifest, purpose="training-commercial")
    print(f"manifest: {manifest}  validation (training-commercial purpose): {'PASS' if vr.passed else 'FAIL'}")
    for issue in vr.issues[:20]:
        print(f"  {issue}")
    return 0 if vr.passed else 4


def _pipeline_options(items: list[str] | None) -> dict:
    """``--set key=value`` pairs; values are YAML scalars (0.2, true, null)."""
    import yaml

    out = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep or not k.strip():
            raise SystemExit(f"--set needs key=value, got {it!r}")
        out[k.strip()] = yaml.safe_load(v)
    return out


def cmd_calibrate(args) -> int:
    from strataocr.evaluation.calibration_eval import fit_calibration

    r = fit_calibration(args.manifest, args.split, check_split=args.check_split, artifacts=args.artifacts,
                        device=args.device, write=not args.no_write)
    if args.json:
        _print(r, True)
        return 0
    f = r["fit"]
    print(f"calibration {r['report_id']} ({r['fitted_on']['recognizer']} + {r['fitted_on']['detector']}, "
          f"profile {r['fitted_on']['profile']}): a={r['params']['a']} b={r['params']['b']}")
    print(f"  fit on {args.split}: {f['words']} words, accuracy {f['word_accuracy']}; ECE raw {f['raw']['ece']} -> "
          f"calibrated {f['calibrated']['ece']}; Brier {f['raw']['brier']} -> {f['calibrated']['brier']}")
    if "check" in r:
        c = r["check"]
        print(f"  check on {c['split']}: {c['words']} words, accuracy {c['word_accuracy']}; ECE raw {c['raw']['ece']}"
              f" -> calibrated {c['calibrated']['ece']}; Brier {c['raw']['brier']} -> {c['calibrated']['brier']}")
    if not r["accepted"]:
        print("  REJECTED, not installed: " + "; ".join(r["rejection_reasons"]))
        return 1
    if not args.no_write:
        print("  written next to the active recognizer; results of this exact configuration now carry "
              "calibrated_confidence")
    return 0


def cmd_evaluate_pages(args) -> int:
    from strataocr.evaluation.pagetext_eval import evaluate_pages

    if args.variants:
        return _evaluate_variants(args)
    r = evaluate_pages(args.manifest, args.split, artifacts=args.artifacts, device=args.device,
                       max_pages=args.max_pages, write_report=not args.no_report, out_dir=args.out_dir,
                       recognizer_ref=args.recognizer, detector_ref=args.detector, label=args.label,
                       layout_ref=args.layout, partner_ref=args.partner,
                       pipeline_options=_pipeline_options(args.set), rotate_deg=args.rotate_deg,
                       profile=args.profile)
    return _print_page_report(r, args.json)


def _evaluate_variants(args) -> int:
    from strataocr.evaluation.pagetext_eval import Variant, evaluate_variants, read_variants

    if args.label or args.no_report:
        raise SystemExit("--variants: the labels are in the file, and every variant gets a report")
    base = Variant(None, args.recognizer, args.detector, args.layout, args.partner, _pipeline_options(args.set))
    variants = read_variants(args.variants, base)
    reports = evaluate_variants(args.manifest, args.split, variants, artifacts=args.artifacts, device=args.device,
                                max_pages=args.max_pages, out_dir=args.out_dir, rotate_deg=args.rotate_deg,
                                profile=args.profile)
    if args.json:
        _print([{k: v for k, v in r.items() if k != "per_page"} for r in reports], True)
        return 0
    for variant, r in zip(variants, reports, strict=True):
        print(f"== {variant.label}")
        _print_page_report(r, False)
    return 0


def cmd_rescore_pages(args) -> int:
    from strataocr.evaluation.pagetext_eval import rescore_pages

    return _print_page_report(rescore_pages(args.page_texts, args.manifest, write_report=not args.no_report,
                                            out_dir=args.out_dir), args.json)


def _print_page_report(r: dict, as_json: bool) -> int:
    if as_json:
        _print({k: v for k, v in r.items() if k != "per_page"}, True)
        return 0
    o = r["metrics"]["overall"]
    print(f"{r['dataset']['id']}:{r['split']}  pages={o['pages']} books={o['clusters']}  CER={o['cer']}  "
          f"AER={o['aer']}  WER={o['wer']}  word recall={o['word_recall']} precision={o['word_precision']}")
    if g := r.get("ignore_regions"):
        a = r["metrics_without_ignore_regions"]["overall"]
        print(f"  {g['words_ignored']} word(s) in {g['regions']} ignore region(s) are not scored above; all words "
              f"scored: CER={a['cer']}  AER={a['aer']}  WER={a['wer']}  word recall={a['word_recall']} "
              f"precision={a['word_precision']}")
    if (sk := r.get("skew", {})).get("rotate_deg"):
        print(f"  deskew: rotated {sk['rotate_deg']:+g} deg; error p50 {sk['error_p50']} p95 {sk['error_p95']} "
              f"max {sk['error_max']}; within 1 deg {sk['within_1deg']:.1%}, 2 deg {sk['within_2deg']:.1%}")
    for lang, m in r["metrics"]["by_language"].items():
        flag = "" if m["comparable"] else "  (too few books to compare)"
        print(f"  {lang}: CER {m['cer']} CI95 {m['cer_ci95']}  AER {m['aer']}  word recall {m['word_recall']}  "
              f"pages {m['pages']} books {m['clusters']}{flag}")
    return 0


def cmd_compare_pages(args) -> int:
    from strataocr.core.io import atomic_write_json
    from strataocr.evaluation.pagetext_eval import compare_page_reports

    res = compare_page_reports(json.loads(Path(args.report_a).read_text(encoding="utf-8")),
                               json.loads(Path(args.report_b).read_text(encoding="utf-8")))
    if args.out:
        atomic_write_json(Path(args.out), res)
    if args.json:
        _print(res, True)
        return 0
    print(f"{res['dataset']}:{res['split']}  delta = B - A  ({res['method']})")
    for g, r in res["groups"].items():
        c, w = r["cer"], r["word_recall"]
        if c is None or w is None:
            print(f"  {g}: not comparable")
            continue
        print(f"  {g:8s} books {r['books']:3d}  CER {c['delta']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] "
              f"p={c['p_value']}  recall {w['delta']:+.4f} [{w['ci95'][0]:+.4f}, {w['ci95'][1]:+.4f}]"
              + (f"  AER {a['delta']:+.4f} [{a['ci95'][0]:+.4f}, {a['ci95'][1]:+.4f}]" if (a := r.get("aer")) else "")
              + f"  {r['verdict']}")
    return 0


def cmd_models_bundle(args) -> int:
    from strataocr.registry.bundle import create_bundle

    m = create_bundle(args.artifacts, args.out, args.family or None)
    if args.sign_key:
        from strataocr.registry.signing import sign_bundle

        m["signed_by"] = sign_bundle(args.out, args.sign_key)["key_id"]
    if args.json:
        _print({k: m[k] for k in ("created_at", "source_commit", "models")}
               | {"files": len(m["files"]), "signed_by": m.get("signed_by")}, True)
    else:
        for x in m["models"]:
            print(f"{x['family']}@{x['version']}  [{x['status']}]  sha256:{x['checkpoint_sha256'][:12]}")
        print(f"bundle written to {args.out} ({len(m['files'])} files, manifest BUNDLE_MANIFEST.json)"
              + (f", signed by {m['signed_by']}" if m.get("signed_by") else ", UNSIGNED"))
    return 0


def cmd_models_word_counts(args) -> int:
    from strataocr.recognition.word_counts import activate_counts, active_counts

    if args.activate or args.deactivate:
        activate_counts(args.artifacts, args.activate or None)
    name = active_counts(args.artifacts)
    _print({"active": name or None} if args.json else f"active word counts: {name or 'none'}", args.json)
    return 0


def cmd_models_verify_bundle(args) -> int:
    from strataocr.registry.bundle import verify_bundle

    r = verify_bundle(args.path, args.trusted_keys)
    sig = f", signature by trusted key {r['signed_by']}" if r["signed_by"] else ", signature NOT checked"
    _print(r if args.json else f"bundle OK: {len(r['models'])} models, {r['files']} files verified{sig}", args.json)
    return 0


def cmd_models_keygen(args) -> int:
    from strataocr.registry.signing import generate_keypair

    r = generate_keypair(args.out)
    _print(r if args.json else f"key {r['key_id']}: private {r['private_key']} (0600, "
           f"{'encrypted' if r['encrypted'] else 'NOT encrypted: set STRATAOCR_SIGNING_PASSPHRASE'}), "
           f"public {r['public_key']} (copy to servers' STRATAOCR_TRUSTED_KEYS dir)", args.json)
    return 0


def cmd_models_sign_bundle(args) -> int:
    from strataocr.registry.bundle import verify_bundle
    from strataocr.registry.signing import sign_bundle

    verify_bundle(args.path)  # never sign a bundle that does not verify
    d = sign_bundle(args.path, args.key)
    _print(d if args.json else f"signed {args.path} with key {d['key_id']}", args.json)
    return 0


def cmd_models_latency_ab(args) -> int:
    """Interleaved paired latency A/B of two recognizer versions (T-042). Refuses validity on an overloaded host."""
    from strataocr.evaluation.latency_ab import recognizer_latency_ab
    from strataocr.registry.registry import ModelRegistry

    reg = ModelRegistry(args.artifacts)
    ea, eb = reg.find_version(args.version_a), reg.find_version(args.version_b)
    if ea["family"] != eb["family"]:
        raise StrataError(f"versions belong to different families ({ea['family']} vs {eb['family']})")
    rep = recognizer_latency_ab(ea["artifact_dir"], eb["artifact_dir"], args.manifest, args.split,
                                device=args.device, batch_size=args.batch_size, rounds=args.rounds,
                                max_batches=args.max_batches, out_file=Path(args.output) if args.output else None)
    if args.json:
        _print(rep, True)
        return 0
    print(f"{ea['version']} (A) vs {eb['version']} (B) on {rep['dataset_split']}: {rep['lines']} lines, "
          f"batch {rep['batch_size']}, {rep['rounds']} rounds, device {rep['device']}")
    print(f"  median batch time A {rep['median_batch_seconds']['a']} s, B {rep['median_batch_seconds']['b']} s")
    print(f"  ratio B/A {rep['ratio_b_over_a']} (95% CI {rep['ci95'][0]}-{rep['ci95'][1]}): {rep['verdict']}")
    if not rep["valid"]:
        print(f"  ! {rep['invalid_reason']}")
    return 0


def cmd_models_compare(args) -> int:
    """Compare version B against version A on shared held-out splits (reports from `strataocr evaluate`)."""
    from strataocr.evaluation.compare import compare_artifacts
    from strataocr.registry.registry import ModelRegistry

    reg = ModelRegistry(args.artifacts)
    ea, eb = reg.find_version(args.version_a), reg.find_version(args.version_b)
    if ea["family"] != eb["family"]:
        raise StrataError(f"versions belong to different families ({ea['family']} vs {eb['family']})")
    rep = compare_artifacts(ea["artifact_dir"], eb["artifact_dir"])
    if args.json:
        _print({"family": ea["family"], "a": ea["version"], "b": eb["version"], **rep}, True)
        return 0
    print(f"{ea['family']}: A={ea['version']}  B={eb['version']}")
    if not rep["comparisons"]:
        print("  no shared held-out split (same annotations); evaluate both versions on the same split first")
    for c in rep["comparisons"]:
        ds = c["dataset"]
        print(f"\n[{ds['id']} {ds['version']} :{ds['split']}] {ds['samples']} samples, origin {ds['origin']}"
              + ("" if c["comparable"] else "  NOT COMPARABLE: " + "; ".join(c["reasons"])))
        for w in c["warnings"]:
            print(f"  ! {w}")
        for m in c["metrics"]:
            arrow = "higher" if m["higher_is_better"] else "lower"
            if m.get("paired"):
                lo, hi = m["paired"]["ci95"]
                noise = f" (paired 95% CI [{lo:+.4f}, {hi:+.4f}], p={m['paired']['p_value']})"
            else:
                noise = f" (approx. noise ±{m['noise_95']:.4f})" if m["noise_95"] is not None else " (no test)"
            print(f"  {m['metric']:<38} A {m['a']!s:<10} B {m['b']!s:<10} Δ {m['delta']!s:<10} {m['change']} "
                  f"[{arrow} is better]{noise}")
        if c["primary"]:
            pr = c["primary"]
            print(f"  primary {pr['metric']}: B at least as good as A: {pr['b_at_least_as_good']} ({pr['change']})")
    for side, rows in (("A", rep["only_a"]), ("B", rep["only_b"])):
        for r in rows:
            print(f"  only {side}: {r['dataset']['id']} {r['dataset']['version']}:{r['split']}")
    return 0


def cmd_models_card(args) -> int:
    from strataocr.registry.model_card import write_model_card

    print(write_model_card(_resolve_artifact(args.version, args.artifacts)))
    return 0


def cmd_models_export_onnx(args) -> int:
    try:
        from strataocr.registry.onnx_export import export_onnx
    except ImportError as exc:  # pragma: no cover
        raise StrataError("ONNX export needs the optional extra: pip install -e '.[export]'") from exc
    art = _resolve_artifact(args.version, args.artifacts)
    rep = export_onnx(art)
    _print({k: rep[k] for k in ("task", "model_version", "onnx_sha256", "opset", "passed", "cases")}, True)
    return 0 if rep["passed"] else 4


def cmd_experiments_list(args) -> int:
    from strataocr.training.tracker import list_runs

    runs = list_runs(Path(args.artifacts) / "tracking.sqlite")
    if args.json:
        _print(runs, True)
    else:
        for r in runs:
            print(f"{r['run_id']}  [{r['status']}]  task={r['task']} device={r['device']}  {r['summary_json'] or ''}")
    return 0


def cmd_ocr_line(args) -> int:
    import cv2

    from strataocr.recognition.inference import Recognizer

    art = _resolve_artifact(args.model, args.artifacts) if args.model else None
    if art is None:
        from strataocr.registry.registry import ModelRegistry

        act = ModelRegistry(args.artifacts).active("strataocr-recognition-ctc")
        if act is None:
            raise StrataError("no recognition model activated; pass --model or run `strataocr models activate`")
        art = Path(act["artifact_dir"])
    rec = Recognizer.from_artifact(art, args.device)
    results = []
    for path in args.images:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise StrataError(f"cannot decode image {path}")
        out = rec.recognize([img], beam_width=args.beam)[0]
        results.append(
            {
                "image": path,
                "text": out.text,
                "score": round(out.score, 4),
                "min_char_score": round(out.min_char_score, 4),
            }
        )
    _print({"model": rec.provenance.model_version, "smoke_test": rec.provenance.smoke_test, "results": results}, True)
    return 0


def _run_with_pages(pipe, path: str):
    from strataocr.preprocessing.input import decode_document_with_text, sniff_mime

    data = Path(path).read_bytes()
    mime = sniff_mime(data)
    pages, layers = decode_document_with_text(data, pipe.cfg.limits)
    source = {"mime": mime, "bytes": len(data), "filename": Path(path).name, "pages": len(pages)}
    return pipe.process_pages(pages, source=source, text_layers=layers), pages


def _maybe_searchable(args, result, pages) -> None:
    if getattr(args, "searchable_pdf", None):
        from strataocr.pipeline.searchable_pdf import build_searchable_pdf

        Path(args.searchable_pdf).write_bytes(build_searchable_pdf(result, pages))
        print(f"wrote {args.searchable_pdf} (OCR-derived text layer; may contain recognition errors)")


def _profile_config(name: str):
    from strataocr.pipeline.profiles import profile_config

    return profile_config(name)


def cmd_ocr_image(args) -> int:
    from strataocr.pipeline.ocr import OCRPipeline

    pipe = OCRPipeline.from_registry(
        args.artifacts, device=args.device, recognizer_ref=args.recognizer, detector_ref=args.detector,
        layout_ref=args.layout, config=_profile_config(args.profile),
    )
    result, pages = _run_with_pages(pipe, args.image)
    _maybe_searchable(args, result, pages)
    content = _export(result, args.format)
    if args.output:
        Path(args.output).write_bytes(content)
        print(f"wrote {args.output}")
    else:
        sys.stdout.write(content.decode("utf-8"))
    return 0


def _export(result, fmt: str) -> bytes:
    from strataocr.pipeline.export import export_result

    if fmt == "json":
        return (result.model_dump_json(indent=2) + "\n").encode("utf-8")
    return export_result(result, fmt)[0]


def cmd_ocr_pdf(args) -> int:
    from strataocr.pipeline.ocr import OCRPipeline

    pipe = OCRPipeline.from_registry(
        args.artifacts, device=args.device, recognizer_ref=args.recognizer, detector_ref=args.detector,
        layout_ref=args.layout, config=_profile_config(args.profile),
    )
    from dataclasses import replace

    pipe.cfg.limits = replace(pipe.cfg.limits, pdf_dpi=args.dpi)
    result, pages = _run_with_pages(pipe, args.pdf)
    _maybe_searchable(args, result, pages)
    from strataocr.pipeline.formats import EXTENSIONS

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{Path(args.pdf).stem}.{EXTENSIONS[args.format]}"
    out.write_bytes(_export(result, args.format))
    print(f"wrote {out} ({len(result.pages)} pages)")
    return 0


def cmd_batch(args) -> int:
    from strataocr.pipeline.ocr import OCRPipeline

    pipe = OCRPipeline.from_registry(
        args.artifacts, device=args.device, recognizer_ref=args.recognizer, detector_ref=args.detector,
        layout_ref=args.layout, config=_profile_config(args.profile),
    )
    in_dir, out_dir = Path(args.input), Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(
        p for p in in_dir.iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp", ".pdf")
    )
    failures = 0
    for i, f in enumerate(files, 1):
        try:
            res = pipe.process_pdf_file(f) if f.suffix.lower() == ".pdf" else pipe.process_image_file(f)
            (out_dir / (f.stem + ".json")).write_text(res.model_dump_json(indent=2), encoding="utf-8")
            status = "ok"
        except StrataError as exc:
            failures += 1
            status = f"failed: {exc.code}: {exc.message}"
        print(f"[{i}/{len(files)}] {f.name}: {status}", flush=True)
    if failures == 0:
        return 0
    return 4 if failures < len(files) else 1  # spec §18: 4 = partial success


def cmd_visualize(args) -> int:
    import cv2

    from strataocr.pipeline.schema import OCRResult
    from strataocr.pipeline.visualize import draw_page

    result = OCRResult.model_validate_json(Path(args.result).read_text(encoding="utf-8"))
    gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise StrataError(f"cannot decode image {args.image}")
    page = result.pages[args.page]
    if (page.width, page.height) != (gray.shape[1], gray.shape[0]):
        raise StrataError("image size does not match the result page")
    cv2.imwrite(args.output, draw_page(gray, page))
    print(f"wrote {args.output}")
    return 0


def cmd_backup(args) -> int:
    from strataocr.ops.backup import create_backup

    info = create_backup({"artifacts": Path(args.artifacts), "data": Path(args.data_dir)}, Path(args.output))
    _print(info, True)
    return 0


def cmd_restore(args) -> int:
    from strataocr.ops.backup import restore_backup

    _print(restore_backup(Path(args.archive), Path(args.target)), True)
    return 0


def cmd_benchmark(args) -> int:
    from strataocr.evaluation.benchmark import run_benchmark
    from strataocr.pipeline.ocr import OCRPipeline, PipelineConfig
    from strataocr.pipeline.profiles import profile_config

    cfg = profile_config(args.profile, PipelineConfig(use_layout=not args.no_layout,
                                                      detect_orientation=not args.no_orientation))
    pipe = OCRPipeline.from_registry(args.artifacts, device=args.device, config=cfg)
    rep = run_benchmark(pipe, args.manifest, args.split, max_pages=args.max_pages, warmup=args.warmup,
                        artifacts=args.artifacts, out_file=Path(args.output) if args.output else None)
    if args.json:
        _print(rep, True)
    else:
        print(f"{rep['pages_measured']} pages on {rep['hardware']['selected']}: "
              f"{rep['throughput']['pages_per_second']} pages/s, latency {rep['latency_ms']} ms, "
              f"peak RSS {rep['resources']['peak_rss_gb']} GB")
        for k, v in rep["stage_latency_ms"].items():
            print(f"  {k}: p50 {v['p50']} ms, p95 {v['p95']} ms")
    return 0


def cmd_release_build_rc(args) -> int:
    from strataocr.release.candidate import RCBuild

    report = RCBuild(Path.cwd(), Path(args.plan), Path(args.artifacts), commit=args.commit).build()
    print(f"RC report: {report}")
    return 0


def cmd_release_decide(args) -> int:
    from strataocr.release.candidate import redecide

    margins = {}
    for item in args.margin or []:
        name, _, val = item.partition("=")
        try:
            margins[name.strip()] = float(val)
        except ValueError as exc:
            raise StrataError(f"--margin expects name=value, got {item!r}") from exc
    rows = redecide(Path(args.rc_dir), Path(args.artifacts), rule=args.rule, margins=margins, apply=args.apply,
                    repo=Path.cwd())
    if args.json:
        _print(rows, True)
    else:
        for r in rows:
            verb = "ACTIVATED" if r.get("applied") else ("would activate" if r.get("activate") else "keep active")
            print(f"{r['model']:<11} {verb:<15} {r['rc_version']}  ({r['reason']})")
        if not args.apply:
            print("dry run: pass --apply to activate")
    return 0


def cmd_release_check(args) -> int:
    from strataocr.release.gates import check_release

    rep = check_release(Path.cwd(), args.artifacts, run_tests=args.run_tests)
    if args.output:
        from strataocr.core.io import atomic_write_json

        atomic_write_json(args.output, rep)
    if args.json:
        _print(rep, True)
    else:
        for g in rep["gates"]:
            mark = {"pass": "PASS", "fail": "FAIL", "not_run": "----"}[g["status"]]
            req = "" if g["required"] else " (advisory)"
            detail = f" — {g['detail']}" if g["detail"] else ""
            print(f"[{mark}] {g['id']:>3} {g['scope']}: {g['description']}{req}{detail}")
        s = rep["summary"]
        print(f"\nproduction_ready: {rep['production_ready']}  ({s['required_passed']}/{s['required']} required gates)")
    return 0 if rep["production_ready"] else 5


def cmd_serve(args) -> int:
    import uvicorn

    from strataocr.api.app import create_app
    from strataocr.api.settings import Settings

    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.allow_public:
        from strataocr.core.errors import UsageError

        raise UsageError("refusing to bind a non-loopback address without --allow-public")
    settings = Settings.from_env(artifacts=args.artifacts, data_dir=args.data_dir)
    uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level="info", proxy_headers=False)
    return 0


def cmd_admin_create_key(args) -> int:
    from strataocr.api.storage import Store

    store = Store(args.data_dir)
    ws = store.ensure_workspace(args.workspace)
    raw, meta = store.create_key(ws["id"], args.name, args.role)
    store.audit(ws["id"], None, "key.create", meta["id"], None, {"role": args.role, "via": "cli"})
    if args.json:
        _print({"workspace": ws["name"], "workspace_id": ws["id"], "key_id": meta["id"], "role": meta["role"],
                "name": meta["name"], "key": raw}, True)
    else:
        print(f"workspace: {ws['name']} ({ws['id']})")
        print(f"key id:    {meta['id']}  role: {meta['role']}  name: {meta['name']}")
        print(f"API key:   {raw}")
        print("Store this key now; it is shown only once and only its SHA-256 hash is kept.")
    return 0


def cmd_admin_list_keys(args) -> int:
    from strataocr.api.storage import Store

    rows = Store(args.data_dir).list_keys()
    if args.json:
        _print(rows, True)
    else:
        if not rows:
            print("no API keys")
        for r in rows:
            state = f"revoked {r['revoked_at']}" if r["revoked_at"] else "active"
            print(f"{r['id']}  {r['workspace']}  {r['role']:<8}  {r['key_prefix']}...  {r['name']}  [{state}]")
    return 0


def _read_password(args, username: str) -> tuple[str, bool]:
    """Password from stdin (``--password-stdin``), an interactive prompt, or generated. Never from argv."""
    import getpass
    import sys

    from strataocr.api import accounts

    if args.password_stdin:
        raw = sys.stdin.readline().rstrip("\r\n")
        return accounts.check_password_policy(raw, username), False
    if args.generate_password or not sys.stdin.isatty():
        return accounts.new_token()[:24], True
    a = getpass.getpass("New password: ")
    if a != getpass.getpass("Repeat password: "):
        raise StrataError("passwords do not match")
    return accounts.check_password_policy(a, username), False


def _store_user(args):
    from strataocr.api.storage import Store

    store = Store(args.data_dir)
    match = [u for u in store.list_users() if u["username"] == args.username.strip().lower()]
    if not match:
        raise StrataError(f"no user named {args.username!r}")
    return store, match[0]


def cmd_admin_create_user(args) -> int:
    from strataocr.api import accounts
    from strataocr.api.storage import Store

    store = Store(args.data_dir)
    ws = store.ensure_workspace(args.workspace)
    username = accounts.normalize_username(args.username)
    pw, generated = _read_password(args, username)
    user = store.create_user(ws["id"], username, args.display_name or username, args.role, accounts.hash_password(pw))
    store.audit(ws["id"], None, "user.create", user["id"], None,
                {"username": username, "role": args.role, "via": "cli", "generated_password": generated})
    out = {"workspace": ws["name"], "user_id": user["id"], "username": username, "role": user["role"]}
    if generated:
        out["password"] = pw
    if args.json:
        _print(out, True)
    else:
        print(f"user {username} ({user['id']}) role {user['role']} in workspace {ws['name']}")
        if generated:
            print(f"one-time password: {pw}")
            print("Share it securely; it is shown only once. The user should change it after signing in.")
    return 0


def cmd_admin_list_users(args) -> int:
    from strataocr.api.storage import Store

    rows = Store(args.data_dir).list_users()
    if args.json:
        _print(rows, True)
        return 0
    if not rows:
        print("no users")
    for u in rows:
        state = "disabled" if u["disabled_at"] else ("locked" if u["locked_until"] else "active")
        print(f"{u['id']}  {u['workspace']}  {u['role']:<8}  {u['username']}  [{state}]  "
              f"last login {u['last_login_at']}")
    return 0


def cmd_admin_reset_mfa(args) -> int:
    """Local break-glass (ADR-0024): remove a user's MFA, e.g. the only admin lost their device."""
    store, user = _store_user(args)
    revoked = store.mfa_remove(user["workspace_id"], user["id"])
    store.audit(user["workspace_id"], None, "user.mfa_reset", user["id"], None,
                {"via": "cli", "sessions_revoked": revoked})
    _print({"username": user["username"], "mfa_removed": True, "sessions_revoked": revoked}, args.json)
    return 0


def cmd_admin_mfa_policy(args) -> int:
    from strataocr.api.storage import Store

    store = Store(args.data_dir)
    ws = store.ensure_workspace(args.workspace)
    if args.set is not None:
        before = store.set_mfa_policy(ws["id"], args.set)
        if before != args.set:
            store.audit(ws["id"], None, "workspace.mfa_policy", ws["id"], None,
                        {"from": before, "to": args.set, "via": "cli"})
    _print({"workspace": ws["name"], "require_mfa_for": store.mfa_policy(ws["id"])}, args.json)
    return 0


def cmd_admin_secret_keygen(args) -> int:
    from strataocr.api.secretbox import ENV_KEY, generate_key

    print(f"{ENV_KEY}={generate_key()}")
    return 0


def cmd_admin_reset_password(args) -> int:
    from strataocr.api import accounts

    store, user = _store_user(args)
    pw, generated = _read_password(args, user["username"])
    revoked = store.set_password(user["workspace_id"], user["id"], accounts.hash_password(pw))
    store.audit(user["workspace_id"], None, "user.password_reset", user["id"], None,
                {"via": "cli", "sessions_revoked": revoked, "generated_password": generated})
    print(f"password reset for {user['username']}; {revoked} session(s) signed out")
    if generated:
        print(f"one-time password: {pw}")
    return 0


def cmd_admin_set_user(args) -> int:
    store, user = _store_user(args)
    disabled = True if args.disable else False if args.enable else None
    updated, changes = store.update_user(user["workspace_id"], user["id"], role=args.role, disabled=disabled)
    if changes:
        store.audit(user["workspace_id"], None, "user.update", user["id"], None, {**changes, "via": "cli"})
    state = "disabled" if updated["disabled_at"] else "active"
    print(f"{updated['username']}: role {updated['role']}, {state}" + ("" if changes else " (no change)"))
    return 0


# ----------------------------------------------------------------------------- parser
def _add_profile(parser: argparse.ArgumentParser, extra: str = "") -> None:
    from strataocr.pipeline.profiles import DEFAULT_PROFILE, PROFILES

    parser.add_argument("--profile", default=DEFAULT_PROFILE, choices=list(PROFILES),
                        help=f"pipeline profile (spec §14.2; default {DEFAULT_PROFILE}): "
                             + "; ".join(f"{p.name}: {p.description.split('.')[0].split(':')[0]}"
                                         for p in PROFILES.values()) + extra)


LAYOUT_HELP = "layout model version or artifact directory (default: the active model); the result records it"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="strataocr", description="StrataOCR command-line interface",
        epilog="exit codes: 0 ok, 1 runtime error, 2 usage error, 3 validation failure, 4 partial success (batch)")
    p.add_argument("--json", action="store_true", help="machine-readable JSON output")
    p.add_argument("--artifacts", default="artifacts", help="artifact root (models, registry, tracking)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("version").set_defaults(fn=cmd_version)
    sub.add_parser("doctor").set_defaults(fn=cmd_doctor)

    fonts = sub.add_parser("fonts").add_subparsers(dest="sub", required=True)
    fonts.add_parser("verify").set_defaults(fn=cmd_fonts_verify)

    syn = sub.add_parser("synthetic").add_subparsers(dest="sub", required=True)
    g = syn.add_parser("generate")
    g.add_argument("--config", required=True)
    g.add_argument("--overwrite", action="store_true")
    g.add_argument("--workers", type=int)
    g.set_defaults(fn=cmd_synthetic_generate)

    ds = sub.add_parser("dataset").add_subparsers(dest="sub", required=True)
    v = ds.add_parser("validate")
    v.add_argument("manifest")
    v.add_argument(
        "--purpose", default="training-commercial", choices=["training-commercial", "training-research", "evaluation"]
    )
    v.add_argument("--skip-images", action="store_true", help="skip per-image checksum/decoding (faster)")
    v.set_defaults(fn=cmd_dataset_validate)
    cal = sub.add_parser("calibrate", help="fit the word confidence calibration of the served pipeline on real "
                                           "validation pages (ADR-0029)")
    cal.add_argument("--manifest", required=True)
    cal.add_argument("--split", default="validation")
    cal.add_argument("--check-split", metavar="SPLIT", help="also report calibration error on this split (no refit); "
                                                            "use the test split once per calibration")
    cal.add_argument("--device", default="auto")
    cal.add_argument("--no-write", action="store_true", help="report only; do not install the calibration")
    cal.add_argument("--json", action="store_true")
    cal.set_defaults(fn=cmd_calibrate)
    ep = sub.add_parser("evaluate-pages", help="page-level end-to-end evaluation on real page-text data (ADR-0026)")
    ep.add_argument("--manifest", required=True)
    ep.add_argument("--split", default="test")
    ep.add_argument("--artifacts", default=argparse.SUPPRESS, help="as in front of the command")
    ep.add_argument("--device", default="auto")
    ep.add_argument("--max-pages", type=int)
    ep.add_argument("--no-report", action="store_true", help="do not write reports (exploration)")
    ep.add_argument("--recognizer", help="recognizer version or artifact directory (default: the active model)")
    ep.add_argument("--detector", help="detector version or artifact directory (default: the active model)")
    ep.add_argument("--partner", action="append", metavar="MODEL",
                    help="recognizer that reads along: version or artifact directory (ADR-0041; repeatable; default: "
                         "the active ones, if any); such reports are never written to model evaluations")
    ep.add_argument("--layout", help="layout model version or artifact directory (default: the active model); reports "
                                     "with a non-active layout model are never written to model evaluations")
    ep.add_argument("--label", help="suffix for the report name (e.g. a candidate's name)")
    ep.add_argument("--out-dir", default="benchmarks/reports/real")
    ep.add_argument("--set", action="append", metavar="KEY=VALUE",
                    help="override a pipeline option for this evaluation (experiment; repeatable), e.g. "
                         "--set word_merge_gap=0.15. Recorded in the report; never written to model evaluations")
    ep.add_argument("--variants", metavar="FILE",
                    help="evaluate several variants at once and share what they have in common (ADR-0052). FILE is a "
                         "YAML list; each variant has a label and may have recognizer, detector, layout, partners (a "
                         "list) and set (pipeline options). The other arguments count for all of them. Finished "
                         "variants are skipped, and a stopped evaluation goes on where it was")
    ep.add_argument("--rotate-deg", type=float, metavar="DEG",
                    help="robustness: rotate every page DEG degrees counter-clockwise before reading (|DEG| <= 45); "
                         "reports deskew error; report name gets -rot<DEG>; never written to model evaluations")
    _add_profile(ep, "; a non-default profile gets -<profile> in the report name and is never written to model "
                     "evaluations")
    rs = sub.add_parser("rescore-pages", help="score what evaluate-pages read against another version of the same "
                                              "dataset, without a model (ADR-0049)")
    rs.add_argument("page_texts", help="<artifacts>/page-texts/<report name>.jsonl.gz")
    rs.add_argument("--manifest", required=True)
    rs.add_argument("--no-report", action="store_true", help="do not write a report")
    rs.add_argument("--out-dir", default="benchmarks/reports/real")
    rs.set_defaults(fn=cmd_rescore_pages)
    cp = sub.add_parser("compare-pages", help="paired book-clustered comparison of two evaluate-pages reports")
    cp.add_argument("report_a")
    cp.add_argument("report_b")
    cp.add_argument("--json", action="store_true")
    cp.add_argument("--out", help="write the comparison as JSON here")
    cp.set_defaults(fn=cmd_compare_pages)
    ep.set_defaults(fn=cmd_evaluate_pages)
    iw = ds.add_parser("import-wikisource",
                       help="import validated Wikisource pages as a REAL evaluation-only dataset (network; ADR-0026)")
    iw.add_argument("--languages", default="hi,mr,bn,ta,te,kn,ml,gu,pa,en")
    iw.add_argument("--out", required=True)
    iw.add_argument("--cache", default="datasets/real/_cache/wikisource", help="raw response cache (reruns offline)")
    iw.add_argument("--books-per-split", type=int, default=12)
    iw.add_argument("--pages-per-book", type=int, default=2)
    iw.add_argument("--id", default="strata-real-wikisource")
    iw.add_argument("--version", default="0.1.0")
    iw.add_argument("--offline", action="store_true", help="use only cached responses (reproduce an import)")
    iw.add_argument("--review", default="configs/datasets/wikisource-review.yaml",
                    help="human-review exclusions {lang: {scan file: reason}} (empty string: none)")
    iw.add_argument("--training", action="store_true",
                    help="build a training set instead (ADR-0042): public-domain scans only, also pages proofread "
                         "once, --books-per-split books per language, never a book of the evaluation set")
    iw.add_argument("--evaluation-manifest", default="datasets/real/strata-real-wikisource/manifest.yaml",
                    help="with --training: the evaluation set whose books are left out")
    iw.add_argument("--keep-splits-from", action="append", default=[], metavar="MANIFEST",
                    help="with --training: books of this earlier training set stay in its train or validation split "
                         "(repeatable; name every set the new one will be used with)")
    iw.add_argument("--max-members", type=int, default=6000, help="page titles listed per quality level")
    iw.set_defaults(fn=cmd_dataset_import_wikisource)
    rr = ds.add_parser("repair-references",
                       help="build a new version of the Wikisource evaluation set, with repaired and reviewed "
                            "references, from an imported version and the import cache (offline; ADR-0049)")
    rr.add_argument("--manifest", default="datasets/real/strata-real-wikisource/manifest.yaml",
                    help="the imported version; it is only read")
    rr.add_argument("--version", required=True, help="the new version, e.g. 0.3.0")
    rr.add_argument("--out", help="new directory (default: the folder of the imported version with -<version>)")
    rr.add_argument("--cache", default="datasets/real/_cache/wikisource", help="response cache of the import")
    rr.add_argument("--review", default="configs/datasets/wikisource-reference-review.yaml",
                    help="ignore regions and reference lines to remove, by page")
    rr.set_defaults(fn=cmd_dataset_repair_references)
    ap = ds.add_parser("align-pages", help="cut labelled word crops from a training page-text dataset (ADR-0042)")
    ap.add_argument("--manifest", required=True, help="dataset made with import-wikisource --training")
    ap.add_argument("--out", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--version", default="0.1.0")
    ap.add_argument("--evaluation-manifest", default="datasets/real/strata-real-wikisource/manifest.yaml",
                    help="pages that share text with this set are left out")
    ap.add_argument("--max-words", type=int, default=150, help="words kept per page (misread words first)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard", default="0/1", help="k/n: only every n-th page, starting at k")
    ap.add_argument("--skip-pages-from", action="append", default=[], metavar="MANIFEST",
                    help="leave out pages that gave crops in this earlier word-crop dataset (repeatable)")
    ap.add_argument("--partner", action="append", metavar="MODEL",
                    help="further recognizer used to read the pages (repeatable; default: the active ones, if any)")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--device", default="auto")
    ap.set_defaults(fn=cmd_dataset_align_pages)
    cs = ds.add_parser("cut-strips",
                       help="cut strips of 2 to 6 neighbouring words with one label from training pages that "
                            "align-pages has read (no model, ADR-0051)")
    cs.add_argument("--manifest", required=True, help="dataset made with import-wikisource --training")
    cs.add_argument("--words", action="append", required=True, metavar="MANIFEST",
                    help="word-crop dataset cut from its pages with align-pages (repeatable; a page may be in only "
                         "one of them)")
    cs.add_argument("--out", required=True)
    cs.add_argument("--id", required=True)
    cs.add_argument("--version", default="0.1.0")
    cs.add_argument("--evaluation-manifest", action="append", required=True, metavar="MANIFEST",
                    help="its books, and pages that share text with it, are left out (repeatable: name every "
                         "evaluation set)")
    cs.add_argument("--vocabulary", default="configs/recognition/vocab-v1.json",
                    help="strips with other characters are left out")
    cs.add_argument("--seed", type=int, default=42)
    cs.add_argument("--shard", default="0/1", help="k/n: only every n-th page, starting at k")
    cs.add_argument("--max-pages", type=int, metavar="N", help="only N pages of each split, a fair sample")
    cs.add_argument("--workers", type=int, default=0, help="processes; the result does not depend on it")
    cs.set_defaults(fn=cmd_dataset_cut_strips)
    lp = ds.add_parser("label-pages",
                       help="word boxes for detector training from a training page-text dataset (ADR-0042); rerun the "
                            "same command to continue a stopped run")
    lp.add_argument("--manifest", required=True, help="dataset made with import-wikisource --training")
    lp.add_argument("--out", required=True)
    lp.add_argument("--id", required=True)
    lp.add_argument("--version", default="0.1.0")
    lp.add_argument("--evaluation-manifest", default="datasets/real/strata-real-wikisource/manifest.yaml",
                    help="its books are refused, and pages that share text with it are left out")
    lp.add_argument("--pages-per-language", type=int, metavar="N",
                    help="training pages read per language, spread over its books (validation: N/50); default all")
    lp.add_argument("--shard", default="0/1", help="k/n: only every n-th page, starting at k")
    lp.add_argument("--skip-pages-from", action="append", default=[], metavar="MANIFEST",
                    help="leave out pages that this earlier label-pages dataset kept (repeatable)")
    lp.add_argument("--recognizer", help="recognizer version or artifact directory (default: the active model)")
    lp.add_argument("--partner", action="append", metavar="MODEL",
                    help="further recognizer used to read the pages (repeatable; default: the active ones, if any)")
    lp.add_argument("--set", action="append", metavar="KEY=VALUE",
                    help="override a pipeline option for reading the pages (repeatable), e.g. "
                         "--set word_counts=old-books-v2")
    lp.add_argument("--artifacts", default="artifacts")
    lp.add_argument("--device", default="auto")
    lp.set_defaults(fn=cmd_dataset_label_pages)
    c = ds.add_parser("card")
    c.add_argument("manifest")
    c.set_defaults(fn=cmd_dataset_card)

    t = sub.add_parser("train")
    t.add_argument("--config", required=True)
    t.add_argument("--resume", metavar="RUN_DIR")
    t.add_argument("--dry-run", action="store_true")
    t.add_argument("--smoke-test", action="store_true", help="tiny bounded run to verify the pipeline")
    t.add_argument("--max-steps", type=int)
    t.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"])
    t.add_argument("--no-register", action="store_true")
    t.add_argument("--full-validation", action="store_true",
                   help="check every image of every dataset, also if nothing changed since the last full validation")
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("evaluate")
    e.add_argument("--config")
    e.add_argument("--model", help="artifact dir or registered version")
    e.add_argument("--manifest")
    e.add_argument("--split", default="test")
    e.add_argument("--device", default="auto")
    e.add_argument("--batch-size", type=int, default=32)
    e.add_argument("--beam", type=int, default=0)
    e.add_argument("--max-samples", type=int)
    e.add_argument("--family", default="strataocr-recognition-ctc", help="family used with --model active")
    e.set_defaults(fn=cmd_evaluate)

    m = sub.add_parser("models").add_subparsers(dest="sub", required=True)
    ml = m.add_parser("list")
    ml.add_argument("--family")
    ml.set_defaults(fn=cmd_models_list)
    mi = m.add_parser("inspect")
    mi.add_argument("version")
    mi.set_defaults(fn=cmd_models_inspect)
    mr = m.add_parser("register")
    mr.add_argument("artifact_dir")
    mr.set_defaults(fn=cmd_models_register)
    mp = m.add_parser("promote")
    mp.add_argument("version")
    mp.add_argument("--to", required=True, choices=["candidate", "stable"])
    mp.add_argument("--yes", action="store_true")
    mp.set_defaults(fn=cmd_models_promote)
    mb = m.add_parser("rollback")
    mb.add_argument("family")
    mb.add_argument("--yes", action="store_true")
    mb.set_defaults(fn=cmd_models_rollback)
    ma = m.add_parser("activate")
    ma.add_argument("version")
    ma.set_defaults(fn=cmd_models_activate)
    mc = m.add_parser("compare", help="compare two versions on shared held-out splits (from evaluation reports)")
    mc.add_argument("version_a")
    mc.add_argument("version_b")
    mc.set_defaults(fn=cmd_models_compare)
    ml = m.add_parser("latency-ab", help="interleaved paired latency A/B of two recognizer versions")
    ml.add_argument("version_a")
    ml.add_argument("version_b")
    ml.add_argument("--manifest", required=True)
    ml.add_argument("--split", default="test")
    ml.add_argument("--device", default="auto")
    ml.add_argument("--batch-size", type=int, default=32)
    ml.add_argument("--rounds", type=int, default=5)
    ml.add_argument("--max-batches", type=int, default=20)
    ml.add_argument("-o", "--output")
    ml.set_defaults(fn=cmd_models_latency_ab)
    md = m.add_parser("deactivate", help="stop using a family's active model (audited; version stays registered)")
    md.add_argument("family")
    md.add_argument("--yes", action="store_true")
    md.set_defaults(fn=cmd_models_deactivate)
    mb = m.add_parser("bundle", help="export the active models + a relocatable read-only registry for deployment")
    mb.add_argument("--out", required=True, help="empty target directory (becomes the server's artifacts root)")
    mb.add_argument("--family", action="append", help="limit to these families (default: every active one)")
    mb.add_argument("--sign-key", help="Ed25519 private key (PEM) to sign the bundle manifest (ADR-0025)")
    mb.set_defaults(fn=cmd_models_bundle)
    mwc = m.add_parser("word-counts", help="show or choose the language model's word counts (ADR-0047)")
    mwo = mwc.add_mutually_exclusive_group()
    mwo.add_argument("--activate", metavar="NAME", help="use <artifacts>/word-counts/<NAME>, after verifying it")
    mwo.add_argument("--deactivate", action="store_true", help="use only the built-in word lists")
    mwc.set_defaults(fn=cmd_models_word_counts)
    mvb = m.add_parser("verify-bundle", help="verify a model bundle's checksums and artifacts (read-only)")
    mvb.add_argument("path")
    mvb.add_argument("--trusted-keys", help="directory of trusted *.pub keys: require a valid signature")
    mkg = m.add_parser("keygen", help="create an Ed25519 bundle-signing key pair (private key 0600, never overwritten)")
    mkg.add_argument("--out", required=True, help="directory OUTSIDE the repository, e.g. ~/.config/strataocr/keys")
    mkg.set_defaults(fn=cmd_models_keygen)
    msb = m.add_parser("sign-bundle", help="sign an existing, verified model bundle")
    msb.add_argument("path")
    msb.add_argument("--key", required=True)
    msb.set_defaults(fn=cmd_models_sign_bundle)
    mvb.set_defaults(fn=cmd_models_verify_bundle)
    mo = m.add_parser("export-onnx", help="export to ONNX and verify parity against PyTorch")
    mo.add_argument("version")
    mo.set_defaults(fn=cmd_models_export_onnx)
    mc = m.add_parser("card")
    mc.add_argument("version")
    mc.set_defaults(fn=cmd_models_card)

    ex = sub.add_parser("experiments").add_subparsers(dest="sub", required=True)
    ex.add_parser("list").set_defaults(fn=cmd_experiments_list)

    o = sub.add_parser("ocr").add_subparsers(dest="sub", required=True)
    ol = o.add_parser("line", help="recognize pre-cropped single text-line images")
    ol.add_argument("images", nargs="+")
    ol.add_argument("--model")
    ol.add_argument("--device", default="auto")
    ol.add_argument("--beam", type=int, default=0)
    ol.set_defaults(fn=cmd_ocr_line)
    from strataocr.pipeline.formats import FORMATS as export_formats

    for name, fn in (("image", cmd_ocr_image), ("pdf", cmd_ocr_pdf)):
        op = o.add_parser(name)
        op.add_argument(name)
        if name == "image":
            op.add_argument("--output", "-o")
        else:
            op.add_argument("--output-dir", default="results")
            op.add_argument("--dpi", type=int, default=200)
        op.add_argument("--recognizer")
        op.add_argument("--detector")
        op.add_argument("--layout", help=LAYOUT_HELP)
        op.add_argument("--device", default="auto")
        op.add_argument("--searchable-pdf", metavar="OUT.pdf", help="also write image + invisible text layer PDF")
        op.add_argument("--format", default="json", choices=export_formats,
                        help="output format (spec §21): json (canonical), txt, best_txt (per page the PDF's own text if"
                             " it passed every check, otherwise OCR; labelled), md, csv, html, table_csv, alto, hocr")
        _add_profile(op)
        op.set_defaults(fn=fn)

    b = sub.add_parser("batch")
    b.add_argument("input")
    b.add_argument("output_dir")
    b.add_argument("--recognizer")
    b.add_argument("--detector")
    b.add_argument("--layout", help=LAYOUT_HELP)
    b.add_argument("--device", default="auto")
    _add_profile(b)
    b.set_defaults(fn=cmd_batch)

    vz = sub.add_parser("visualize", help="draw an OCR result's polygons on its page image")
    vz.add_argument("result")
    vz.add_argument("image")
    vz.add_argument("--page", type=int, default=0)
    vz.add_argument("--output", "-o", default="ocr_overlay.png")
    vz.set_defaults(fn=cmd_visualize)

    bk = sub.add_parser("backup", help="consistent backup of registry, artifacts and API data")
    bk.add_argument("--data-dir", default="var")
    bk.add_argument("--output", "-o", required=True)
    bk.set_defaults(fn=cmd_backup)
    rs = sub.add_parser("restore", help="verify and restore a backup into an EMPTY directory")
    rs.add_argument("archive")
    rs.add_argument("target")
    rs.set_defaults(fn=cmd_restore)

    bm = sub.add_parser("benchmark", help="end-to-end performance benchmark of the active pipeline")
    bm.add_argument("--manifest", required=True)
    bm.add_argument("--split", default="test")
    bm.add_argument("--max-pages", type=int, default=40)
    bm.add_argument("--warmup", type=int, default=2)
    bm.add_argument("--device", default="auto")
    bm.add_argument("--no-layout", action="store_true")
    bm.add_argument("--no-orientation", action="store_true")
    bm.add_argument("--output", "-o")
    _add_profile(bm)
    bm.set_defaults(fn=cmd_benchmark)

    rel = sub.add_parser("release").add_subparsers(dest="sub", required=True)
    rc = rel.add_parser("check", help="evaluate spec release gates (exit 5 when not production ready)")
    rc.add_argument("--run-tests", action="store_true")
    rc.add_argument("--output", "-o")
    rc.set_defaults(fn=cmd_release_check)
    rb = rel.add_parser("build-rc", help="reproducible release-candidate build from the clean HEAD commit")
    rb.add_argument("--plan", required=True)
    rb.add_argument("--commit", help="build this commit, with its plan, instead of HEAD: goes on with a build that was "
                                     "started before newer commits, or starts again (--commit HEAD)")
    rb.set_defaults(fn=cmd_release_build_rc)
    rd = rel.add_parser("decide", help="re-apply a replacement rule to a finished RC's recorded paired evidence")
    rd.add_argument("--rc-dir", required=True, help="artifacts/rc/<name>-<commit>")
    rd.add_argument("--rule", choices=["strict", "prefer_traceable", "real_first"])
    rd.add_argument("--margin", action="append", help="per-model non-inferiority margin, e.g. detector=0.01")
    rd.add_argument("--apply", action="store_true", help="activate eligible RC models (audited)")
    rd.set_defaults(fn=cmd_release_decide)

    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--allow-public", action="store_true", help="explicit opt-in to bind non-loopback addresses")
    s.add_argument("--data-dir", default="var")
    s.set_defaults(fn=cmd_serve)

    ad = sub.add_parser("admin", help="API administration (keys, users)").add_subparsers(dest="sub", required=True)
    ack = ad.add_parser("create-key", help="create an API key (printed once)")
    ack.add_argument("--workspace", required=True)
    ack.add_argument("--role", required=True, choices=["admin", "operator", "reviewer", "readonly"])
    ack.add_argument("--name", required=True, help="human-readable key label")
    ack.add_argument("--data-dir", default="var")
    ack.set_defaults(fn=cmd_admin_create_key)
    alk = ad.add_parser("list-keys", help="list API keys (hashes and raw keys are never shown)")
    alk.add_argument("--data-dir", default="var")
    alk.set_defaults(fn=cmd_admin_list_keys)

    def pw_opts(sp) -> None:
        g = sp.add_mutually_exclusive_group()
        g.add_argument("--password-stdin", action="store_true", help="read the password from the first stdin line")
        g.add_argument("--generate-password", action="store_true", help="generate a one-time password (printed once)")

    acu = ad.add_parser("create-user", help="create a Studio user (password via prompt, stdin or generated)")
    acu.add_argument("--workspace", required=True)
    acu.add_argument("--username", required=True)
    acu.add_argument("--role", required=True, choices=["admin", "operator", "reviewer", "readonly"])
    acu.add_argument("--display-name")
    acu.add_argument("--data-dir", default="var")
    pw_opts(acu)
    acu.set_defaults(fn=cmd_admin_create_user)
    alu = ad.add_parser("list-users", help="list users (password hashes are never shown)")
    alu.add_argument("--data-dir", default="var")
    alu.set_defaults(fn=cmd_admin_list_users)
    arp = ad.add_parser("reset-password", help="set a new password, clear lockout, sign out all sessions")
    arp.add_argument("--username", required=True)
    arp.add_argument("--data-dir", default="var")
    pw_opts(arp)
    arp.set_defaults(fn=cmd_admin_reset_password)
    amr = ad.add_parser("reset-mfa", help="break-glass: remove a user's MFA and sign them out (audited)")
    amr.add_argument("--username", required=True)
    amr.add_argument("--data-dir", default="var")
    amr.set_defaults(fn=cmd_admin_reset_mfa)
    amp = ad.add_parser("mfa-policy", help="show or set which roles must use MFA in a workspace")
    amp.add_argument("--workspace", required=True)
    amp.add_argument("--set", choices=["none", "admin", "all"])
    amp.add_argument("--data-dir", default="var")
    amp.set_defaults(fn=cmd_admin_mfa_policy)
    akg = ad.add_parser("secret-keygen", help="print a new STRATAOCR_SECRET_KEY (MFA seed encryption key)")
    akg.set_defaults(fn=cmd_admin_secret_keygen)
    asu = ad.add_parser("set-user", help="change a user's role or disable/enable them (audited)")
    asu.add_argument("--username", required=True)
    asu.add_argument("--role", choices=["admin", "operator", "reviewer", "readonly"])
    en = asu.add_mutually_exclusive_group()
    en.add_argument("--disable", action="store_true")
    en.add_argument("--enable", action="store_true")
    asu.add_argument("--data-dir", default="var")
    asu.set_defaults(fn=cmd_admin_set_user)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except StrataError as exc:
        from strataocr.core.errors import exit_code

        payload = {"error": {"code": exc.code, "message": exc.message, "details": exc.details}}
        print(json.dumps(payload, ensure_ascii=False, default=str), file=sys.stderr)
        return exit_code(exc)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
