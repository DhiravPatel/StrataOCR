# ADR-0001: Monorepo and package boundaries

## Status
Accepted. Implemented for the packages listed under "Decision"; several subpackages are empty placeholders (see Consequences).

## Context
The specification (section 8) suggests a monorepo with top-level `models/` and `training/` directories next to a `strataocr/` package. StrataOCR needs one installable package, one version, and a clear place for each concern (data, models, training, evaluation, registry, serving).

## Alternatives
1. Suggested layout: top-level `models/` and `training/` directories.
2. Multiple distributable packages (for example separate core, training and serving packages).
3. One package `strataocr` with a subpackage per concern (chosen).

## Decision
One Python package `strataocr` with subpackages: `core`, `data`, `synthetic`, `recognition`, `detection`, `pipeline`, `training`, `evaluation`, `registry`, `api`, `sdk`, `cli`, `preprocessing`, `layout`, `tables`, `document`, `handwriting`, `inference`.

- Model code lives in `strataocr/<task>/` (for example `strataocr/recognition/`).
- Training code lives in `strataocr/training/`.
- Top-level directories: `configs/`, `datasets/` (data is gitignored; manifests are produced by the generator), `docs/`, `studio/`, `tests/`, `deployment/`, `benchmarks/`, `assets/fonts` (binaries gitignored, pinned by SHA-256 in `configs/fonts/inventory.yaml`), `artifacts/` (gitignored: experiments, models, `registry.sqlite`, `tracking.sqlite`).

## Rationale
- Top-level importable directories named `models` or `training` would install as generic top-level names and can collide with other distributions in site-packages. Keeping everything under `strataocr.` avoids this.
- A single package keeps versioning and provenance (`strataocr` version, git commit) simple for a single-node product.
- Large binaries and generated data stay out of Git; manifests and checksums are the source of truth.

## Consequences
- This deviates from the layout suggested in the specification; the specification's intent (separation of model and training code) is preserved by subpackage boundaries.
- Implemented today: `core`, `data`, `synthetic`, `recognition`, `training`, `evaluation`, `registry`, `cli`. The subpackages `detection`, `pipeline`, `api`, `sdk`, `preprocessing`, `layout`, `tables`, `document`, `handwriting`, `inference` currently contain only `__init__.py` and are Planned.
- Import direction should flow from `core` outward; `core` must not import task packages.

## Risks
- A single package can accumulate heavy dependencies (torch, FastAPI) for users who need only part of it; optional dependency groups may be needed later.
- Boundaries are by convention and are not yet enforced by tooling.
