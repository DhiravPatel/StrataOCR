# Architecture

StrataOCR is a self-hostable OCR platform whose primary models are original architectures trained from random initialization. The product contract is `docs/StrataOCR_Master_Engineering_Specification.md`.

Current state: a scratch-trained line recognizer with data governance, synthetic data, training, evaluation and a model registry. Detection, the end-to-end pipeline, PDF handling, API, SDK, Studio, authentication, layout, tables, handwriting and Docker deployment are Planned and not implemented.

- Module map, data flow and storage: [docs/architecture/overview.md](docs/architecture/overview.md)
- Decisions (ADR-0001 to ADR-0014): [docs/decisions/README.md](docs/decisions/README.md)
- Research notes: [docs/research/](docs/research/)
- Data governance: [docs/data-governance/](docs/data-governance/)
- Threat model: [docs/security/threat-model.md](docs/security/threat-model.md)
- Recognition metrics: [docs/evaluation/recognition-metrics.md](docs/evaluation/recognition-metrics.md)
