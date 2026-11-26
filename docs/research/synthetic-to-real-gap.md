# Synthetic-to-real domain gap

Status: synthetic line generator implemented; no real-document evaluation exists.

## Alternatives
- Synthetic-only training (current).
- Synthetic pretraining followed by fine-tuning on verified real data (planned, license permitting).
- Real data only.
- Self-training on unlabeled documents (not planned).

## Tradeoffs
- Synthetic data is license-clean, exactly labeled and deterministic, but lexicons here are random word lists, backgrounds are simple, and only a few fonts per script are used.
- Degradation augmentations (blur, noise, compression, fold, stains, perspective and others) cover some capture effects but are a hand-chosen set.
- Real held-out data is the only valid basis for accuracy claims; the specification requires it.
- Test splits are text-disjoint, which reduces leakage but does not make synthetic test results representative.

## License concerns
Text is original (CC0 lexicons); fonts are OFL-1.1 and pinned by SHA-256. Real datasets are blocked until verified (ADR-0007).

## Chosen baseline
Train smoke models on synthetic data for pipeline verification only. Evaluation reports state this limitation automatically for synthetic datasets.

## Open risks
- Models may overfit rendering artifacts of the generator.
- Real handwriting, stamps, low-quality scans and complex layouts are absent.
- Mixed-language lines are synthetic combinations, not natural code-mixing.
- A verified, redistributable real evaluation set has not been obtained.
