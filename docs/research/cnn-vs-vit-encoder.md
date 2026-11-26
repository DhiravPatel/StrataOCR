# CNN vs ViT encoder

Status: residual CNN implemented (StrataRecNet); ViT encoder not started.

## Alternatives
- Residual CNN with pooling to a width-aligned feature sequence (CRNN lineage, 2015).
- Vision Transformer encoder (ViT, 2020) over patches, as used in TrOCR (2021) and PARSeq (2022).
- Hybrid: CNN stem followed by Transformer layers.

## Tradeoffs
- CNN: strong locality prior, works from random initialization on small data, cheap on CPU/MPS, handles variable width through pooling and padding.
- ViT: global context and flexible scaling, but typically needs more data or pretraining to train well; attention cost grows with sequence length; variable-width padding needs masking.
- For a scratch-training track with laptop-scale compute and synthetic data, data efficiency favors the CNN.

## License concerns
Architecture ideas from papers are free to study; pretrained ViT weights would violate the Track A rule and must not be used.

## Chosen baseline
Residual CNN (4 stages, horizontal stride 4) + 2-layer BiLSTM (ADR-0005). The BiLSTM is packed by true widths so padding does not affect outputs.

## Open risks
- The fixed input height of 48 may limit very small or dense text.
- A compact ViT or hybrid may be better with more real data; the comparison has not been run.
- LSTM kernels differ across backends; MPS is checked against CPU in tests.
