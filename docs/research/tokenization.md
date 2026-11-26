# Tokenization: character vs grapheme vs subword

Status: Unicode code-point tokenizer implemented (`strataocr/recognition/tokenizer.py`).

## Alternatives
- Code points (chosen).
- Extended grapheme clusters as tokens.
- Subword units (BPE/unigram) over code points.
- Script-specific syllable (akshara) units.

## Tradeoffs
- Code points: small, closed vocabulary (944 tokens in `strata-vocab-v1`), exact round trip, no segmentation dependency. A conjunct is several tokens, so a single missing mark can be a visible error; sequences are longer than grapheme sequences.
- Graphemes: match what readers see, but Indic conjunct combinations make the set open-ended and large; rare combinations are untrainable, and segmentation rules depend on the Unicode version.
- Subword: shorter sequences but corpus-dependent vocabularies and less transparent errors; poorly suited to unseen strings (IDs, numbers).
- Evaluation does not have to match the token unit: grapheme error rate (GER) is computed in addition to CER (ADR-0004).

## License concerns
Vocabulary derived from Unicode block structure and repository text only. No third-party tokenizer files are used.

## Chosen baseline
Code-point tokens, NFC normalization, blank at index 0, no unknown token (out-of-vocabulary input raises). The specification's example config mentions `unicode_grapheme`; the implementation uses `unicode_codepoint`.

## Open risks
- The vocabulary covers eight Indic blocks plus Latin and symbols; scripts outside it (for example Odia, Arabic-script Urdu) require vocabulary changes.
- Characters used in real data but absent from the vocabulary will make training data fail encoding.
- Grapheme or subword tokens may help later and have not been tested.
