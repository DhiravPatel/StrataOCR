# Indic script handling

Status: Unicode utilities, vocabulary and synthetic rendering implemented for ten priority languages; recognition quality on real data is unmeasured.

## Alternatives and issues
- Normalization: NFC (chosen) vs NFKC vs none. NFC preserves distinctions such as nukta forms where precomposed characters exist.
- Unit of analysis: code point, grapheme cluster, akshara. Extended grapheme clusters (UAX #29) approximate perceived characters; whether they match script-specific aksharas depends on the Unicode version.
- Script vs language: Hindi and Marathi share Devanagari; script alone cannot determine language. The danda (U+0964, U+0965) is shared and treated as Common.
- Joiners: ZWJ and ZWNJ change rendering of conjuncts and are allowed in labels.
- Shaping: correct rendering needs a shaping engine (HarfBuzz via libraqm) for ligatures and reordering of vowel signs; without it, labels do not match pixels.
- Fonts: glyph coverage varies; a per-grapheme font-run cmap check avoids missing glyphs.
- Digits: native digits vs ASCII digits both occur in practice.

## License concerns
Noto fonts (OFL-1.1) are pinned by hash. Real Indic datasets (for example IIIT-ILST) must be verified before use; see `docs/data-governance/candidate-datasets.md`.

## Chosen baseline
NFC, code-point tokens, GER alongside CER, language as a manifest/sample property, script derived from characters, libraqm required for synthetic data.

## Open risks
- Script ranges in `strataocr/core/unicode.py` are hand-maintained.
- Writing-system specifics (Tamil, Malayalam chillu characters, Bengali and Gurmukhi variants, legacy font encodings) may produce label disagreements in real data.
- Mixed-script lines and numerals are tested only on synthetic data.
- Languages beyond the ten priorities (Odia, Urdu, others) are not supported.
