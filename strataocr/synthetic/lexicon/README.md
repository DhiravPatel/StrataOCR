# Lexicons

Word lists authored for StrataOCR by project contributors (individual common words and
phrases; no text was copied from copyrighted works). License: CC0-1.0.
They exist only to drive the synthetic renderer and are combined randomly, so they do not
form meaningful prose. Script syllable generators in `corpus.py` supplement them for
character coverage.

- `<lang>.txt`: the original short lists (about 50 entries per language, 106 for English).
- `v2/<lang>.txt`: 447–916 more everyday words per language, also authored for StrataOCR (CC0-1.0; ADR-0037).
- `cldr/<lang>.txt`: single words from Unicode CLDR names. **Not CC0**: Unicode-3.0, see `cldr/README.md`.
- `words/<lang>.txt`: 25,000 frequent words per language from CC0-1.0 text (ADR-0039); sources in `words/README.md`.
