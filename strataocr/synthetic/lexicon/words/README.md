# Frequent words

25,000 single word forms per language, most frequent first, used only to draw words for synthetic training pages
(`text: v4`, ADR-0039). No sentences are kept. Written by `scripts/build_word_lexicon.py`. License of all sources: CC0-1.0.

| Source | Used for | Evidence (checked 2026-12-19) |
| --- | --- | --- |
| Common Voice sentence text, `server/data/<language>/` of <https://github.com/common-voice/common-voice> at commit `09df789a19cbef61767e0c2b52517d513f6040dc` | bn, en, hi, ml, mr, pa, ta; a few words of kn, te | `server/data/LICENSE` is the CC0 1.0 text (SHA-256 `bf474cdfd02e162603358e4e3615182018cad27593d2bf5e75ca13e4a5a6af0c`); the repository README says the sentences are CC0 (its code is MPL-2.0 and is not used) |
| Wikidata names and descriptions of items with an article in that language, and lexeme forms (ml, pa and a few others) | gu, kn, te; filling up the other Indic lists | Wikidata publishes its structured data under CC0-1.0 (<https://www.wikidata.org/wiki/Wikidata:Licensing>); fetched through the public query services |

Words come first from Common Voice by frequency (words seen once are dropped where the corpus is large), then from
Wikidata names by frequency, then from lexeme forms. Words with letters outside the recognizer vocabulary, other
scripts or digits are dropped, and old joiner spellings (Malayalam chillu letters, Bengali khanda ta) are modernized.

**Excluded on purpose:** Common Voice's `ta/wikisource-ta.txt`. The real evaluation pages come from Wikisource, so
Wikisource text is never a training source.
