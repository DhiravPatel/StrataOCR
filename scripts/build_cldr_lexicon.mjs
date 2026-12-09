// Writes strataocr/synthetic/lexicon/cldr/<lang>.txt: single words from Unicode CLDR names (languages, countries,
// currencies, units, months, weekdays), read from the CLDR data built into Node's ICU (Unicode License v3, see
// strataocr/synthetic/lexicon/cldr/README.md). No network. The committed files are the source of truth: another Node
// version carries another CLDR version and changes the training data.
//
//     node scripts/build_cldr_lexicon.mjs
import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const OUT = join(dirname(fileURLToPath(import.meta.url)), "../strataocr/synthetic/lexicon/cldr");
const SCRIPTS = { hi: "Devanagari", mr: "Devanagari", gu: "Gujarati", bn: "Bengali", ta: "Tamil", te: "Telugu", kn: "Kannada", ml: "Malayalam", pa: "Gurmukhi", en: "Latin" };
const az = [..."abcdefghijklmnopqrstuvwxyz"];
const pairs = az.flatMap((a) => az.map((b) => a + b));

for (const [lang, script] of Object.entries(SCRIPTS)) {
  const words = new Set();
  const pure = new RegExp(`^[\\p{sc=${script}}\\u200c\\u200d]+$`, "u");
  const add = (s) => {
    for (const w of (s ?? "").normalize("NFC").split(/[\s/(),.\-–’'&0-9]+/)) {
      if (w.length < 2 || !pure.test(w) || !/\p{L}/u.test(w)) continue;
      // English: plain letters only, as accented names are outside the recognizer's vocabulary.
      if (lang === "en" && !/^[A-Za-z]+$/.test(w)) continue;
      words.add(w);
    }
  };
  const names = (type, codes) => {
    const d = new Intl.DisplayNames([lang], { type, fallback: "none" });
    for (const c of codes) add(d.of(c));
  };
  names("region", pairs.map((p) => p.toUpperCase()));
  names("language", pairs.flatMap((p) => [p, ...az.map((c) => p + c)]));
  names("currency", Intl.supportedValuesOf("currency"));
  for (const unit of Intl.supportedValuesOf("unit"))
    for (const n of [1, 5]) add(new Intl.NumberFormat(lang, { style: "unit", unit, unitDisplay: "long" }).format(n));
  for (let i = 0; i < 12; i++) {
    const day = new Date(Date.UTC(2024, i, i + 1));
    for (const calendar of ["gregory", "indian", "islamic", "hebrew"])
      add(new Intl.DateTimeFormat(lang, { calendar, month: "long", weekday: "long", timeZone: "UTC" }).format(day));
  }
  const sorted = [...words].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  writeFileSync(join(OUT, `${lang}.txt`), sorted.join("\n") + "\n");
  console.log(lang, sorted.length);
}
console.log("CLDR", process.versions.cldr);
