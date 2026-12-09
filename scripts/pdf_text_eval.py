"""Measure the PDF text-layer reader and its reliability checks (ADR-0036).

Prints real Wikisource *validation* text (one page per language) to digital PDFs and reports, per PDF, the share of
words read back exactly, the verdict, and the agreement with OCR. The same checks then run on wrong text: every other
validation page of that language placed at the same positions. Producers: Chromium (two font choices) and, on macOS,
Quartz. Needs Studio's Playwright browser (``npx playwright install chromium``). The PDFs are temporary.

    .venv/bin/python scripts/pdf_text_eval.py --out benchmarks/reports/pdf-text/validation.json
"""

from __future__ import annotations

import argparse
import copy
import html
import json
import platform
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "datasets/real/strata-real-wikisource/validation.jsonl"
FONTS = {"hi": "Devanagari", "mr": "Devanagari", "gu": "Gujarati", "bn": "Bengali", "ta": "Tamil", "te": "Telugu",
         "kn": "Kannada", "ml": "Malayalam", "pa": "Gurmukhi", "en": ""}
QUARTZ = """ObjC.import('AppKit');
function run(argv) {
  const ref = JSON.parse(ObjC.unwrap($.NSString.stringWithContentsOfFileEncodingError(argv[0] + '/ref.json', 4, null)));
  for (const k in ref) {
    const tv = $.NSTextView.alloc.initWithFrame($.NSMakeRect(0, 0, 500, 700));
    tv.setString(ref[k].join('\\n')); tv.setFont($.NSFont.systemFontOfSize(14)); tv.sizeToFit;
    tv.dataWithPDFInsideRect(tv.bounds).writeToFileAtomically(argv[0] + '/' + k + '-quartz.pdf', true);
  }
}"""


def _browser() -> Path:
    bases = [Path.home() / "Library/Caches/ms-playwright", Path.home() / ".cache/ms-playwright"]
    found = [p for b in bases for p in sorted(b.glob("chromium_headless_shell-*/*/*shell*")) if p.is_file()]
    if not found:
        raise SystemExit("no Playwright Chromium found; run `npx playwright install chromium` in studio/")
    return found[-1]


def make_pdfs(pages: dict[str, list[str]], out: Path) -> list[Path]:
    (out / "ref.json").write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    browser = _browser()
    chromium = [str(browser), "--headless", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files"]
    for lang, lines in pages.items():
        fonts = [p for p in (ROOT / "assets/fonts").glob(f"NotoSans{FONTS[lang]}-*.ttf") if "Bold" not in p.name]
        if not fonts:
            raise SystemExit(f"no Noto Sans font for {lang}; run `make fonts`")
        face = f"@font-face{{font-family:X;src:url('{sorted(fonts)[0].as_uri()}')}}"
        for name, css in (("noto", f"{face} body{{font:14pt X}}"), ("system", "body{font:14pt sans-serif}")):
            src = out / f"{lang}-{name}.html"
            src.write_text(f"<meta charset=utf-8><style>{css}</style>"
                           + "".join(f"<p>{html.escape(ln)}</p>" for ln in lines), encoding="utf-8")
            subprocess.run([*chromium, f"--print-to-pdf={src.with_suffix('.pdf')}", src.as_uri()],  # noqa: S603
                           check=True, capture_output=True, timeout=120)
    if platform.system() == "Darwin":
        subprocess.run(["/usr/bin/osascript", "-l", "JavaScript", "-e", QUARTZ, str(out)],  # noqa: S603
                       check=True, capture_output=True, timeout=120)
    return sorted(out.glob("*.pdf"))


def main() -> int:
    from strataocr.core.unicode import normalize
    from strataocr.pipeline.ocr import OCRPipeline
    from strataocr.pipeline.pdf_text_check import MIN_AGREEMENT, compare_with_ocr
    from strataocr.preprocessing.input import InputLimits
    from strataocr.preprocessing.pdf import read_pdf

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    records = [json.loads(ln) for ln in RECORDS.read_text(encoding="utf-8").splitlines()]
    pages: dict[str, dict] = {}
    for r in records:
        if len(r["lines"]) >= 8 and sum(map(len, r["lines"])) >= 500:
            pages.setdefault(r["language"], r)
    pipe = OCRPipeline.from_registry()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for pdf in make_pdfs({k: r["lines"] for k, r in pages.items()}, Path(tmp)):
            lang, producer = pdf.stem.split("-")
            images, layers = read_pdf(pdf.read_bytes(), InputLimits(), with_text=True)
            result = pipe.process_pages(images, source={}, text_layers=layers)
            got = [p.pdf_text_layer for p in result.pages]
            stored = Counter(" ".join(t.text for t in got if t).split())
            want = [w for w in normalize(" ".join(pages[lang]["lines"])).split() if w.strip("_")]  # no ruled lines
            wrong = []
            for layer, page in zip(layers, result.pages, strict=True):
                for other in (r for r in records if r["language"] == lang and r is not pages[lang]):
                    words = " ".join(other["lines"]).split()
                    if layer is None or not words:
                        continue
                    fake, k = copy.deepcopy(layer), 0
                    for ln in fake.lines:
                        n = len(ln.text.split())
                        ln.text = " ".join(words[(k + i) % len(words)] for i in range(n))
                        k += n
                    wrong.append(compare_with_ocr(fake, page)[0])
            rows.append({
                "language": lang, "producer": producer, "pages": len(got), "words": len(want),
                "words_exact": round((stored & Counter(want)).total() / len(want), 4),
                "reliable": all(t is not None and t.reliable for t in got),
                "issues": sorted({i for t in got if t for i in t.issues}),
                "ocr_agreement_min": min((t.ocr_agreement or 0.0 for t in got if t), default=None),
                "wrong_text_agreement_max": round(max(wrong), 4) if wrong else None, "wrong_texts": len(wrong)})
            print(rows[-1])
    accepted = [r for r in rows if r["reliable"]]
    report = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"), "split": "validation",
        "note": "Real text, printed digitally by two producers. Not a sample of PDFs found in the wild.",
        "models": {k: m.version for k, m in result.models.items()}, "min_agreement": MIN_AGREEMENT,
        "summary": {
            "pdfs": len(rows), "accepted": len(accepted),
            "accepted_words_exact_min": min((r["words_exact"] for r in accepted), default=None),
            "accepted_agreement_min": min((r["ocr_agreement_min"] for r in accepted), default=None),
            "wrong_text_agreement_max": max((r["wrong_text_agreement_max"] or 0.0 for r in rows), default=None),
            "rejected": [f"{r['language']}-{r['producer']}" for r in rows if not r["reliable"]]},
        "pdfs": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
