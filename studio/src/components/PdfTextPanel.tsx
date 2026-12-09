import type { PdfTextLayer } from "../api/types";
import { formatScore } from "../lib/format";
import { StatusBadge } from "./ui";

/** Plain explanations of the server's failed checks (strataocr/pipeline/pdf_text_check.py). */
const ISSUES: Record<string, string> = {
  truncated: "The page stores more text than the safety limit, so it was cut off.",
  unmapped_characters: "Some characters have no usable Unicode value.",
  invisible_text: "The text is invisible, usually another program's OCR behind a scan.",
  page_is_an_image: "An image covers most of the page, so the page is probably a scan.",
  hidden_text: "Some of the text cannot be seen on the page.",
  broken_syllables: "Vowel signs are stored in the wrong place.",
  legacy_font: "The PDF uses an old font that stores Indic letters as Latin codes.",
  not_verified: "OCR found no text on the page, so the text could not be checked.",
  script_mismatch: "The text is in a different script from what is visible on the page.",
  partial_text: "The text covers only part of the page.",
  disagrees_with_ocr: "The text differs too much from what OCR read at the same place.",
};

export function PdfTextPanel({ layer }: { layer: PdfTextLayer }) {
  return (
    <>
      <p className="mb-2 text-xs text-slate-700">
        This text is stored in the PDF itself. It is shown separately and never changes the OCR result.
      </p>
      <p className="mb-2 flex flex-wrap items-center gap-2 text-xs text-slate-700">
        <StatusBadge status={layer.reliable ? "succeeded" : "failed"} label={layer.reliable ? "passed all checks" : "not reliable"} />
        <span>overlap with OCR {formatScore(layer.ocr_agreement)}</span>
      </p>
      {layer.issues.length ? (
        <ul aria-label="Failed checks" className="mb-2 list-disc pl-5 text-sm text-slate-800">
          {layer.issues.map((i) => (
            <li key={i}>{ISSUES[i] ?? i}</li>
          ))}
        </ul>
      ) : null}
      <pre
        dir="auto"
        tabIndex={0}
        aria-label="Text stored in the PDF"
        className="max-h-[32rem] overflow-auto whitespace-pre-wrap rounded border border-slate-200 p-2 font-sans text-sm"
      >
        {layer.text}
      </pre>
    </>
  );
}
