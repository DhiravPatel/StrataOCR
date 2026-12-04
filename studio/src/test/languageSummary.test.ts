import { describe, expect, it } from "vitest";
import { languageSummary } from "../lib/format";

describe("languageSummary", () => {
  it("shows status, maturity and the real evidence behind it", () => {
    expect(
      languageSummary({
        code: "hi",
        script: "Devanagari",
        status: "experimental",
        maturity: "alpha",
        real_test: {
          dataset: "strata-real-wikisource-0.2.0", split: "test", page_cer: 0.3406, page_cer_ci95: [0.29, 0.41],
          books: 12, pages: 23, comparable: true, report_created_at: null, scope: "books",
        },
      }),
    ).toBe("hi: experimental, alpha, real page CER 0.341 on 12 books");
  });

  it("works with older servers that send only a status", () => {
    expect(languageSummary({ code: "en", script: "Latin", status: "experimental: synthetic-only evaluation" })).toBe(
      "en: experimental: synthetic-only evaluation",
    );
  });
});
