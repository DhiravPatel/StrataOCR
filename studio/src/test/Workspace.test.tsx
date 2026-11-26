import { describe, expect, it } from "vitest";
import { checkFile } from "../pages/Workspace";
import type { Limits } from "../api/types";

const limits = { max_upload_bytes: 10 } as Limits;

describe("client-side upload checks mirror /capabilities limits", () => {
  it("rejects files above max_upload_bytes", () => {
    const f = new File([new Uint8Array(11)], "big.png", { type: "image/png" });
    expect(checkFile(f, limits, ["image/png"]).error).toMatch(/server limit/);
  });
  it("accepts files at the limit", () => {
    const f = new File([new Uint8Array(10)], "ok.png", { type: "image/png" });
    expect(checkFile(f, limits, ["image/png"])).toEqual({});
  });
  it("rejects empty files and warns on unlisted types", () => {
    expect(checkFile(new File([], "e.png"), limits, ["image/png"]).error).toMatch(/empty/);
    expect(checkFile(new File([new Uint8Array(2)], "a.gif", { type: "image/gif" }), limits, ["image/png"]).warning).toMatch(/sniffs/);
  });
});
