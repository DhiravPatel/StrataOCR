/// <reference types="vitest" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import type { Plugin } from "vite";

// The StrataOCR API binds loopback by default; Studio only ever talks to it under /api.
const API_TARGET = process.env.STRATAOCR_API_URL ?? "http://127.0.0.1:8765";

const proxy = {
  "/api": { target: API_TARGET, changeOrigin: false, secure: true },
};

// Strict CSP for the production bundle only (Vite's dev server needs an inline preamble).
// Reverse proxies should also send it as a header; see README.md.
export const STUDIO_CSP =
  "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; script-src 'self'; " +
  "connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'none'";

function cspMeta(): Plugin {
  return {
    name: "studio-csp-meta",
    apply: "build",
    transformIndexHtml(html) {
      return html.replace(
        '<meta charset="UTF-8" />',
        `<meta charset="UTF-8" />\n    <meta http-equiv="Content-Security-Policy" content="${STUDIO_CSP}" />`,
      );
    },
  };
}

export default defineConfig({
  plugins: [react(), cspMeta()],
  server: { host: "127.0.0.1", port: 5173, strictPort: false, proxy },
  preview: { host: "127.0.0.1", port: 4173, proxy },
  build: { outDir: "dist", sourcemap: false, emptyOutDir: true },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/test/setup.ts"],
    include: ["src/**/*.test.{ts,tsx}"],
    // Component tests simulate typing and several renders; on a loaded CI runner they exceed vitest's 5 s
    // default (reproduced by running two suites in parallel). Budgets, not logic: keep them generous.
    testTimeout: 30_000,
  },
});
