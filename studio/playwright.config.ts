import { readFileSync } from "node:fs";
import { defineConfig, devices } from "@playwright/test";

// Run through the harness (`npm run e2e` / `make studio-e2e`), which starts the real API with real models
// and `vite preview`, then points STRATAOCR_E2E_STATE at a JSON file with the URLs and API keys.
const statePath = process.env.STRATAOCR_E2E_STATE;
if (!statePath) {
  throw new Error("STRATAOCR_E2E_STATE is not set: run `npm run e2e` (studio/e2e/harness.py) instead of `playwright test`.");
}
const state = JSON.parse(readFileSync(statePath, "utf8")) as { baseURL: string; tmpDir: string };

export default defineConfig({
  testDir: "./e2e",
  // The journeys share server state (one uploaded document flows through workspace -> export -> delete).
  fullyParallel: false,
  workers: 1,
  retries: 0,
  forbidOnly: !!process.env.CI,
  timeout: 120_000,
  expect: { timeout: 15_000 },
  reporter: [["list"]],
  // Traces/screenshots of failures go to the harness temp dir (kept automatically when a run fails).
  outputDir: `${state.tmpDir}/playwright`,
  use: {
    baseURL: state.baseURL,
    headless: true,
    acceptDownloads: true,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 1000 } } }],
});
