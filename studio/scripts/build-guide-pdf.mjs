// Renders docs/guide/setup-guide.html to studio/public/strataocr-setup-guide.pdf with headless Chromium
// (Playwright, already a dev dependency for the end-to-end tests). No network is used: the page is a local
// file with inline styles and system fonts. Run: npm run guide:pdf
import { chromium } from "playwright";
import { fileURLToPath, pathToFileURL } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const src = path.resolve(here, "../../docs/guide/setup-guide.html");
const out = path.resolve(here, "../public/strataocr-setup-guide.pdf");

const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  await page.route("**/*", (route) => (route.request().url().startsWith("file:") ? route.continue() : route.abort()));
  await page.goto(pathToFileURL(src).href);
  const foot = "font-family: Menlo, monospace; font-size: 7px; color: #5c5648; width: 100%; padding: 0 18mm; display: flex; justify-content: space-between;";
  await page.pdf({
    path: out,
    format: "A4",
    printBackground: true,
    preferCSSPageSize: true,
    displayHeaderFooter: true,
    headerTemplate: "<span></span>",
    footerTemplate: `<div style="${foot}"><span>StrataOCR · Production setup guide</span><span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>`,
  });
  console.log(`wrote ${out}`);
} finally {
  await browser.close();
}
