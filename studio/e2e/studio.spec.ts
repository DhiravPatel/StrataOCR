// Real-browser journeys against the REAL StrataOCR API with REAL (tiny, experimental) models.
// Nothing is mocked: start through `npm run e2e` (e2e/harness.py), which provides STRATAOCR_E2E_STATE.
import { createHmac } from "node:crypto";
import { readFileSync, statSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test, type Browser, type Page } from "@playwright/test";

interface E2EState {
  baseURL: string;
  apiURL: string;
  adminKey: string;
  readonlyKey: string;
  operatorKey: string;
  reviewerKey: string;
  adminUser: string;
  adminPassword: string;
}
const state = JSON.parse(readFileSync(process.env.STRATAOCR_E2E_STATE as string, "utf8")) as E2EState;

// A real rendered synthetic page from the repository (read-only); uploaded under a unique name.
const PAGE_IMAGE = resolve(dirname(fileURLToPath(import.meta.url)), "../../datasets/synthetic/strata-synth-pages-smoke/images/test/test-000000.png");
const UPLOAD_NAME = `e2e-page-${Date.now()}.png`;
// Shared across the serial journeys: the document created in the workspace journey.
let documentId = "";

// ------------------------------------------------------------------ console error guard
interface ConsoleGuard {
  errors: string[];
  /** Console errors matching one of these are expected for the current test. */
  allow: RegExp[];
}
const guards = new WeakMap<Page, ConsoleGuard>();

// On every signed-out page load Studio probes GET /auth/session for an existing cookie session; the
// browser logs the expected 401 of that probe.
const SESSION_PROBE_401 = /status of 401 \(Unauthorized\) @ \S+\/api\/v1\/auth\/session$/;

function guard(page: Page): ConsoleGuard {
  const g: ConsoleGuard = { errors: [], allow: [SESSION_PROBE_401] };
  guards.set(page, g);
  page.on("console", (msg) => {
    if (msg.type() === "error") g.errors.push(`${msg.text()} @ ${msg.location().url}`);
  });
  page.on("pageerror", (err) => g.errors.push(`pageerror: ${err.message}`));
  return g;
}

function assertNoConsoleErrors(page: Page) {
  const g = guards.get(page);
  if (!g) return;
  const unexpected = g.errors.filter((e) => !g.allow.some((re) => re.test(e)));
  expect(unexpected, "unexpected browser console errors").toEqual([]);
}

test.beforeEach(async ({ page }) => {
  guard(page);
});

test.afterEach(async ({ page }) => {
  assertNoConsoleErrors(page);
});

function allowConsole(page: Page, ...patterns: RegExp[]) {
  guards.get(page)?.allow.push(...patterns);
}

// ------------------------------------------------------------------ helpers
async function signIn(page: Page, key: string, role: string) {
  await page.goto("/signin");
  await expect(page.getByRole("heading", { name: "Sign in to StrataOCR Studio" })).toBeVisible();
  await page.getByRole("button", { name: "Use an API key instead" }).click();
  await page.getByLabel("API key").fill(key);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByText(`role: ${role}`)).toBeVisible();
}

async function signInWithPassword(page: Page, username: string, password: string, role: string) {
  await page.goto("/signin");
  await expect(page.getByRole("heading", { name: "Sign in to StrataOCR Studio" })).toBeVisible();
  await page.getByLabel("Username", { exact: true }).fill(username);
  await page.getByLabel("Password", { exact: true }).fill(password);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByText(`role: ${role}`)).toBeVisible();
  await expect(page.getByText("via: password session")).toBeVisible();
}

async function signOut(page: Page) {
  await page.getByRole("complementary").getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByRole("heading", { name: "Sign in to StrataOCR Studio" })).toBeVisible();
}

/** A second, isolated browser context (separate cookie jar) with the same console guard. */
async function newIsolatedPage(browser: Browser): Promise<Page> {
  const ctx = await browser.newContext({ baseURL: state.baseURL, viewport: { width: 1440, height: 1000 } });
  const p = await ctx.newPage();
  guard(p);
  return p;
}

async function goNav(page: Page, label: string, heading: string) {
  await page.getByRole("navigation", { name: "Primary" }).getByRole("link", { name: label }).click();
  await expect(page.getByRole("heading", { level: 1, name: heading })).toBeVisible();
}

/** Lightweight accessibility smoke (no axe dependency): landmarks and accessible names. */
async function assertA11ySmoke(page: Page, opts: { nav: boolean }) {
  await expect(page.getByRole("main")).toHaveCount(1);
  if (opts.nav) await expect(page.getByRole("navigation", { name: "Primary" })).toBeVisible();
  await expect(page.locator("h1")).toHaveCount(1);
  const controls = page.locator("input:not([type=hidden]), select, textarea, button, [role=tab]");
  const n = await controls.count();
  expect(n).toBeGreaterThan(0);
  for (let i = 0; i < n; i++) {
    const c = controls.nth(i);
    if (!(await c.isVisible())) continue;
    await expect(c, `control #${i} (${await c.evaluate((el) => el.outerHTML.slice(0, 120))}) needs an accessible name`).toHaveAccessibleName(/\S/);
  }
  const imgs = page.locator("img");
  for (let i = 0; i < (await imgs.count()); i++) {
    await expect(imgs.nth(i)).toHaveAttribute("alt", /\S/);
  }
}

async function expectPageImageRendered(page: Page) {
  const img = page.getByRole("img", { name: "Uploaded page 1" });
  await expect(img).toBeVisible();
  await expect
    .poll(() => img.evaluate((el) => (el as HTMLImageElement).complete && (el as HTMLImageElement).naturalWidth))
    .toBeGreaterThan(0);
  return img;
}

async function expectOverlayAndText(page: Page) {
  const overlay = page.getByTestId("polygon-overlay");
  await expect(overlay).toBeVisible();
  await expect.poll(() => overlay.locator("polygon").count()).toBeGreaterThan(0);
  const lineInputs = page.getByRole("textbox", { name: /^Line \d+ text \(local edit\)$/ });
  await expect.poll(() => lineInputs.count()).toBeGreaterThan(0);
  const texts = await lineInputs.evaluateAll((els) => els.map((e) => (e as HTMLInputElement).value));
  expect(texts.join("").trim().length, "recognized text should be non-empty").toBeGreaterThan(0);
}

// ------------------------------------------------------------------ journeys
test.describe.configure({ mode: "serial" });

test("1. sign-in: invalid key shows error code; admin key shows role and experimental banner", async ({ page }) => {
  // The browser logs the 401 response of the invalid-key validation request.
  allowConsole(page, /status of 401 \(Unauthorized\) @ \S+\/api\/v1\/(me|capabilities)$/);
  await page.goto("/signin");
  await page.getByRole("button", { name: "Use an API key instead" }).click();
  await page.getByLabel("API key").fill(`sk_strata_${"A".repeat(43)}`);
  await page.getByRole("button", { name: "Sign in" }).click();
  const alert = page.getByRole("alert").filter({ hasText: "Sign-in failed" });
  await expect(alert).toBeVisible();
  await expect(alert).toContainText("code: unauthorized");
  await expect(alert).toContainText("HTTP 401");
  await expect(page.getByRole("navigation", { name: "Primary" })).toHaveCount(0);

  await page.getByLabel("API key").fill(state.adminKey);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByText("role: admin")).toBeVisible();
  await expect(page.getByRole("heading", { level: 1, name: "Dashboard" })).toBeVisible();
  const banner = page.getByRole("note", { name: "Model quality warning" });
  await expect(banner).toBeVisible();
  await expect(banner).toContainText("Experimental smoke-test models");
  await expect(page.getByRole("alert")).toHaveCount(0);
});

test("2. OCR workspace: upload a real page, run a real job, inspect image, polygons, text and tabs", async ({ page }) => {
  await signIn(page, state.adminKey, "admin");
  await goNav(page, "OCR Workspace", "OCR Workspace");
  await page.getByLabel("Image or PDF").setInputFiles({
    name: UPLOAD_NAME,
    mimeType: "image/png",
    buffer: readFileSync(PAGE_IMAGE),
  });
  await expect(page.getByText(`Selected: ${UPLOAD_NAME}`)).toBeVisible();
  await page.getByRole("button", { name: "Upload and run OCR" }).click();
  await expect(page.getByRole("status").filter({ hasText: "Result loaded." })).toBeVisible({ timeout: 100_000 });
  await expect(page.getByRole("alert")).toHaveCount(0);

  documentId = (await page.locator("dt", { hasText: /^Document$/ }).locator("xpath=following-sibling::dd[1]").innerText()).trim();
  expect(documentId).toMatch(/\S{8,}/);
  await expect(page.locator("dt", { hasText: /^Status$/ }).locator("xpath=following-sibling::dd[1]")).toContainText("succeeded");

  const img = await expectPageImageRendered(page);
  await expect(img).toHaveAttribute("src", /^blob:/); // local object URL of the selected file
  await expectOverlayAndText(page);
  await expect(page.getByRole("note", { name: "Model quality warning" })).toBeVisible();

  const tablist = page.getByRole("tablist", { name: "Result details" });
  for (const name of [/^Blocks \(\d+\)$/, /^Tables \(\d+\)$/, /^Fields$/, /^Text$/]) {
    const tab = tablist.getByRole("tab", { name });
    await tab.click();
    await expect(tab).toHaveAttribute("aria-selected", "true");
    const panel = page.getByRole("tabpanel");
    await expect(panel).toBeVisible();
    await expect(panel).not.toBeEmpty();
    await expect(panel.getByRole("alert")).toHaveCount(0);
  }
  await assertA11ySmoke(page, { nav: true });
});

test("3. export: reopened document shows the server page image; JSON and HTML downloads are non-empty", async ({ page }) => {
  expect(documentId, "journey 2 must have created a document").not.toBe("");
  await signIn(page, state.adminKey, "admin");
  // No local file in this tab: the image must come from GET /documents/{id}/pages/0/image.
  const pageImage = page.waitForResponse((r) => new URL(r.url()).pathname === `/api/v1/documents/${documentId}/pages/0/image`);
  await page.goto(`/workspace?document=${encodeURIComponent(documentId)}`);
  await expect(page.getByRole("status").filter({ hasText: "Loaded latest succeeded result." })).toBeVisible({ timeout: 30_000 });
  const imgRes = await pageImage;
  expect(imgRes.status()).toBe(200);
  expect(imgRes.headers()["content-type"]).toContain("image/png");
  const img = await expectPageImageRendered(page);
  await expect(img).toHaveAttribute("src", /^blob:/);
  await expectOverlayAndText(page);

  for (const [format, check] of [
    ["JSON", (body: string) => {
      const parsed = JSON.parse(body) as { pages?: unknown[] };
      expect(Array.isArray(parsed.pages) && parsed.pages.length > 0).toBe(true);
    }],
    ["HTML", (body: string) => {
      expect(body.toLowerCase()).toContain("<!doctype html>");
      expect(body).toContain('<section data-page="0">');
    }],
  ] as const) {
    const downloadPromise = page.waitForEvent("download");
    await page.getByRole("button", { name: `Export ${format}` }).click();
    const download = await downloadPromise;
    const path = await download.path();
    expect(download.suggestedFilename()).toMatch(new RegExp(`\\.${format.toLowerCase()}$`));
    expect(statSync(path).size, `${format} export should be non-empty`).toBeGreaterThan(0);
    check(readFileSync(path, "utf8"));
    await expect(page.getByText(`Downloaded ${download.suggestedFilename()}`)).toBeVisible();
  }
  await expect(page.getByRole("alert")).toHaveCount(0);
});

test("4. documents: uploaded document is listed and can be deleted via the confirmation dialog", async ({ page }) => {
  await signIn(page, state.adminKey, "admin");
  await goNav(page, "Documents", "Documents");
  const entry = page.getByRole("button", { name: UPLOAD_NAME, exact: true });
  await expect(entry).toBeVisible();
  await assertA11ySmoke(page, { nav: true });

  await page.getByRole("button", { name: `Delete ${UPLOAD_NAME}` }).click();
  const dialog = page.getByRole("alertdialog", { name: "Delete document?" });
  await expect(dialog).toBeVisible();
  await expect(dialog).toContainText(UPLOAD_NAME);
  await dialog.getByRole("button", { name: "Delete permanently" }).click();
  await expect(dialog).toHaveCount(0);
  await expect(page.getByText(`Deleted ${UPLOAD_NAME}.`)).toBeVisible();
  await expect(entry).toHaveCount(0);

  // The server agrees: the document is gone (404 for the admin key).
  const res = await page.request.get(`${state.apiURL}/api/v1/documents/${documentId}`, {
    headers: { Authorization: `Bearer ${state.adminKey}` },
  });
  expect(res.status()).toBe(404);
});

test("5. readonly key: no upload control, server rejects uploads, no key management", async ({ page }) => {
  await signIn(page, state.readonlyKey, "readonly");
  await goNav(page, "OCR Workspace", "OCR Workspace");
  await expect(page.getByText("Uploading and creating jobs requires the operator or admin role.")).toBeVisible();
  await expect(page.getByLabel("Image or PDF")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Upload and run OCR" })).toHaveCount(0);

  // The UI gating is cosmetic; the API is the authority and must refuse the upload.
  const res = await page.request.post(`${state.apiURL}/api/v1/documents`, {
    headers: { Authorization: `Bearer ${state.readonlyKey}` },
    multipart: { file: { name: "x.png", mimeType: "image/png", buffer: readFileSync(PAGE_IMAGE) } },
  });
  expect(res.status()).toBe(403);
  expect(((await res.json()) as { error: { code: string } }).error.code).toBe("forbidden");

  await goNav(page, "Settings", "Settings");
  await expect(page.getByText("Key management requires the admin role.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Create key" })).toHaveCount(0);
  await expect(page.getByRole("button", { name: /^Revoke key / })).toHaveCount(0);
  await expect(page.getByRole("form", { name: "Create user" })).toHaveCount(0);
  await expect(page.getByRole("navigation", { name: "Primary" }).getByRole("link", { name: "Audit log" })).toHaveCount(0);
  await assertA11ySmoke(page, { nav: true });
});

test("6. accessibility smoke: landmarks and accessible names on the main screens", async ({ page }) => {
  await page.goto("/signin");
  await assertA11ySmoke(page, { nav: false });
  await signIn(page, state.adminKey, "admin");
  for (const [label, heading] of [
    ["Dashboard", "Dashboard"],
    ["OCR Workspace", "OCR Workspace"],
    ["Documents", "Documents"],
    ["Batch Jobs", "Batch Jobs"],
    ["Annotation", "Annotation"],
    ["Model Registry", "Model Registry"],
    ["Evaluation", "Evaluation"],
    ["Audit log", "Audit log"],
    ["Settings", "Settings"],
  ] as const) {
    await goNav(page, label, heading);
    await page.waitForLoadState("networkidle");
    await assertA11ySmoke(page, { nav: true });
  }
  const skip = page.getByRole("link", { name: "Skip to main content" });
  await expect(skip).toHaveAttribute("href", "#main");
});

test("7. password sign-in: create a user, sign in as them, change password, audit trail, sign out; CSRF enforced", async ({ page, browser }) => {
  const newUser = `e2e-alice-${Date.now()}`;
  const newPassword = `e2e passphrase ${Date.now()} ok`;

  // --- admin signs in with a password (HttpOnly, SameSite=Strict cookie; CSRF token kept in memory only)
  await page.goto("/signin");
  await assertA11ySmoke(page, { nav: false });
  await signInWithPassword(page, state.adminUser, state.adminPassword, "admin");
  const cookie = (await page.context().cookies()).find((c) => c.name === "strataocr_session");
  expect(cookie, "session cookie must be set").toBeTruthy();
  expect(cookie!.httpOnly).toBe(true);
  expect(cookie!.sameSite).toBe("Strict");
  expect(cookie!.path).toBe("/api/v1");
  const stored = await page.evaluate(() => JSON.stringify({ ...window.localStorage, ...window.sessionStorage }));
  expect(stored).toBe("{}");
  expect(await page.evaluate(() => document.cookie)).not.toContain("strataocr_session");

  // --- a cookie-session POST without X-CSRF-Token is rejected by the server (fetch from inside the page)
  allowConsole(page, /status of 403 \(Forbidden\) @ \S+\/api\/v1\/admin\/users$/);
  const probe = await page.evaluate(async () => {
    const r = await fetch("/api/v1/admin/users", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ username: "csrf-probe", role: "admin" }),
    });
    const b = (await r.json()) as { error: { code: string } | null };
    return { status: r.status, code: b.error?.code };
  });
  expect(probe).toEqual({ status: 403, code: "csrf_failed" });

  // --- a reload restores the session via GET /auth/session (CSRF token re-fetched into memory); the
  // user creation below is a CSRF-protected POST made after the reload.
  await page.reload();
  await expect(page.getByText("via: password session")).toBeVisible();

  // --- create a user; the generated one-time password is shown once
  await goNav(page, "Settings", "Settings");
  const create = page.getByRole("form", { name: "Create user" });
  await create.getByLabel("Username").fill(newUser);
  await create.getByLabel("Role").selectOption("operator");
  await create.getByRole("button", { name: "Create user" }).click();
  const otpPanel = page.getByRole("alert").filter({ hasText: "one-time password shown once" });
  await expect(otpPanel).toBeVisible();
  await expect(otpPanel).toContainText(`“${newUser}” created`);
  await expect(otpPanel.getByRole("button", { name: "Copy" })).toBeVisible();
  const oneTime = await otpPanel.getByLabel("One-time password").inputValue();
  expect(oneTime.length).toBeGreaterThanOrEqual(12);
  await otpPanel.getByRole("button", { name: "I have shared it — hide" }).click();
  await expect(otpPanel).toHaveCount(0);
  await expect(page.getByRole("textbox", { name: "One-time password" })).toHaveCount(0);
  await expect(page.getByLabel(`Role for ${newUser}`)).toHaveValue("operator");
  await expect(page.getByRole("cell", { name: "csrf-probe" })).toHaveCount(0); // the CSRF probe created nothing
  await assertA11ySmoke(page, { nav: true });

  // --- the new user signs in from a separate browser context and changes their password
  const p2 = await newIsolatedPage(browser);
  try {
    await signInWithPassword(p2, newUser, oneTime, "operator");
    await goNav(p2, "Settings", "Settings");
    await expect(p2.getByRole("form", { name: "Create user" })).toHaveCount(0);
    await expect(p2.getByRole("navigation", { name: "Primary" }).getByRole("link", { name: "Audit log" })).toHaveCount(0);
    const account = p2.getByRole("form", { name: "Change password" });
    await account.getByLabel("Current password").fill(oneTime);
    await account.getByLabel("New password", { exact: true }).fill(newPassword);
    await account.getByLabel("Confirm new password").fill(newPassword);
    await account.getByRole("button", { name: "Change password" }).click();
    await expect(p2.getByText("Password changed. Your other sessions were signed out.")).toBeVisible();
    for (const label of ["Current password", "New password", "Confirm new password"]) {
      await expect(account.getByLabel(label, { exact: true })).toHaveValue("");
    }
    // The new CSRF token is in use: signing out (a POST) succeeds, then the new password works.
    await signOut(p2);
    await signInWithPassword(p2, newUser, newPassword, "operator");
    await signOut(p2);
    assertNoConsoleErrors(p2);
  } finally {
    await p2.context().close();
  }

  // --- the admin sees the events in the audit log
  await goNav(page, "Audit log", "Audit log");
  const table = page.getByRole("table", { name: "Audit events" });
  await page.getByLabel("Action").selectOption("user");
  await page.getByRole("button", { name: "Apply filters" }).click();
  await expect(table.getByRole("row").filter({ hasText: "user.create" }).filter({ hasText: newUser }).first()).toBeVisible();
  await page.getByLabel("Action").selectOption("auth");
  await page.getByRole("button", { name: "Apply filters" }).click();
  await expect(table.getByRole("row").filter({ hasText: "auth.password_change" }).filter({ hasText: newUser }).first()).toBeVisible();
  await expect(table.getByRole("row").filter({ hasText: "auth.login" }).filter({ hasText: newUser }).first()).toBeVisible();
  await expect(table.getByRole("row").filter({ hasText: "auth.logout" }).filter({ hasText: newUser }).first()).toBeVisible();
  await expect(table).not.toContainText("user.create"); // the category filter applies
  await assertA11ySmoke(page, { nav: true });

  // --- sign out: the server session is gone
  await signOut(page);
  expect((await page.context().cookies()).find((c) => c.name === "strataocr_session")).toBeUndefined();
  const after = await page.evaluate(async () => (await fetch("/api/v1/auth/session", { credentials: "same-origin" })).status);
  expect(after).toBe(401);
});

test("8. annotation: operator corrects a page, a different reviewer approves, admin exports a fail-closed dataset", async ({ page, browser }) => {
  test.slow(); // a real OCR job, four saved revisions, a review and an export in one journey
  // --- setup through the API (the upload/OCR UI is covered by journey 2): a document with a succeeded job
  const auth = { Authorization: `Bearer ${state.operatorKey}` };
  const annName = `e2e-annotate-${Date.now()}.png`;
  const up = await page.request.post(`${state.apiURL}/api/v1/documents`, {
    headers: auth,
    multipart: { file: { name: annName, mimeType: "image/png", buffer: readFileSync(PAGE_IMAGE) } },
  });
  expect(up.status()).toBe(201);
  const docId = ((await up.json()) as { data: { id: string } }).data.id;
  const jr = await page.request.post(`${state.apiURL}/api/v1/ocr/jobs`, { headers: auth, data: { document_id: docId } });
  expect(jr.status()).toBe(202);
  const jobId = ((await jr.json()) as { data: { id: string } }).data.id;
  await expect
    .poll(
      async () => {
        const r = await page.request.get(`${state.apiURL}/api/v1/ocr/jobs/${jobId}`, { headers: auth });
        return ((await r.json()) as { data: { status: string } }).data.status;
      },
      { timeout: 100_000, intervals: [500] },
    )
    .toBe("succeeded");

  // --- operator (API key) starts an annotation from the OCR result
  await signIn(page, state.operatorKey, "operator");
  await goNav(page, "Annotation", "Annotation");
  await expect(page.getByRole("form", { name: "Create export" })).toHaveCount(0); // admin only
  const form = page.getByRole("form", { name: "New annotation" });
  await expect(form.getByRole("option", { name: new RegExp(annName.replace(/\./g, "\\.")) })).toHaveCount(1);
  await form.getByLabel("Document").selectOption(docId);
  await expect(form.getByLabel("the latest succeeded OCR result (model output to correct)")).toBeChecked();
  // Start from an empty page: prefilled smoke-model text is multi-script with no region language, which the
  // export's dataset validator rejects (label_script_not_allowed) for the default "en" manifest language.
  await form.getByLabel("an empty page").check();
  await form.getByRole("button", { name: "Start annotation" }).click();
  const workflow = page.getByRole("region", { name: "Review workflow" });
  await expect(workflow).toContainText("draft");
  await expect(workflow).toContainText("Revision 1");
  await expect(page.getByText("0 of 0 regions shown.")).toBeVisible();
  const annotationPath = new URL(page.url()).pathname;
  expect(annotationPath).toMatch(/^\/annotation\/[0-9a-f]{32}$/);

  const img = page.getByRole("img", { name: "Page 1 being annotated" });
  await expect.poll(() => img.evaluate((el) => (el as HTMLImageElement).complete && (el as HTMLImageElement).naturalWidth)).toBeGreaterThan(0);
  const overlay = page.getByTestId("annotation-overlay");
  await expect(overlay).toBeVisible();

  // --- draw a new line region
  await page.getByLabel("New region level").selectOption("line");
  await page.getByRole("button", { name: "Draw region" }).click();
  const box = (await overlay.boundingBox())!;
  await page.mouse.move(box.x + box.width * 0.1, box.y + box.height * 0.1);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.4, box.y + box.height * 0.18, { steps: 6 });
  await page.mouse.up();
  await expect(page.getByRole("heading", { name: /^Region new-1 \(line\)$/ })).toBeVisible();
  await expect(overlay.locator('polygon[data-selected="true"][data-id="new-1"]')).toHaveCount(1);
  await expect(page.getByText("Unsaved changes")).toBeVisible();

  // --- transcribe it and save (revision 2)
  await page.getByLabel("Region text").fill("E2E corrected text");
  await page.getByLabel("Language").selectOption("en");
  await page.getByLabel("Revision comment (optional)").fill("e2e: add a line");
  await page.getByRole("button", { name: "Save revision" }).click();
  await expect(page.getByRole("status").filter({ hasText: "Saved revision 2." })).toBeVisible();
  await expect(page.getByText("All changes saved")).toBeVisible();

  // --- drag a vertex of the selected region (revision 3)
  const handle = overlay.getByTestId("vertex-handle-2");
  const hb = (await handle.boundingBox())!;
  await page.mouse.move(hb.x + hb.width / 2, hb.y + hb.height / 2);
  await page.mouse.down();
  await page.mouse.move(hb.x + hb.width / 2 + 25, hb.y + hb.height / 2 + 15, { steps: 5 });
  await page.mouse.up();
  await expect(page.getByText("Unsaved changes")).toBeVisible();
  await page.getByRole("button", { name: "Save revision" }).click();
  await expect(page.getByRole("status").filter({ hasText: "Saved revision 3." })).toBeVisible();

  // --- history: three revisions with change counts
  const history = page.getByRole("list", { name: "Revisions" });
  await expect(history.getByRole("listitem")).toHaveCount(3);
  await expect(history.getByRole("listitem").filter({ hasText: "Revision 2" })).toContainText("1 added");
  await expect(history.getByRole("listitem").filter({ hasText: "Revision 2" })).toContainText("e2e: add a line");
  await expect(history.getByRole("listitem").filter({ hasText: "Revision 3" })).toContainText("1 geometry");
  await assertA11ySmoke(page, { nav: true });

  // --- table structure: draw a block region, make it a 2x2 table, merge the top row (revision 4)
  await page.getByLabel("New region level").selectOption("block");
  await page.getByRole("button", { name: "Draw region" }).click();
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.5);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.9, box.y + box.height * 0.75, { steps: 6 });
  await page.mouse.up();
  await expect(page.getByRole("heading", { name: /^Region new-2 \(block\)$/ })).toBeVisible();
  await expect(page.getByLabel("Table rows")).toHaveValue("2");
  await expect(page.getByLabel("Table columns")).toHaveValue("2");
  await page.getByRole("button", { name: "Create table from this region" }).click();
  await expect(page.getByRole("status").filter({ hasText: "Created table t0 (2 × 2) on region new-2" })).toBeVisible();
  const grid = page.getByRole("grid", { name: "Table t0" });
  await expect(grid.getByRole("gridcell")).toHaveCount(4);
  await grid.getByRole("gridcell", { name: /^Cell row 1, column 1:/ }).click();
  await grid.getByRole("gridcell", { name: /^Cell row 1, column 2:/ }).click({ modifiers: ["Shift"] });
  await expect(overlay.locator('polygon[data-table-selected="true"]')).toHaveCount(2);
  await page.getByRole("toolbar", { name: "Table t0 structure tools" }).getByRole("button", { name: "Merge cells" }).click();
  await expect(grid.getByRole("gridcell")).toHaveCount(3);
  await expect(grid.getByRole("gridcell", { name: /^Cell row 1, column 1 \(spans 1×2\)/ })).toBeVisible();

  // --- in-app navigation with unsaved edits asks first; Cancel stays on the editor
  await page.getByRole("navigation", { name: "Primary" }).getByRole("link", { name: "Documents" }).click();
  const leave = page.getByRole("alertdialog", { name: "Leave without saving?" });
  await expect(leave).toBeVisible();
  await leave.getByRole("button", { name: "Cancel" }).click();
  await expect(leave).toHaveCount(0);
  expect(new URL(page.url()).pathname).toBe(annotationPath);
  await expect(page.getByText("Unsaved changes")).toBeVisible();

  await expect(page.getByRole("list", { name: "Problems that block saving" })).toHaveCount(0);
  await page.getByLabel("Revision comment (optional)").fill("e2e: 2x2 table, merged header");
  await page.getByRole("button", { name: "Save revision" }).click();
  await expect(page.getByRole("status").filter({ hasText: "Saved revision 4." })).toBeVisible();
  await expect(history.getByRole("listitem")).toHaveCount(4);
  await expect(history.getByRole("listitem").filter({ hasText: "Revision 4" })).toContainText("tables changed");
  // the saved revision (read back from the real API) has the spanning cell
  const annId = annotationPath.split("/").pop()!;
  const saved = await page.request.get(`${state.apiURL}/api/v1/annotations/${annId}`, { headers: auth });
  expect(saved.status()).toBe(200);
  const savedContent = ((await saved.json()) as {
    data: { current_revision: number; content: { regions: { id: string; level: string; category: string | null }[]; tables: { id: string; region_id: string | null; n_rows: number; n_cols: number; cells: { row: number; col: number; row_span: number; col_span: number; region_id: string }[] }[] } };
  }).data;
  expect(savedContent.current_revision).toBe(4);
  const [savedTable] = savedContent.content.tables;
  expect(savedTable).toMatchObject({ id: "t0", region_id: "new-2", n_rows: 2, n_cols: 2 });
  expect(savedTable!.cells).toHaveLength(3);
  expect(savedTable!.cells.find((c) => c.row === 0 && c.col === 0)).toMatchObject({ row_span: 1, col_span: 2 });
  const cellIds = new Set(savedTable!.cells.map((c) => c.region_id));
  expect(savedContent.content.regions.filter((r) => cellIds.has(r.id)).every((r) => r.level === "block" && r.category === "table_cell")).toBe(true);
  await assertA11ySmoke(page, { nav: true });

  // --- with nothing unsaved, in-app navigation does not ask
  await goNav(page, "Documents", "Documents");
  await expect(page.getByRole("alertdialog")).toHaveCount(0);
  await page.goBack();
  await expect(workflow).toContainText("Revision 4");

  // --- submit; the operator cannot review
  await page.getByRole("button", { name: "Submit for review" }).click();
  await expect(page.getByRole("status").filter({ hasText: "Submitted for review." })).toBeVisible();
  await expect(workflow).toContainText("submitted");
  await expect(page.getByRole("button", { name: "Approve" })).toHaveCount(0);

  // --- a different actor (reviewer key) approves
  const p2 = await newIsolatedPage(browser);
  try {
    await signIn(p2, state.reviewerKey, "reviewer");
    await p2.goto(annotationPath);
    const wf2 = p2.getByRole("region", { name: "Review workflow" });
    await expect(wf2).toContainText("submitted");
    const approve = p2.getByRole("button", { name: "Approve" });
    await expect(approve).toBeEnabled();
    await expect(p2.getByText(/four-eyes rule/)).toHaveCount(0);
    await p2.getByLabel("Review comment (required to reject)").fill("looks right");
    await approve.click();
    await expect(p2.getByRole("status").filter({ hasText: "Approved." })).toBeVisible();
    await expect(wf2).toContainText("approved");
    await expect(wf2).toContainText("looks right");
    assertNoConsoleErrors(p2);
  } finally {
    await p2.context().close();
  }

  // --- admin exports the approved annotations; the archive is fail-closed (license UNVERIFIED)
  await signOut(page);
  await signIn(page, state.adminKey, "admin");
  await goNav(page, "Annotation", "Annotation");
  await page.getByLabel("Status").selectOption("approved");
  await expect(page.getByRole("link", { name: `Open annotation of ${annName} page 1` })).toBeVisible();
  const datasetId = `e2e-ann-${Date.now()}`;
  const exportForm = page.getByRole("form", { name: "Create export" });
  await exportForm.getByLabel("Dataset id").fill(datasetId);
  await exportForm.getByRole("button", { name: "Create export" }).click();
  const item = page.getByRole("listitem", { name: `Export ${datasetId} 0.1.0` });
  await expect(item).toBeVisible();
  await expect(item.getByText("succeeded", { exact: true })).toBeVisible({ timeout: 90_000 });
  await expect(item.getByRole("note", { name: "License status" })).toContainText(
    "License UNVERIFIED — this dataset cannot be used for training or evaluation until a human records the license/consent evidence in manifest.yaml",
  );
  await expect(item.getByText("valid", { exact: true })).toBeVisible();
  await expect(item).toContainText("1 page(s) from 1 document(s)");
  await assertA11ySmoke(page, { nav: true });

  const downloadPromise = page.waitForEvent("download");
  await item.getByRole("button", { name: `Download ${datasetId} 0.1.0` }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toBe(`${datasetId}-0.1.0.tar.gz`);
  const archive = readFileSync(await download.path());
  expect(archive.length).toBeGreaterThan(0);
  expect([archive[0], archive[1]]).toEqual([0x1f, 0x8b]); // gzip magic
  const tar = gunzipSync(archive).toString("latin1");
  expect(tar).toContain(`${datasetId}/manifest.yaml`);
  expect(tar).toContain("UNVERIFIED");
  expect(tar).toContain("E2E corrected text");
  expect(tar).toContain("t0-r0-c0-rs1-cs2"); // the merged header round-trips as the table-cell group convention
  expect(tar).toContain("t0-r1-c1-rs1-cs1");
  await expect(page.getByRole("status").filter({ hasText: `Downloaded ${datasetId}-0.1.0.tar.gz` })).toBeVisible();
});

test("9. evaluation: a readonly key sees the held-out reports of the active version and the single-version empty state", async ({ page }) => {
  const auth = { Authorization: `Bearer ${state.readonlyKey}` };
  // Ground truth from the real API (the harness copies only active versions, so each family has one).
  const fams = (await (await page.request.get(`${state.apiURL}/api/v1/models`, { headers: auth })).json()).data as {
    family: string;
    active_version: string | null;
  }[];
  const fam = fams.find((f) => f.family === "strataocr-detection-seg" && f.active_version) ?? fams.find((f) => f.active_version);
  expect(fam, "harness needs at least one active model").toBeTruthy();
  const family = fam!.family;
  const active = fam!.active_version!;
  const evRes = await page.request.get(
    `${state.apiURL}/api/v1/models/${encodeURIComponent(family)}/versions/${encodeURIComponent(active)}/evaluations`,
    { headers: auth },
  );
  expect(evRes.status()).toBe(200);
  const reports = (await evRes.json()).data as { dataset: { id: string; version: string; origin: string }; split: string }[];

  const compareCalls: string[] = [];
  page.on("request", (r) => {
    if (r.url().includes("/compare")) compareCalls.push(r.url());
  });
  await signIn(page, state.readonlyKey, "readonly");
  await goNav(page, "Evaluation", "Evaluation");
  await page.getByLabel("Model family").selectOption(family);
  await expect(page.getByLabel("Version A (baseline)")).toHaveValue(active);
  await expect(page.getByText(`Only one version of ${family} is registered: nothing to compare.`)).toBeVisible();
  await expect(page.getByLabel("Version B (candidate)")).toHaveCount(0);

  const section = page.getByRole("region", { name: `Held-out reports of ${active}` });
  if (reports.length === 0) {
    await expect(section.getByText("No held-out evaluation report has been written for this version.")).toBeVisible();
  } else {
    const table = section.getByRole("table", { name: `Held-out evaluation reports of ${family} @ ${active}` });
    await expect(table.locator("tbody tr")).toHaveCount(reports.length);
    for (const r of reports) {
      await expect(table.getByRole("rowheader", { name: `${r.dataset.id}@${r.dataset.version}`, exact: true })).toBeVisible();
    }
    if (reports.some((r) => r.dataset.origin === "synthetic")) {
      await expect(table.getByText("synthetic data").first()).toBeVisible();
      await expect(section.getByRole("note")).toContainText("say nothing about accuracy on real documents");
    }
  }
  // Validation metrics live in provenance: admin only.
  await expect(page.getByText(/Validation metrics \(stored in model provenance\) requires the/)).toBeVisible();
  expect(compareCalls, "no comparison request with a single version").toEqual([]);
  await assertA11ySmoke(page, { nav: true });
});

// ------------------------------------------------------------------ MFA (T-049 / T-056)
/** RFC 4648 base32 (no padding) -> bytes. */
function base32Decode(text: string): Buffer {
  const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
  let bits = "";
  for (const ch of text.replace(/[\s=]/g, "").toUpperCase()) {
    const v = alphabet.indexOf(ch);
    if (v < 0) throw new Error(`not base32: ${ch}`);
    bits += v.toString(2).padStart(5, "0");
  }
  const bytes: number[] = [];
  for (let i = 0; i + 8 <= bits.length; i += 8) bytes.push(parseInt(bits.slice(i, i + 8), 2));
  return Buffer.from(bytes);
}

/** RFC 6238 TOTP (SHA-1, 6 digits, 30 s) at `offsetSteps` from now: an independent implementation of the server's. */
function totp(secretB32: string, offsetSteps = 0): string {
  const counter = Math.floor(Date.now() / 1000 / 30) + offsetSteps;
  const msg = Buffer.alloc(8);
  msg.writeBigUInt64BE(BigInt(counter));
  const mac = createHmac("sha1", base32Decode(secretB32)).update(msg).digest();
  const off = mac[mac.length - 1] & 0x0f;
  const code = (mac.readUInt32BE(off) & 0x7fffffff) % 1_000_000;
  return code.toString().padStart(6, "0");
}

test("10. MFA: policy forces enrollment at sign-in, TOTP and recovery-code sign-in, admin reset, audit trail", async ({ page, browser }) => {
  const admin = { Authorization: `Bearer ${state.adminKey}` };
  const username = `e2e-mfa-${Date.now()}`;
  const created = await page.request.post(`${state.apiURL}/api/v1/admin/users`, { headers: admin, data: { username, role: "operator" } });
  expect(created.status()).toBe(201);
  const password = ((await created.json()) as { data: { password: string; id: string } }).data.password;

  // --- the admin requires MFA for everyone (Users card policy form)
  await signInWithPassword(page, state.adminUser, state.adminPassword, "admin");
  await goNav(page, "Settings", "Settings");
  const policy = page.getByRole("form", { name: "Two-factor policy" });
  await policy.getByRole("combobox").selectOption("all");
  await policy.getByRole("button", { name: "Save policy" }).click();
  await expect(page.getByText("Two-factor authentication is now required for: Everyone.")).toBeVisible();

  const p2 = await newIsolatedPage(browser);
  try {
    // --- the user signs in with the password and is sent to enrollment (no session yet)
    await p2.goto("/signin");
    await p2.getByLabel("Username", { exact: true }).fill(username);
    await p2.getByLabel("Password", { exact: true }).fill(password);
    await p2.getByRole("button", { name: "Sign in" }).click();
    await p2.getByRole("button", { name: "Begin setup" }).click();
    const confirm = p2.getByRole("form", { name: "Confirm authenticator" });
    await expect(confirm).toBeVisible();
    expect((await p2.context().cookies()).find((c) => c.name === "strataocr_session"), "no session before MFA").toBeUndefined();
    const secret = (await confirm.locator("code").first().innerText()).replace(/\s+/g, "");
    expect(secret).toMatch(/^[A-Z2-7]{32}$/);
    await confirm.getByLabel("6-digit code from the app").fill(totp(secret));
    await confirm.getByRole("button", { name: "Verify and turn on" }).click();

    // --- recovery codes are shown once and gate entry into Studio
    const codes = p2.getByRole("list", { name: "Recovery codes" });
    await expect(codes.getByRole("listitem")).toHaveCount(10);
    const recovery = (await codes.getByRole("listitem").allInnerTexts()).map((t) => t.trim());
    const enter = p2.getByRole("button", { name: "Continue to Studio" });
    await expect(enter).toBeDisabled();
    await p2.getByLabel("I have saved these codes").check();
    await enter.click();
    await expect(p2.getByText("role: operator")).toBeVisible();
    await expect(p2.getByText("via: password session")).toBeVisible();
    await signOut(p2);

    // --- next sign-in: password, then a fresh authenticator code (the enrollment step's code is a replay)
    allowConsole(p2, /status of 401 \(Unauthorized\) @ \S+\/api\/v1\/auth\/mfa\/verify$/);
    await p2.getByLabel("Username", { exact: true }).fill(username);
    await p2.getByLabel("Password", { exact: true }).fill(password);
    await p2.getByRole("button", { name: "Sign in" }).click();
    await expect(p2.getByText("Your password was accepted. Enter a code to finish signing in.")).toBeVisible();
    await p2.getByLabel("Authentication code").fill(totp(secret));
    await p2.getByRole("button", { name: "Verify" }).click();
    await expect(p2.getByText("invalid authentication code")).toBeVisible();
    await p2.getByLabel("Authentication code").fill(totp(secret, 1));
    await p2.getByRole("button", { name: "Verify" }).click();
    await expect(p2.getByText("role: operator")).toBeVisible();
    await signOut(p2);

    // --- a recovery code works once
    await p2.getByLabel("Username", { exact: true }).fill(username);
    await p2.getByLabel("Password", { exact: true }).fill(password);
    await p2.getByRole("button", { name: "Sign in" }).click();
    await p2.getByRole("button", { name: "Use a recovery code" }).click();
    await p2.getByLabel("Recovery code").fill(recovery[0]);
    await p2.getByRole("button", { name: "Verify" }).click();
    await expect(p2.getByText("role: operator")).toBeVisible();
    assertNoConsoleErrors(p2);
  } finally {
    await p2.context().close();
  }

  // --- the admin resets the user's MFA from the Users card
  await page.reload();
  await expect(page.getByText("via: password session")).toBeVisible();
  const row = page.getByRole("row").filter({ hasText: username });
  await expect(row.getByText("enabled", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: `Reset MFA for ${username}` }).click();
  const dialog = page.getByRole("alertdialog", { name: "Reset two-factor authentication?" });
  await dialog.getByRole("button", { name: "Reset MFA" }).click();
  await expect(dialog).toHaveCount(0);
  await expect(row.getByText("not enabled")).toBeAttached();

  // The server agrees: under the "all" policy the user must enroll again at the next sign-in.
  const relogin = await page.request.post(`${state.apiURL}/api/v1/auth/login`, { data: { username, password } });
  expect(((await relogin.json()) as { data: { next: string } }).data.next).toBe("mfa_enroll");

  // --- audit trail
  await goNav(page, "Audit log", "Audit log");
  const table = page.getByRole("table", { name: "Audit events" });
  await page.getByLabel("Action").selectOption("auth");
  await page.getByRole("button", { name: "Apply filters" }).click();
  for (const action of ["auth.mfa_enroll", "auth.mfa_recovery_used", "auth.mfa_verify_failed"]) {
    await expect(table.getByRole("row").filter({ hasText: action }).first()).toBeVisible();
  }
  await page.getByLabel("Action").selectOption("user");
  await page.getByRole("button", { name: "Apply filters" }).click();
  await expect(table.getByRole("row").filter({ hasText: "user.mfa_reset" }).first()).toBeVisible();

  // --- restore the workspace default so later runs and journeys sign in with a password only (API keys are not
  // subject to MFA)
  const restore = await page.request.put(`${state.apiURL}/api/v1/admin/security/mfa-policy`, {
    headers: admin,
    data: { require_mfa_for: "none" },
  });
  expect(restore.status()).toBe(200);
});
