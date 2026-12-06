import { describe, expect, it } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { AuthProvider } from "../lib/auth";
import { AppRoutes } from "../App";
import { envelope, errorEnvelope, mockFetch, type MockRoute } from "./fetchMock";

const SIGNED_OUT: MockRoute = { path: "/auth/session", status: 401, body: errorEnvelope("unauthorized", "missing API key") };
const READY: MockRoute = {
  path: "/health/ready",
  body: envelope({
    status: "ready",
    models: { "strataocr-recognition-ctc": { version: "0.1.0+rc-test", status: "candidate" } },
    workers: 1,
    queue_depth: 0,
    max_queue: 16,
  }),
};

function renderAt(path: string, routes: MockRoute[]) {
  return render(
    <AuthProvider fetchImpl={mockFetch(routes) as typeof fetch}>
      <MemoryRouter initialEntries={[path]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <AppRoutes />
      </MemoryRouter>
    </AuthProvider>,
  );
}

describe("landing page", () => {
  it("is shown to signed-out visitors at / with one h1, landmarks and the live model status", async () => {
    renderAt("/", [SIGNED_OUT, READY]);
    expect(await screen.findByRole("heading", { level: 1, name: /Read every layer of the page/ })).toBeInTheDocument();
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
    expect(screen.getAllByRole("main")).toHaveLength(1);
    expect(screen.getByRole("navigation", { name: "Sections" })).toBeInTheDocument();

    const live = screen.getByRole("region", { name: "This server, right now" });
    expect(await within(live).findByText("strataocr-recognition-ctc")).toBeInTheDocument();
    expect(within(live).getByText("candidate")).toBeInTheDocument();
    expect(within(live).getByRole("status")).toHaveTextContent("ready");
  });

  it("reports a missing model instead of pretending the server is ready", async () => {
    renderAt("/", [SIGNED_OUT, { path: "/health/ready", status: 503, body: errorEnvelope("model_unavailable", "no active model") }]);
    const live = await screen.findByRole("region", { name: "This server, right now" });
    expect(await within(live).findByText(/No model is active on this server/)).toBeInTheDocument();
    expect(within(live).getByRole("status")).toHaveTextContent("no active model");
  });

  it("makes no quality or language-support claim", async () => {
    renderAt("/", [SIGNED_OUT, READY]);
    await screen.findByRole("heading", { level: 1 });
    const main = screen.getByRole("main");
    expect(main).toHaveTextContent("no language is marked as supported");
    expect(main.textContent ?? "").not.toMatch(/\d+(\.\d+)?\s*% (accura|precis)/i);
  });

  it("leads to sign-in, and back", async () => {
    renderAt("/", [SIGNED_OUT, READY]);
    await userEvent.click(await screen.findByRole("link", { name: "Sign in" }));
    expect(await screen.findByRole("heading", { name: "Sign in to StrataOCR Studio" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("link", { name: /About StrataOCR/ }));
    expect(await screen.findByRole("heading", { level: 1, name: /Read every layer of the page/ })).toBeInTheDocument();
  });

  it("switches developer examples with the tab list", async () => {
    renderAt("/", [SIGNED_OUT, READY]);
    const tabs = await screen.findByRole("tablist", { name: "Ways to call StrataOCR" });
    expect(screen.getByRole("tabpanel")).toHaveTextContent("strataocr ocr image page.png");
    await userEvent.click(within(tabs).getByRole("tab", { name: "Python" }));
    expect(within(tabs).getByRole("tab", { name: "Python" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tabpanel")).toHaveTextContent("client.ocr_image");
  });

  it("deep links still ask a signed-out visitor to sign in", async () => {
    renderAt("/documents", [SIGNED_OUT, READY]);
    expect(await screen.findByRole("heading", { name: "Sign in to StrataOCR Studio" })).toBeInTheDocument();
  });
});
