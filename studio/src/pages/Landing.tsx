import { useEffect, useId, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { ApiError } from "../api/client";
import type { HealthReady } from "../api/types";
import { useAuth } from "../lib/auth";
import "./landing.css";

/** Signed-out front page of Studio. Product claims here must stay true: nothing on this page states a quality
 *  number or calls a language "supported" (those come only from evaluation reports; see Evaluation after sign-in).
 *  The only live data is the anonymous `/health/ready` probe. */

// ------------------------------------------------------------------ the page, as four layers
const LAYERS = [{ key: "page" }, { key: "lines" }, { key: "layout" }, { key: "order" }] as const;

/** Rows of "text" on the miniature page: [x, y, width]. */
const TEXT_ROWS: [number, number, number][] = [
  ...[0, 1, 2, 3, 4].map((i): [number, number, number] => [24, 58 + i * 11, i === 4 ? 150 : 212]),
  ...[0, 1, 2, 3, 4, 5].map((i): [number, number, number] => [134, 126 + i * 11, i === 5 ? 60 : 102]),
];
const TABLE = { x: 24, y: 212, w: 212, h: 72, rows: 4, cols: 3 };

function PageSheet() {
  return (
    <svg viewBox="0 0 260 340" aria-hidden="true">
      <rect x="24" y="28" width="150" height="12" rx="2" fill="#17150f" />
      {TEXT_ROWS.map(([x, y, w]) => (
        <rect key={`${x}-${y}`} x={x} y={y} width={w} height="4" rx="1" fill="#a39b88" />
      ))}
      <rect x="24" y="124" width="96" height="66" rx="2" fill="#e6dcc4" />
      <path d="M24 176 l28 -26 l22 18 l16 -12 l30 24 v10 h-96z" fill="#cbb98f" />
      <g stroke="#a39b88" strokeWidth="1" fill="none">
        <rect x={TABLE.x} y={TABLE.y} width={TABLE.w} height={TABLE.h} />
        {[1, 2, 3].map((r) => (
          <path key={r} d={`M${TABLE.x} ${TABLE.y + r * 18} h${TABLE.w}`} />
        ))}
        {[1, 2].map((c) => (
          <path key={c} d={`M${TABLE.x + c * 71} ${TABLE.y} v${TABLE.h}`} />
        ))}
      </g>
      <rect x="122" y="308" width="16" height="5" rx="1" fill="#a39b88" />
    </svg>
  );
}

function LinesSheet() {
  return (
    <svg viewBox="0 0 260 340" aria-hidden="true">
      <g fill="rgba(176,74,42,0.14)" stroke="#b04a2a" strokeWidth="1.4">
        <rect x="21" y="25" width="156" height="18" />
        {TEXT_ROWS.map(([x, y, w]) => (
          <rect key={`${x}-${y}`} x={x - 3} y={y - 3} width={w + 6} height="10" />
        ))}
        {[0, 1, 2, 3].map((r) =>
          [0, 1, 2].map((c) => <rect key={`${r}-${c}`} x={TABLE.x + c * 71 + 6} y={TABLE.y + r * 18 + 5} width="46" height="8" />),
        )}
        <rect x="119" y="305" width="22" height="11" />
      </g>
    </svg>
  );
}

function LayoutSheet() {
  const label = { fontFamily: "ui-monospace, Menlo, monospace", fontSize: 9, fill: "#17150f" } as const;
  return (
    <svg viewBox="0 0 260 340" aria-hidden="true">
      <g strokeWidth="1.6">
        <rect x="18" y="22" width="162" height="24" rx="3" fill="rgba(194,132,36,0.34)" stroke="#c28424" />
        <rect x="18" y="52" width="224" height="62" rx="3" fill="rgba(61,83,97,0.22)" stroke="#3d5361" />
        <rect x="18" y="120" width="108" height="76" rx="3" fill="rgba(220,184,119,0.5)" stroke="#b8924a" />
        <rect x="130" y="120" width="112" height="76" rx="3" fill="rgba(61,83,97,0.22)" stroke="#3d5361" />
        <rect x="18" y="206" width="224" height="84" rx="3" fill="rgba(176,74,42,0.22)" stroke="#b04a2a" />
        <rect x="114" y="301" width="32" height="18" rx="3" fill="rgba(194,132,36,0.34)" stroke="#c28424" />
      </g>
      <text x="24" y="38" {...label}>title</text>
      <text x="24" y="66" {...label}>paragraph</text>
      <text x="24" y="134" {...label}>figure</text>
      <text x="136" y="134" {...label}>paragraph</text>
      <text x="24" y="220" {...label}>table</text>
    </svg>
  );
}

function OrderSheet() {
  const stops: [number, number][] = [
    [99, 34],
    [130, 83],
    [72, 158],
    [186, 158],
    [130, 248],
    [130, 310],
  ];
  return (
    <svg viewBox="0 0 260 340" aria-hidden="true">
      <path d={`M${stops.map((s) => s.join(" ")).join(" L")}`} fill="none" stroke="#3d5361" strokeWidth="2" strokeDasharray="5 5" />
      {stops.map(([x, y], i) => (
        <g key={i}>
          <circle cx={x} cy={y} r="11" fill="#3d5361" />
          <text x={x} y={y + 4} textAnchor="middle" fontFamily="ui-monospace, Menlo, monospace" fontSize="11" fontWeight="600" fill="#f5f1e8">
            {i + 1}
          </text>
        </g>
      ))}
    </svg>
  );
}

const SHEETS = [<PageSheet key="p" />, <LinesSheet key="l" />, <LayoutSheet key="y" />, <OrderSheet key="o" />];

function StrataStack() {
  const [open, setOpen] = useState(false);
  useEffect(() => {
    const id = window.requestAnimationFrame(() => setOpen(true));
    return () => window.cancelAnimationFrame(id);
  }, []);
  return (
    <div className="lp-stage" data-open={open} role="img" aria-label="A scanned page separated into four layers: page image, text lines, layout regions and reading order.">
      <div className="lp-iso">
        {LAYERS.map((layer, i) => (
          <div key={layer.key} className={`lp-sheet ${i === 0 ? "lp-sheet-page" : "lp-sheet-glass"}`} style={{ ["--i" as string]: i }}>
            {SHEETS[i]}
            {i === 0 ? <i className="lp-scan" aria-hidden="true" /> : null}
          </div>
        ))}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ motion helpers
/** True when the visitor asked for reduced motion (or the environment cannot say). Auto-playing demos stay still. */
function prefersReducedMotion(): boolean {
  return typeof window.matchMedia !== "function" || window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/** Marks `[data-reveal]` descendants with `data-in` as they scroll into view. The hidden start state exists only
 *  once `data-anim="on"` is set here, so without IntersectionObserver (or without JS) everything is simply visible. */
function useScrollReveal() {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const root = ref.current;
    if (!root || typeof IntersectionObserver !== "function") return;
    root.dataset.anim = "on";
    const io = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          if (!e.isIntersecting) continue;
          (e.target as HTMLElement).dataset.in = "true";
          io.unobserve(e.target);
        }
      },
      { rootMargin: "0px 0px -8% 0px", threshold: 0.08 },
    );
    root.querySelectorAll("[data-reveal]").forEach((el) => io.observe(el));
    return () => {
      io.disconnect();
      delete root.dataset.anim;
    };
  }, []);
  return ref;
}

/** Stagger helper for `data-reveal` children. */
const delay = (i: number) => ({ ["--d" as string]: `${i * 80}ms` });

// ------------------------------------------------------------------ how it works: the pipeline, one stage at a time
const STEP_MS = 4200;

function PipelineDemo() {
  const [step, setStep] = useState(0);
  const [auto, setAuto] = useState(false);
  const [held, setHeld] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  // Auto-advance only while the section is on screen, and never for visitors who prefer reduced motion.
  useEffect(() => {
    const el = ref.current;
    if (!el || prefersReducedMotion() || typeof IntersectionObserver !== "function") return;
    const io = new IntersectionObserver(([e]) => setAuto(Boolean(e?.isIntersecting)), { threshold: 0.35 });
    io.observe(el);
    return () => io.disconnect();
  }, []);
  const playing = auto && !held;
  useEffect(() => {
    if (!playing) return;
    const id = window.setTimeout(() => setStep((s) => (s + 1) % STEPS.length), STEP_MS);
    return () => window.clearTimeout(id);
  }, [playing, step]);

  const current = STEPS[step];
  return (
    <div
      ref={ref}
      className="lp-pipe"
      data-playing={playing}
      onMouseEnter={() => setHeld(true)}
      onMouseLeave={() => setHeld(false)}
      onFocus={() => setHeld(true)}
      onBlur={() => setHeld(false)}
    >
      <ol className="lp-steps">
        {STEPS.map((s, i) => (
          <li key={s.name} style={{ ["--c" as string]: s.color }} data-active={i === step}>
            <button type="button" aria-current={i === step ? "step" : undefined} onClick={() => setStep(i)}>
              <span className="lp-band-n" aria-hidden="true">
                0{i + 1}
              </span>
              <span>
                <strong>{s.name}</strong>
                <span>{s.text}</span>
              </span>
            </button>
            <i className="lp-step-bar" aria-hidden="true" key={i === step ? `on-${step}` : "off"} />
          </li>
        ))}
      </ol>
      <div className="lp-preview" data-step={step}>
        <div className="lp-preview-page" aria-hidden="true">
          <div className="lp-pl lp-pl-page">
            <PageSheet />
          </div>
          <div className="lp-pl lp-pl-lines">
            <LinesSheet />
          </div>
          <div className="lp-pl lp-pl-layout">
            <LayoutSheet />
          </div>
          <div className="lp-pl lp-pl-order">
            <OrderSheet />
          </div>
          <i className="lp-scan" />
        </div>
        <div className="lp-preview-out">
          <p className="lp-eyebrow">
            Output of stage 0{step + 1} · {current?.name}
          </p>
          <code key={step}>{current?.sample}</code>
        </div>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ developer snippets (commands from README / docs/api)
const C = ({ children }: { children: ReactNode }) => <span className="c">{children}</span>;

const SNIPPETS: { id: string; label: string; body: ReactNode }[] = [
  {
    id: "cli",
    label: "CLI",
    body: (
      <>
        <C># one page, structured JSON</C>
        {"\n"}strataocr ocr image page.png -o result.json{"\n\n"}
        <C># the same page as ALTO XML, slower and more careful</C>
        {"\n"}strataocr ocr image page.tiff --format alto \{"\n"}
        {"    "}--profile accurate -o page.alto.xml{"\n\n"}
        <C># a whole PDF</C>
        {"\n"}strataocr ocr pdf doc.pdf --output-dir results/
      </>
    ),
  },
  {
    id: "rest",
    label: "REST",
    body: (
      <>
        API=http://127.0.0.1:8765/api/v1{"\n\n"}
        <C># upload, then start a job</C>
        {"\n"}curl -H "Authorization: Bearer $KEY" \{"\n"}
        {"     "}-F file=@page.png $API/documents{"\n"}
        curl -H "Authorization: Bearer $KEY" \{"\n"}
        {"     "}-H "Idempotency-Key: $(uuidgen)" \{"\n"}
        {"     "}-H "Content-Type: application/json" \{"\n"}
        {"     "}-d '{"{"}"document_id":"…"{"}"}' $API/ocr/jobs{"\n\n"}
        <C># read the result, or export it</C>
        {"\n"}curl -H "Authorization: Bearer $KEY" $API/ocr/jobs/$JOB/result{"\n"}
        curl -H "Authorization: Bearer $KEY" \{"\n"}
        {"     "}"$API/documents/$DOC/export?format=md" -o page.md
      </>
    ),
  },
  {
    id: "python",
    label: "Python",
    body: (
      <>
        from strataocr.sdk import StrataOCRClient{"\n\n"}
        with StrataOCRClient("http://127.0.0.1:8765", api_key=KEY) as client:{"\n"}
        {"    "}
        <C># upload + job + wait + result</C>
        {"\n    "}result = client.ocr_image("page.png"){"\n"}
        {"    "}print(result.text){"\n\n"}
        {"    "}doc = client.upload_document("scan.pdf"){"\n"}
        {"    "}job = client.create_job(doc.id, profile="balanced"){"\n"}
        {"    "}job = client.wait_for_job(job.id, timeout=600)
      </>
    ),
  },
];

function CodeTabs() {
  const [tab, setTab] = useState(0);
  const base = useId();
  function onKey(e: KeyboardEvent<HTMLDivElement>) {
    const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!step) return;
    e.preventDefault();
    const next = (tab + step + SNIPPETS.length) % SNIPPETS.length;
    setTab(next);
    document.getElementById(`${base}-tab-${next}`)?.focus();
  }
  return (
    <div className="lp-code">
      <div className="lp-tabs" role="tablist" aria-label="Ways to call StrataOCR" onKeyDown={onKey}>
        {SNIPPETS.map((s, i) => (
          <button
            key={s.id}
            id={`${base}-tab-${i}`}
            type="button"
            role="tab"
            aria-selected={tab === i}
            aria-controls={`${base}-panel`}
            tabIndex={tab === i ? 0 : -1}
            onClick={() => setTab(i)}
          >
            {s.label}
          </button>
        ))}
      </div>
      <div id={`${base}-panel`} role="tabpanel" aria-labelledby={`${base}-tab-${tab}`}>
        <pre tabIndex={0}>
          <code>{SNIPPETS[tab]?.body}</code>
        </pre>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ live server status (anonymous /health/ready)
type Live = { state: "loading" } | { state: "ready"; data: HealthReady } | { state: "no_model" } | { state: "down" };

const LIVE_LABEL: Record<Live["state"], string> = {
  loading: "checking…",
  ready: "ready",
  no_model: "no active model",
  down: "API not reachable",
};

function LiveStatus() {
  const { client } = useAuth();
  const [live, setLive] = useState<Live>({ state: "loading" });
  useEffect(() => {
    const ctl = new AbortController();
    client
      .healthReady(ctl.signal)
      .then((data) => setLive({ state: "ready", data }))
      .catch((err: unknown) => {
        if (ctl.signal.aborted) return;
        setLive({ state: err instanceof ApiError && err.code === "model_unavailable" ? "no_model" : "down" });
      });
    return () => ctl.abort();
  }, [client]);

  // Each active model is drawn as one stratum of the stack that serves this page.
  const models = live.state === "ready" ? Object.entries(live.data.models) : [];
  return (
    <section className="lp-live" aria-labelledby="lp-live-title" data-state={live.state}>
      <header>
        <span className="lp-live-keys" aria-hidden="true">
          <i />
          <i />
          <i />
        </span>
        <h3 id="lp-live-title">This server, right now</h3>
        <span className="lp-live-state" data-state={live.state} role="status">
          <i aria-hidden="true" />
          {LIVE_LABEL[live.state]}
        </span>
      </header>
      <div className="lp-live-body">
        <p className="lp-live-cmd" aria-hidden="true">
          <span>$</span> <b>curl -s /api/v1/health/ready</b>
        </p>
        {live.state === "ready" ? (
          <>
            <ul className="lp-live-strata" aria-label="Active models">
              {models.map(([family, m], i) => (
                <li key={family} style={{ ["--n" as string]: i }}>
                  <b>{family}</b>
                  <span>{m.version}</span>
                  <em>{m.status}</em>
                </li>
              ))}
            </ul>
            <dl className="lp-live-stats" style={{ ["--n" as string]: models.length }}>
              <div>
                <dt>models active</dt>
                <dd>{models.length}</dd>
              </div>
              <div>
                <dt>workers</dt>
                <dd>{live.data.workers}</dd>
              </div>
              <div>
                <dt>queue</dt>
                <dd>
                  {live.data.queue_depth}
                  <small> / {live.data.max_queue}</small>
                </dd>
              </div>
            </dl>
            <p className="lp-live-note" style={{ ["--n" as string]: models.length + 1 }}>
              Read live from this server, not written into the page. A model is called <strong>stable</strong> only after an explicit
              promotion.
            </p>
          </>
        ) : live.state === "no_model" ? (
          <p className="lp-live-note">
            No model is active on this server. OCR requests return <code>model_unavailable</code> until one is trained and activated. They
            never return made-up text.
          </p>
        ) : live.state === "down" ? (
          <p className="lp-live-note">
            The API did not answer. Start it with <code>strataocr serve</code> and reload this page.
          </p>
        ) : (
          <p className="lp-live-note">Asking the API which models are active…</p>
        )}
      </div>
    </section>
  );
}

// ------------------------------------------------------------------ content
const STEPS = [
  {
    name: "Detect",
    color: "var(--clay)",
    text: "A segmentation network finds every text line and returns a polygon in original-page pixels, even on skewed scans.",
    sample: `"polygon": [[412, 96], [1180, 96],\n            [1180, 141], [412, 141]]`,
  },
  {
    name: "Lay out",
    color: "var(--ochre)",
    text: "A layout network labels regions (title, paragraph, table, figure, page number) so the page keeps its structure.",
    sample: `"category": "table"`,
  },
  {
    name: "Recognise",
    color: "var(--slate)",
    text: "The recogniser reads each line as Unicode text with a per-word score. Text is NFC, and metrics are grapheme-aware for Indic scripts.",
    sample: `"text": "…", "confidence": 0.91,\n"calibrated_confidence": null`,
  },
  {
    name: "Assemble",
    color: "var(--sand)",
    text: "Lines are put in reading order, tables become rows and cells, and the result is exported in the format your next tool expects.",
    sample: `json  txt  md  csv  html\nalto  hocr  pdf`,
  },
];

const LANGS: [string, string][] = [
  ["English", "en"],
  ["हिन्दी", "hi"],
  ["मराठी", "mr"],
  ["ગુજરાતી", "gu"],
  ["বাংলা", "bn"],
  ["தமிழ்", "ta"],
  ["తెలుగు", "te"],
  ["ಕನ್ನಡ", "kn"],
  ["മലയാളം", "ml"],
  ["ਪੰਜਾਬੀ", "pa"],
];

/** The full production guide, built from `docs/guide/setup-guide.html` by `npm run guide:pdf`. */
export const GUIDE_PDF = "/strataocr-setup-guide.pdf";

export function Mark() {
  return (
    <svg width="26" height="26" viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" rx="7" fill="#17150f" />
      <path d="M7 10.5h18" stroke="#dcb877" strokeWidth="3" strokeLinecap="round" />
      <path d="M7 16h13" stroke="#c28424" strokeWidth="3" strokeLinecap="round" />
      <path d="M7 21.5h18" stroke="#b04a2a" strokeWidth="3" strokeLinecap="round" />
    </svg>
  );
}

export const Arrow = () => (
  <svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden="true">
    <path d="M2 7h10M8 3l4 4-4 4" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

function ScriptMarquee() {
  const row = (
    <ul>
      {LANGS.map(([name, code]) => (
        <li key={code} lang={code}>
          {name}
        </li>
      ))}
    </ul>
  );
  // Decorative: the same ten languages are listed, with their codes, in the Status section.
  return (
    <div className="lp-marquee" aria-hidden="true">
      <div className="lp-marquee-track">
        {row}
        {row}
      </div>
    </div>
  );
}

export function Landing() {
  const revealRef = useScrollReveal();
  const [scrolled, setScrolled] = useState(false);
  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 8);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  return (
    <div className="lp" ref={revealRef}>
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:rounded focus:bg-white focus:px-3 focus:py-2 focus:shadow">
        Skip to main content
      </a>
      <header className="lp-nav" data-scrolled={scrolled}>
        <div className="lp-wrap lp-nav-row">
          <a href="#top" className="lp-brand">
            <Mark />
            StrataOCR
          </a>
          <nav aria-label="Sections" className="lp-nav-links">
            <a href="#how">How it works</a>
            <a href="#features">Why it's different</a>
            <a href="#developers">Developers</a>
            <a href="#status">Status</a>
            <Link to="/help">Help</Link>
          </nav>
          <Link to="/help" className="lp-btn lp-btn-ink lp-btn-sm">
            Set it up <Arrow />
          </Link>
        </div>
      </header>

      <main id="main">
        <div className="lp-wrap" id="top">
          <section className="lp-hero" aria-labelledby="lp-title">
            <div>
              <p className="lp-pill lp-eyebrow lp-rise" style={delay(0)}>
                <i className="lp-dot" aria-hidden="true" />
                Open source · self-hosted OCR · research build
              </p>
              <h1 id="lp-title" className="lp-h1 lp-rise" style={delay(1)}>
                Read every layer of the page. <em>On your own machine.</em>
              </h1>
              <p className="lp-lead lp-rise" style={delay(2)}>
                StrataOCR turns scans and PDFs into text, layout and tables with models that are built and trained from scratch in this
                repository. No cloud OCR, no borrowed weights, and no network calls while it runs.
              </p>
              <div className="lp-cta lp-rise" style={delay(3)}>
                <Link to="/help" className="lp-btn lp-btn-ink">
                  Set it up on your server <Arrow />
                </Link>
                <a href="#how" className="lp-btn lp-btn-line">
                  See how it works
                </a>
              </div>
            </div>
            <StrataStack />
          </section>
        </div>

        <section className="lp-facts" aria-label="StrataOCR at a glance">
          <dl className="lp-wrap">
            <div data-reveal style={delay(0)}>
              <dt>0</dt>
              <dd>external OCR engines or pretrained weights in the default path</dd>
            </div>
            <div data-reveal style={delay(1)}>
              <dt>0</dt>
              <dd>network calls at runtime. No telemetry, no hosted dependency</dd>
            </div>
            <div data-reveal style={delay(2)}>
              <dt>10</dt>
              <dd>languages measured on real scanned books, English and nine Indic</dd>
            </div>
            <div data-reveal style={delay(3)}>
              <dt>8</dt>
              <dd>export formats, from plain text to ALTO, hOCR and searchable PDF</dd>
            </div>
          </dl>
        </section>

        <ScriptMarquee />

        <section className="lp-section lp-wrap" id="how" aria-labelledby="lp-how">
          <div className="lp-head" data-reveal>
            <p className="lp-eyebrow">How it works</p>
            <h2 id="lp-how" className="lp-h2">
              One page in. Four layers out.
            </h2>
            <p className="lp-lead">
              Each stage is its own model or step with its own output, so you can see where a result came from and correct the layer that
              was wrong.
            </p>
          </div>
          <div data-reveal>
            <PipelineDemo />
          </div>
        </section>

        <section className="lp-section lp-wrap" id="features" aria-labelledby="lp-features" style={{ paddingTop: 0 }}>
          <div className="lp-head" data-reveal>
            <p className="lp-eyebrow">Why it's different</p>
            <h2 id="lp-features" className="lp-h2">
              Built for people who have to answer for the output.
            </h2>
          </div>
          <div className="lp-grid">
            <article className="lp-card lp-s4" data-reveal style={delay(0)}>
              <div className="lp-card-split">
                <div className="flex flex-col gap-2.5">
                  <h3>Every weight has a paper trail.</h3>
                  <p>
                    Models start from random initialisation and ship with a provenance record: the data they saw, the configuration, and
                    checksums. Weights are loaded only after their SHA-256 matches that record.
                  </p>
                </div>
                <dl className="lp-kv">
                  <div>
                    <dt>initialisation</dt>
                    <dd>random</dd>
                  </div>
                  <div>
                    <dt>external weights</dt>
                    <dd>none</dd>
                  </div>
                  <div>
                    <dt>format</dt>
                    <dd>safetensors</dd>
                  </div>
                  <div>
                    <dt>sha-256</dt>
                    <dd>checked on load</dd>
                  </div>
                  <div>
                    <dt>training data</dt>
                    <dd>licence-validated</dd>
                  </div>
                </dl>
              </div>
            </article>
            <article className="lp-card lp-s2" data-reveal style={delay(1)}>
              <h3>It says "I can't" instead of guessing.</h3>
              <p>With no active model, a request fails with a clear error. It never returns invented text.</p>
              <pre className="lp-snippet">
                {`{ "error": {\n    "code": `}
                <b>"model_unavailable"</b>
                {`\n} }`}
              </pre>
            </article>
            <article className="lp-card lp-s2" data-reveal style={delay(2)}>
              <h3>Confidence you can act on.</h3>
              <p>
                Raw scores are always kept. A calibrated confidence appears only when a calibration report matches the exact models and
                settings in use. Otherwise it is <code className="font-mono text-[13px]">null</code>, never a stale number.
              </p>
            </article>
            <article className="lp-card lp-s2" data-reveal style={delay(0)}>
              <h3>Works with the cable unplugged.</h3>
              <p>
                Install from an offline bundle, verify signed model bundles, and run in a container as a non-root user with read-only
                models. Documents never leave the machine.
              </p>
            </article>
            <article className="lp-card lp-s2" data-reveal style={delay(1)}>
              <h3>A review desk, not just an API.</h3>
              <p>
                Studio overlays every detected line on the page image, shows tables and fields, and lets reviewers correct, approve and
                export annotations.
              </p>
            </article>
            <article className="lp-card lp-s3" data-reveal style={delay(2)}>
              <h3>Access control that holds up to an audit.</h3>
              <p>Four roles, password sessions with optional two-factor sign-in, API keys stored only as hashes, and a log of who did what.</p>
              <ul className="lp-tags" aria-label="Security features">
                <li>roles</li>
                <li>two-factor</li>
                <li>hashed API keys</li>
                <li>CSRF protection</li>
                <li>audit log</li>
              </ul>
            </article>
            <article className="lp-card lp-s3" data-reveal style={delay(0)}>
              <h3>Three speeds, one result format.</h3>
              <p>
                Choose a profile per job. All three return the same schema, with polygons in original-page pixels, so you can switch without
                changing your code.
              </p>
              <ul className="lp-tags" aria-label="Pipeline profiles">
                <li>fast</li>
                <li>balanced</li>
                <li>accurate</li>
              </ul>
            </article>
          </div>
        </section>

        <section className="lp-section lp-dark" id="developers" aria-labelledby="lp-dev">
          <div className="lp-glow" aria-hidden="true" />
          <div className="lp-wrap lp-dev">
            <div data-reveal>
              <p className="lp-eyebrow">Developers</p>
              <h2 id="lp-dev" className="lp-h2 mt-4">
                A command, an endpoint, or three lines of Python.
              </h2>
              <p className="lp-lead mt-5">The same pipeline sits behind all three, and the REST API is described by a committed OpenAPI document.</p>
              <ul>
                <li>Jobs are asynchronous, idempotent and retryable, and a job can finish as partial when single pages fail.</li>
                <li>Uploads are content-sniffed and size-limited. Client file names and paths are never trusted.</li>
                <li>Results carry the model versions and profile that produced them.</li>
              </ul>
            </div>
            <div data-reveal style={delay(2)} className="min-w-0">
              <CodeTabs />
            </div>
          </div>
        </section>

        <section className="lp-section lp-wrap" id="status" aria-labelledby="lp-status">
          <div className="lp-status">
            <div data-reveal>
              <p className="lp-eyebrow">Status</p>
              <h2 id="lp-status" className="lp-h2 mt-4">
                We publish the number before we make the claim.
              </h2>
              <p className="lp-lead mt-5">
                StrataOCR is a research build. Its text reader is trained on synthetic pages and on words from public-domain book scans, and
                is measured on real scanned books it has never seen. Error on those books is still high, so today no language is marked as supported.
              </p>
              <p className="lp-lead mt-4">
                A language earns that word only from held-out evaluation on real pages. Until then you see the measured error itself, per
                language, in Studio's Evaluation page and from <code className="font-mono text-[14px] text-[color:var(--ink)]">GET /api/v1/capabilities</code>.
              </p>
              <ul className="lp-langs" aria-label="Languages under evaluation">
                {LANGS.map(([name, code]) => (
                  <li key={code} lang={code}>
                    {name}
                    <small>{code}</small>
                  </li>
                ))}
              </ul>
            </div>
            <div data-reveal style={delay(2)}>
              <LiveStatus />
            </div>
          </div>
        </section>

        <section className="lp-close" aria-labelledby="lp-close">
          <div className="lp-wrap" data-reveal>
            <h2 id="lp-close" className="lp-h2">
              Run it on your own server.
            </h2>
            <p className="lp-lead mx-auto mt-5">
              StrataOCR is open source under the Apache 2.0 licence. Clone it, train the models, and host the API and Studio yourself.
            </p>
            <div className="lp-cta">
              <Link to="/help" className="lp-btn lp-btn-ink">
                Read the setup guide <Arrow />
              </Link>
              <a href={GUIDE_PDF} download className="lp-btn lp-btn-line">
                Download the PDF guide
              </a>
            </div>
          </div>
        </section>
      </main>

      <footer className="lp-wrap lp-foot">
        <span>StrataOCR · self-hosted OCR and document understanding</span>
        <span>This page loads no third-party assets and sends no analytics.</span>
      </footer>
    </div>
  );
}
