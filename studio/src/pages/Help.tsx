import { useEffect, useRef, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { Arrow, GUIDE_PDF, Mark } from "./Landing";
import "./landing.css";

/** Public setup guide ("/help"). The short path from a clone to a served API and Studio; the long, production
 *  version is the PDF (`docs/guide/setup-guide.html`). Every command here exists in the README, the Makefile or
 *  `docs/deployment/README.md`: change them there first. */

function Code({ children, label }: { children: string; label: string }) {
  const [copied, setCopied] = useState(false);
  const timer = useRef<number>();
  useEffect(() => () => window.clearTimeout(timer.current), []);
  async function copy() {
    try {
      await navigator.clipboard.writeText(children);
      setCopied(true);
      window.clearTimeout(timer.current);
      timer.current = window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false); // clipboard unavailable (plain HTTP on a non-loopback host): the text stays selectable
    }
  }
  return (
    <div className="hp-code">
      <div className="hp-code-bar">
        <span>{label}</span>
        <button type="button" onClick={() => void copy()} aria-label={`Copy ${label} commands`}>
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre tabIndex={0}>
        <code>{children}</code>
      </pre>
      <span role="status" className="sr-only">
        {copied ? `${label} commands copied` : ""}
      </span>
    </div>
  );
}

interface Step {
  id: string;
  title: string;
  time: string;
  body: ReactNode;
}

const STEPS: Step[] = [
  {
    id: "install",
    title: "Get the code and install it",
    time: "about 10 minutes",
    body: (
      <>
        <p>
          You need Python 3.11 to 3.13 and about 3 GB of free disk. Indic scripts need one system library for text shaping: on macOS run{" "}
          <code>brew install fribidi</code>, on Debian or Ubuntu run <code>apt install libraqm0</code>.
        </p>
        <Code label="Install">{`git clone https://github.com/DhiravPatel/StrataOCR.git
cd StrataOCR
make install                  # virtual environment, the package, and the pinned open fonts
.venv/bin/strataocr doctor    # checks CPU / GPU backend, text shaping and fonts`}</Code>
        <p>
          <code>doctor</code> tells you in plain words if something is missing. Fix what it reports before you go on.
        </p>
      </>
    ),
  },
  {
    id: "train",
    title: "Train your models",
    time: "minutes for a smoke model, hours for a real one",
    body: (
      <>
        <p>
          The repository ships model <em>architectures</em>, not weights. Nothing is downloaded from anyone else, so the first thing your
          server needs is a text detector and a recogniser that you trained. Start with the small smoke models to prove the whole chain
          works:
        </p>
        <Code label="Train smoke models">{`make synthetic-smoke            # generate synthetic text lines (deterministic)
make dataset-validate           # licence, integrity and leakage checks
make train-recognition-smoke    # train the recogniser, register the artifact

make synthetic-pages-smoke      # synthetic pages for the detector
make train-detection-smoke      # train the detector

.venv/bin/strataocr models list
.venv/bin/strataocr models activate <recogniser-version>
.venv/bin/strataocr models activate <detector-version>`}</Code>
        <p>
          Smoke models only prove the installation. For models worth evaluating, build a release candidate with{" "}
          <code>make release-rc</code>. It trains in a clean copy of the commit, can be resumed, and writes a report with the measured
          results.
        </p>
      </>
    ),
  },
  {
    id: "read",
    title: "Read your first page",
    time: "1 minute",
    body: (
      <>
        <p>With a detector and a recogniser active, the command line can read images and PDFs straight away.</p>
        <Code label="First OCR">{`.venv/bin/strataocr ocr image page.png -o result.json
.venv/bin/strataocr ocr image page.tiff --format alto -o page.alto.xml
.venv/bin/strataocr ocr pdf doc.pdf --output-dir results/`}</Code>
        <p>
          If no model is active, these commands fail with <code>model_unavailable</code>. They never return made-up text.
        </p>
      </>
    ),
  },
  {
    id: "serve",
    title: "Start the API",
    time: "2 minutes",
    body: (
      <>
        <p>
          Create one admin person for Studio and one API key for your code, then start the server. It listens on this machine only
          (loopback) unless you explicitly allow more.
        </p>
        <Code label="Serve">{`.venv/bin/strataocr admin create-user --workspace default --username admin \\
    --role admin --generate-password --data-dir var
.venv/bin/strataocr admin create-key --workspace default --role operator \\
    --name my-app --data-dir var

.venv/bin/strataocr --artifacts artifacts serve --port 8765 --data-dir var
curl -s http://127.0.0.1:8765/api/v1/health/ready`}</Code>
        <p>The password and the key are printed once and only their hashes are stored, so save them when they appear.</p>
      </>
    ),
  },
  {
    id: "studio",
    title: "Set up Studio on your server",
    time: "5 minutes",
    body: (
      <>
        <p>
          Studio is the web app for uploading pages, checking results and correcting them. It is a static site with no backend of its own:
          build it once, then let your web server send <code>/api/</code> to the API and everything else to Studio.
        </p>
        <Code label="Build Studio">{`cd studio
npm install
npm run build        # writes studio/dist`}</Code>
        <Code label="nginx">{`location /api/ { proxy_pass http://127.0.0.1:8765; client_max_body_size 51m; }
location /     { root /srv/strataocr-studio/dist; try_files $uri /index.html; }`}</Code>
        <p>
          Open your server's address and go to <code>/signin</code> to sign in with the admin account from the previous step. Use HTTPS for
          anything that is not <code>localhost</code>: session cookies are marked secure.
        </p>
      </>
    ),
  },
  {
    id: "integrate",
    title: "Call it from your code",
    time: "5 minutes",
    body: (
      <>
        <p>Upload a document, start a job, and fetch the result. The Python client wraps those three calls in one.</p>
        <Code label="Python">{`from strataocr.sdk import StrataOCRClient

with StrataOCRClient("http://127.0.0.1:8765", api_key=KEY) as client:
    result = client.ocr_image("page.png")     # upload + job + wait + result
    print(result.text)`}</Code>
        <Code label="REST">{`API=http://127.0.0.1:8765/api/v1
DOC=$(curl -s -H "Authorization: Bearer $KEY" -F file=@page.png $API/documents | jq -r .data.id)
JOB=$(curl -s -H "Authorization: Bearer $KEY" -H "Idempotency-Key: $(uuidgen)" \\
       -H 'Content-Type: application/json' -d "{\\"document_id\\":\\"$DOC\\"}" $API/ocr/jobs | jq -r .data.id)
curl -s -H "Authorization: Bearer $KEY" $API/ocr/jobs/$JOB/result | jq .data.pages[0].text`}</Code>
        <p>
          The full endpoint list is in <code>docs/api/README.md</code>, and the committed OpenAPI document is{" "}
          <code>docs/api/openapi.json</code>.
        </p>
      </>
    ),
  },
  {
    id: "production",
    title: "Take it to production",
    time: "read the PDF guide",
    body: (
      <>
        <p>
          The steps above get you a working server on one machine. Running it for other people needs a few more things, and the PDF guide
          walks through each of them in order:
        </p>
        <ul className="hp-list">
          <li>measuring the models on your own real pages before you trust them, and the release gate check;</li>
          <li>packaging the active models as a signed bundle that servers verify before they start;</li>
          <li>the hardened container and compose deployment, and installing on a host with no network;</li>
          <li>one HTTPS origin for Studio and the API, users, roles and two-factor sign-in;</li>
          <li>settings, monitoring, backups, upgrades, rollback and what to do in an incident.</li>
        </ul>
        <p className="hp-cta">
          <a href={GUIDE_PDF} download className="lp-btn lp-btn-ink">
            Download the production guide (PDF)
          </a>
        </p>
      </>
    ),
  },
];

export function Help() {
  const [active, setActive] = useState(STEPS[0]?.id ?? "");
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 8);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  // Highlight the step being read in the side index.
  useEffect(() => {
    if (typeof IntersectionObserver !== "function") return;
    const io = new IntersectionObserver(
      (entries) => {
        for (const e of entries) if (e.isIntersecting) setActive(e.target.id);
      },
      { rootMargin: "-25% 0px -60% 0px" },
    );
    STEPS.forEach((s) => {
      const el = document.getElementById(s.id);
      if (el) io.observe(el);
    });
    return () => io.disconnect();
  }, []);

  return (
    <div className="lp">
      <a href="#main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:bg-white focus:px-3 focus:py-2 focus:shadow">
        Skip to main content
      </a>
      <header className="lp-nav" data-scrolled={scrolled}>
        <div className="lp-wrap lp-nav-row">
          <Link to="/" className="lp-brand">
            <Mark />
            StrataOCR
          </Link>
          <nav aria-label="Sections" className="lp-nav-links">
            <Link to="/">Overview</Link>
            <Link to="/help" aria-current="page" className="hp-current">
              Help
            </Link>
          </nav>
          <a href={GUIDE_PDF} download className="lp-btn lp-btn-ink lp-btn-sm">
            Download PDF guide
          </a>
        </div>
      </header>

      <main id="main" className="lp-wrap">
        <section className="hp-hero" aria-labelledby="hp-title">
          <p className="lp-pill lp-eyebrow lp-rise">
            <i className="lp-dot" aria-hidden="true" />
            Setup guide
          </p>
          <h1 id="hp-title" className="lp-h1 lp-rise" style={{ ["--d" as string]: "80ms" }}>
            From a clone to your own OCR server, <em>in seven steps.</em>
          </h1>
          <p className="lp-lead lp-rise" style={{ ["--d" as string]: "160ms" }}>
            StrataOCR is open source and self-hosted. There is no account to create and nothing to sign up for: you install it, train the
            models, and run the API and Studio on hardware you control.
          </p>
          <div className="lp-cta lp-rise" style={{ ["--d" as string]: "240ms" }}>
            <a href="#install" className="lp-btn lp-btn-ink">
              Start with step 1 <Arrow />
            </a>
            <a href={GUIDE_PDF} download className="lp-btn lp-btn-line">
              Download the production guide (PDF)
            </a>
          </div>
        </section>

        <aside className="hp-note" aria-label="Before you rely on it">
          <strong>Know what you are installing.</strong> This is a research build. The models learn mostly from synthetic pages, plus words from public-domain book scans, and their error
          on real scanned books is still high, so measure them on your own documents before you depend on the output. The server reports
          the measured error per language at <code>GET /api/v1/capabilities</code>.
        </aside>

        <div className="hp-body">
          <nav aria-label="Steps" className="hp-toc">
            <p className="lp-eyebrow">Steps</p>
            <ol>
              {STEPS.map((s, i) => (
                <li key={s.id}>
                  <a href={`#${s.id}`} aria-current={active === s.id ? "step" : undefined}>
                    <span aria-hidden="true">{String(i + 1).padStart(2, "0")}</span>
                    {s.title}
                  </a>
                </li>
              ))}
            </ol>
          </nav>
          <ol className="hp-steps">
            {STEPS.map((s, i) => (
              <li key={s.id} id={s.id} className="hp-step">
                <div className="hp-step-head">
                  <span className="hp-num" aria-hidden="true">
                    {String(i + 1).padStart(2, "0")}
                  </span>
                  <div>
                    <h2>{s.title}</h2>
                    <p className="lp-eyebrow">{s.time}</p>
                  </div>
                </div>
                <div className="hp-step-body">{s.body}</div>
              </li>
            ))}
          </ol>
        </div>
      </main>

      <footer className="lp-wrap lp-foot">
        <span>StrataOCR · open source under the Apache 2.0 licence</span>
        <span>This page loads no third-party assets and sends no analytics.</span>
      </footer>
    </div>
  );
}
