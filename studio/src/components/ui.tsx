import { forwardRef, useEffect, useId, useRef, useState, type ReactNode } from "react";
import { ApiError, describeError } from "../api/client";

export function PageHeader({ title, description, actions }: { title: string; description?: ReactNode; actions?: ReactNode }) {
  return (
    <header className="mb-6 flex flex-wrap items-start justify-between gap-4">
      <div>
        <h1 className="font-serif text-[2rem] font-medium leading-tight tracking-tight text-slate-900">{title}</h1>
        {description ? <p className="mt-1 max-w-3xl text-sm text-slate-600">{description}</p> : null}
      </div>
      {actions ? <div className="flex flex-wrap gap-2">{actions}</div> : null}
    </header>
  );
}

export function Card({ title, children, className = "", actions }: { title?: ReactNode; children: ReactNode; className?: string; actions?: ReactNode }) {
  const id = useId();
  return (
    <section aria-labelledby={title ? id : undefined} className={`rounded-xl border border-slate-200 bg-card p-5 ${className}`}>
      {title || actions ? (
        <div className="mb-3 flex items-center justify-between gap-2">
          {title ? (
            <h2 id={id} className="text-base font-semibold text-slate-900">
              {title}
            </h2>
          ) : (
            <span />
          )}
          {actions}
        </div>
      ) : null}
      {children}
    </section>
  );
}

const STATUS_STYLES: Record<string, string> = {
  succeeded: "bg-green-100 text-green-900 ring-green-700/30",
  stable: "bg-green-100 text-green-900 ring-green-700/30",
  ready: "bg-green-100 text-green-900 ring-green-700/30",
  live: "bg-green-100 text-green-900 ring-green-700/30",
  completed: "bg-green-100 text-green-900 ring-green-700/30",
  running: "bg-blue-100 text-blue-900 ring-blue-700/30",
  partial: "bg-amber-100 text-amber-900 ring-amber-700/30",
  queued: "bg-slate-100 text-slate-800 ring-slate-600/30",
  uploaded: "bg-slate-100 text-slate-800 ring-slate-600/30",
  candidate: "bg-blue-100 text-blue-900 ring-blue-700/30",
  experimental: "bg-amber-100 text-amber-900 ring-amber-700/30",
  smoke_test: "bg-amber-100 text-amber-900 ring-amber-700/30",
  cancelled: "bg-slate-200 text-slate-800 ring-slate-600/30",
  archived: "bg-slate-200 text-slate-800 ring-slate-600/30",
  failed: "bg-red-100 text-red-900 ring-red-700/30",
  unavailable: "bg-red-100 text-red-900 ring-red-700/30",
  revoked: "bg-red-100 text-red-900 ring-red-700/30",
  deleted: "bg-slate-200 text-slate-800 ring-slate-600/30",
  draft: "bg-slate-100 text-slate-800 ring-slate-600/30",
  submitted: "bg-blue-100 text-blue-900 ring-blue-700/30",
  approved: "bg-green-100 text-green-900 ring-green-700/30",
  rejected: "bg-red-100 text-red-900 ring-red-700/30",
  current: "bg-blue-100 text-blue-900 ring-blue-700/30",
};

/** Status pill: always text + color (never color alone). */
export function StatusBadge({ status, label }: { status: string | null | undefined; label?: string }) {
  const s = status ?? "unknown";
  const cls = STATUS_STYLES[s] ?? "bg-slate-100 text-slate-800 ring-slate-600/30";
  return <span className={`inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium ring-1 ring-inset ${cls}`}>{label ?? s.replace(/_/g, " ")}</span>;
}

export function ErrorNotice({ error, title = "Request failed" }: { error: unknown; title?: string }) {
  if (!error) return null;
  const api = error instanceof ApiError ? error : null;
  return (
    <div role="alert" className="rounded-md border border-red-300 bg-red-50 p-3 text-sm text-red-900">
      <p className="font-semibold">{title}</p>
      <p className="mt-1 break-words">{describeError(error)}</p>
      {api ? (
        <p className="mt-1 font-mono text-xs text-red-800">
          code: {api.code}
          {api.status ? ` · HTTP ${api.status}` : ""}
          {api.requestId ? ` · request id: ${api.requestId}` : ""}
          {api.retryAfter !== null ? ` · retry after ${api.retryAfter}s` : ""}
        </p>
      ) : null}
    </div>
  );
}

/** Polite live region for async status messages. */
export function LiveStatus({ children }: { children: ReactNode }) {
  return (
    <p role="status" aria-live="polite" className="text-sm text-slate-700">
      {children}
    </p>
  );
}

export function Loading({ label = "Loading…" }: { label?: string }) {
  return (
    <p role="status" aria-live="polite" className="text-sm text-slate-600">
      {label}
    </p>
  );
}

type ButtonProps = React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "secondary" | "danger" | "ghost" };

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button({ variant = "secondary", className = "", ...props }, ref) {
  const base =
    "inline-flex items-center justify-center gap-1 rounded-full px-4 py-1.5 text-sm font-medium transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-offset-2 focus-visible:ring-clay disabled:cursor-not-allowed disabled:opacity-50";
  const styles = {
    primary: "bg-slate-900 text-slate-50 hover:bg-clay-dark",
    secondary: "border border-slate-300 bg-card text-slate-900 hover:border-slate-900",
    danger: "bg-red-700 text-white hover:bg-red-800",
    ghost: "text-slate-800 hover:bg-slate-100",
  } as const;
  return <button ref={ref} type="button" className={`${base} ${styles[variant]} ${className}`} {...props} />;
});

export function CliCommand({ command, label }: { command: string; label?: string }) {
  return (
    <div className="mt-2">
      {label ? <p className="text-xs font-medium text-slate-700">{label}</p> : null}
      <pre className="mt-1 overflow-x-auto rounded bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100">
        <code>{command}</code>
      </pre>
    </div>
  );
}

/** Clearly-marked panel for features the API does not provide. Never shows fake data. */
export function UnavailablePanel({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="rounded-lg border-2 border-dashed border-slate-400 bg-slate-50 p-4" aria-label={title}>
      <p className="text-xs font-bold uppercase tracking-wide text-slate-700">Not available via API</p>
      <h2 className="mt-1 text-base font-semibold text-slate-900">{title}</h2>
      <div className="mt-2 space-y-2 text-sm text-slate-700">{children}</div>
    </section>
  );
}

export function PermissionNotice({ what }: { what: string }) {
  return (
    <p className="rounded-md border border-slate-300 bg-slate-50 p-3 text-sm text-slate-700">
      {what} requires the <strong>admin</strong> role. Sign in with an admin key to view it.
    </p>
  );
}

export function Pagination({
  offset,
  limit,
  total,
  onChange,
}: {
  offset: number;
  limit: number;
  total: number;
  onChange: (offset: number) => void;
}) {
  const page = Math.floor(offset / limit) + 1;
  const pages = Math.max(1, Math.ceil(total / limit));
  return (
    <nav aria-label="Pagination" className="mt-3 flex items-center gap-2 text-sm">
      <Button onClick={() => onChange(Math.max(0, offset - limit))} disabled={offset === 0}>
        Previous
      </Button>
      <span aria-live="polite">
        Page {page} of {pages} · {total} total
      </span>
      <Button onClick={() => onChange(offset + limit)} disabled={offset + limit >= total}>
        Next
      </Button>
    </nav>
  );
}

/** Modal confirmation dialog with focus management and Escape to cancel. */
export function ConfirmDialog({
  open,
  title,
  children,
  confirmLabel,
  busy,
  onConfirm,
  onCancel,
}: {
  open: boolean;
  title: string;
  children: ReactNode;
  confirmLabel: string;
  busy?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const cancelRef = useRef<HTMLButtonElement>(null);
  const titleId = useId();
  const descId = useId();
  useEffect(() => {
    if (!open) return;
    const prev = document.activeElement as HTMLElement | null;
    cancelRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onCancel();
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      prev?.focus?.();
    };
  }, [open, onCancel]);
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4">
      <div role="alertdialog" aria-modal="true" aria-labelledby={titleId} aria-describedby={descId} className="w-full max-w-md rounded-lg bg-white p-5 shadow-xl">
        <h2 id={titleId} className="text-lg font-semibold">
          {title}
        </h2>
        <div id={descId} className="mt-2 text-sm text-slate-700">
          {children}
        </div>
        <div className="mt-5 flex justify-end gap-2">
          <Button ref={cancelRef} onClick={onCancel} disabled={busy}>
            Cancel
          </Button>
          <Button variant="danger" onClick={onConfirm} disabled={busy}>
            {busy ? "Working…" : confirmLabel}
          </Button>
        </div>
      </div>
    </div>
  );
}

export function CopyButton({ text, label = "Copy" }: { text: string; label?: string }) {
  const [state, setState] = useState<"idle" | "copied" | "failed">("idle");
  return (
    <>
      <Button
        onClick={() => {
          navigator.clipboard
            ?.writeText(text)
            .then(() => setState("copied"))
            .catch(() => setState("failed"));
        }}
      >
        {label}
      </Button>
      <span role="status" aria-live="polite" className="text-xs text-slate-700">
        {state === "copied" ? "Copied to clipboard" : state === "failed" ? "Copy failed; select and copy manually" : ""}
      </span>
    </>
  );
}

export function KeyValue({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="grid grid-cols-[max-content_1fr] gap-x-4 gap-y-1 text-sm">
      {items.map(([k, v]) => (
        <div key={k} className="contents">
          <dt className="text-slate-600">{k}</dt>
          <dd className="break-all text-slate-900">{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export const EXPERIMENTAL_BANNER_TEXT =
  "Experimental smoke-test models trained on synthetic data; accuracy on real documents is unmeasured.";

export function ExperimentalBanner({ details }: { details?: ReactNode }) {
  return (
    <div role="note" aria-label="Model quality warning" className="mb-4 rounded-md border-l-4 border-amber-600 bg-amber-50 p-3 text-sm text-amber-950">
      <p className="font-semibold">{EXPERIMENTAL_BANNER_TEXT}</p>
      {details ? <div className="mt-1">{details}</div> : null}
    </div>
  );
}
