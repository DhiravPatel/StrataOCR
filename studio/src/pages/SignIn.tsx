import { useId, useState, type FormEvent } from "react";
import { useAuth } from "../lib/auth";
import { Button, ErrorNotice } from "../components/ui";

export function SignIn() {
  const { signIn, sessionExpired } = useAuth();
  const [key, setKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const inputId = useId();
  const helpId = useId();

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await signIn(key);
      setKey("");
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main id="main" className="flex min-h-screen items-center justify-center bg-slate-100 p-4">
      <div className="w-full max-w-md rounded-lg border border-slate-200 bg-white p-6 shadow">
        <h1 className="text-xl font-semibold">Sign in to StrataOCR Studio</h1>
        <p className="mt-1 text-sm text-slate-600">
          Paste an API key created with <code className="font-mono">strataocr admin create-key</code> or by an admin in Settings.
        </p>
        {sessionExpired ? (
          <p role="status" className="mt-3 rounded bg-amber-50 p-2 text-sm text-amber-900">
            Your session ended: the server rejected the key (invalid or revoked). Sign in again.
          </p>
        ) : null}
        <form className="mt-4 space-y-3" onSubmit={onSubmit} noValidate>
          <div>
            <label htmlFor={inputId} className="block text-sm font-medium text-slate-800">
              API key
            </label>
            <input
              id={inputId}
              name="api-key"
              type="password"
              autoComplete="off"
              spellCheck={false}
              aria-describedby={helpId}
              value={key}
              onChange={(e) => setKey(e.target.value)}
              placeholder="sk_strata_…"
              className="mt-1 w-full rounded-md border border-slate-400 px-3 py-2 font-mono text-sm focus:border-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-700"
            />
            <p id={helpId} className="mt-1 text-xs text-slate-600">
              Stored in this tab's session storage only and sent solely as an Authorization header to this server's /api/v1.
            </p>
          </div>
          <Button type="submit" variant="primary" disabled={busy || !key.trim()} className="w-full">
            {busy ? "Validating…" : "Sign in"}
          </Button>
          <p role="status" aria-live="polite" className="sr-only">
            {busy ? "Validating API key" : ""}
          </p>
        </form>
        <div className="mt-3">
          <ErrorNotice error={error} title="Sign-in failed" />
        </div>
      </div>
    </main>
  );
}
