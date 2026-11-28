import { useEffect, useId, useState, type FormEvent } from "react";
import { ApiError } from "../api/client";
import { useAuth } from "../lib/auth";
import { Button, ErrorNotice } from "../components/ui";

type Method = "password" | "api_key";

const INPUT =
  "mt-1 w-full rounded-md border border-slate-400 px-3 py-2 text-sm focus:border-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-700";

/** Seconds left until `until` (ms since epoch), ticking once per second; 0 when no wait is pending. */
function useCountdown(until: number | null): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (until === null) return;
    setNow(Date.now());
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [until]);
  return until === null ? 0 : Math.max(0, Math.ceil((until - now) / 1000));
}

function PasswordForm() {
  const { signInWithPassword } = useAuth();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [retryUntil, setRetryUntil] = useState<number | null>(null);
  const wait = useCountdown(retryUntil);
  const userId = useId();
  const pwId = useId();

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    const pw = password;
    setPassword(""); // never keep the password around longer than the request
    try {
      await signInWithPassword(username, pw);
    } catch (err) {
      setError(err);
      if (err instanceof ApiError && err.status === 429) {
        setRetryUntil(Date.now() + (err.retryAfter ?? 30) * 1000);
      }
    } finally {
      setBusy(false);
    }
  }

  const limited = wait > 0;
  return (
    <form className="mt-4 space-y-3" onSubmit={onSubmit} noValidate>
      <div>
        <label htmlFor={userId} className="block text-sm font-medium text-slate-800">
          Username
        </label>
        <input
          id={userId}
          name="username"
          type="text"
          autoComplete="username"
          autoCapitalize="none"
          spellCheck={false}
          value={username}
          onChange={(e) => setUsername(e.target.value)}
          className={INPUT}
        />
      </div>
      <div>
        <label htmlFor={pwId} className="block text-sm font-medium text-slate-800">
          Password
        </label>
        <input
          id={pwId}
          name="password"
          type="password"
          autoComplete="current-password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          className={INPUT}
        />
      </div>
      <Button type="submit" variant="primary" disabled={busy || limited || !username.trim() || !password} className="w-full">
        {busy ? "Signing in…" : "Sign in"}
      </Button>
      <p role="status" aria-live="polite" className={limited ? "text-sm text-amber-900" : "sr-only"}>
        {busy ? "Signing in" : limited ? `Too many sign-in attempts. Try again in ${wait} s.` : ""}
      </p>
      <ErrorNotice error={error} title="Sign-in failed" />
    </form>
  );
}

function ApiKeyForm() {
  const { signIn } = useAuth();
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
    <form className="mt-4 space-y-3" onSubmit={onSubmit} noValidate>
      <p className="text-sm text-slate-600">
        Paste an API key created with <code className="font-mono">strataocr admin create-key</code> or by an admin in Settings.
      </p>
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
          className={`${INPUT} font-mono`}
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
      <ErrorNotice error={error} title="Sign-in failed" />
    </form>
  );
}

export function SignIn() {
  const { sessionExpired, expiredMode } = useAuth();
  const [method, setMethod] = useState<Method>(expiredMode === "api_key" ? "api_key" : "password");

  return (
    <main id="main" className="flex min-h-screen items-center justify-center bg-slate-100 p-4">
      <div className="w-full max-w-md rounded-lg border border-slate-200 bg-white p-6 shadow">
        <h1 className="text-xl font-semibold">Sign in to StrataOCR Studio</h1>
        {sessionExpired ? (
          <p role="status" className="mt-3 rounded bg-amber-50 p-2 text-sm text-amber-900">
            {expiredMode === "api_key"
              ? "Your session ended: the server rejected the key (invalid or revoked). Sign in again."
              : "Your session ended (expired, signed out elsewhere, or your password changed). Sign in again."}
          </p>
        ) : null}
        {method === "password" ? <PasswordForm /> : <ApiKeyForm />}
        <div className="mt-4 border-t border-slate-200 pt-3 text-center">
          <Button variant="ghost" onClick={() => setMethod(method === "password" ? "api_key" : "password")}>
            {method === "password" ? "Use an API key instead" : "Use username and password instead"}
          </Button>
        </div>
      </div>
    </main>
  );
}
