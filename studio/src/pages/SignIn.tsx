import { useEffect, useId, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { ApiError } from "../api/client";
import type { MfaChallenge, MfaEnrolledSession } from "../api/types";
import { useAuth } from "../lib/auth";
import { formatTime } from "../lib/format";
import { Button, ErrorNotice } from "../components/ui";
import { CodeField, MfaEnrollmentPanel, RecoveryCodesPanel } from "../components/Mfa";

type Method = "password" | "api_key";

const INPUT =
  "mt-1 w-full rounded-lg border border-slate-400 bg-white px-3 py-2 text-sm focus:border-slate-900 focus:outline-none focus:ring-2 focus:ring-clay";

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

function PasswordForm({ onMfa }: { onMfa: (c: MfaChallenge) => void }) {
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
      const r = await signInWithPassword(username, pw);
      if (r.status === "mfa_required") onMfa(r.challenge);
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

/** Remember 429 Retry-After as a deadline (same handling as the password step). */
function useRateLimit() {
  const [retryUntil, setRetryUntil] = useState<number | null>(null);
  const wait = useCountdown(retryUntil);
  const note = (err: unknown) => {
    if (err instanceof ApiError && err.status === 429) setRetryUntil(Date.now() + (err.retryAfter ?? 30) * 1000);
  };
  return { wait, note };
}

function ChallengeDeadline({ challenge }: { challenge: MfaChallenge }) {
  return <p className="text-xs text-slate-600">This sign-in step expires at {formatTime(challenge.expires_at)}; after that, sign in again.</p>;
}

/** Second step for accounts with MFA: one field for an authenticator code or a recovery code. */
function MfaVerifyStep({ challenge, onBack }: { challenge: MfaChallenge; onBack: () => void }) {
  const { verifyMfa } = useAuth();
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const { wait, note } = useRateLimit();

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    const c = code;
    setCode(""); // a used or wrong code is useless; never keep it around
    setBusy(true);
    setError(null);
    try {
      await verifyMfa(challenge.challenge, c);
    } catch (err) {
      setError(err);
      note(err);
      setBusy(false);
    }
  }

  const limited = wait > 0;
  return (
    <form className="mt-4 space-y-3" onSubmit={onSubmit} aria-label="Two-factor authentication" noValidate>
      <h2 className="text-base font-semibold">Two-factor authentication</h2>
      <p className="text-sm text-slate-700">Your password was accepted. Enter a code to finish signing in.</p>
      <CodeField value={code} onChange={setCode} allowRecovery disabled={busy} />
      <Button type="submit" variant="primary" disabled={busy || limited || !code.trim()} className="w-full">
        {busy ? "Verifying…" : "Verify"}
      </Button>
      <p role="status" aria-live="polite" className={limited ? "text-sm text-amber-900" : "sr-only"}>
        {busy ? "Verifying code" : limited ? `Too many attempts. Try again in ${wait} s.` : ""}
      </p>
      <ErrorNotice error={error} title="Verification failed" />
      <ChallengeDeadline challenge={challenge} />
      <Button variant="ghost" onClick={onBack} disabled={busy}>
        Back to sign-in
      </Button>
    </form>
  );
}

/** The workspace requires MFA and this account has none yet: enroll now, then show the recovery codes once. */
function MfaEnrollStep({ challenge, onBack }: { challenge: MfaChallenge; onBack: () => void }) {
  const { client, completeSignIn } = useAuth();
  // The issued session (cookie already set; CSRF token in memory only) is adopted after the codes are saved.
  const [issued, setIssued] = useState<MfaEnrolledSession | null>(null);

  if (issued) {
    const { recovery_codes, warning, ...session } = issued;
    return (
      <div className="mt-4">
        <RecoveryCodesPanel
          codes={recovery_codes}
          warning={warning}
          username={session.user.username}
          doneLabel="Continue to Studio"
          onDone={async () => {
            await completeSignIn(session);
          }}
        />
      </div>
    );
  }
  return (
    <div className="mt-4 space-y-3">
      <h2 className="text-base font-semibold">Set up two-factor authentication</h2>
      <MfaEnrollmentPanel
        intro={
          <p className="text-sm text-slate-700">
            Your workspace requires two-factor authentication for your account. Your password was accepted; add an authenticator app to
            finish signing in. You will need a code from it every time you sign in.
          </p>
        }
        start={() => client.mfaEnrollStart(challenge.challenge)}
        confirm={async (code) => {
          setIssued(await client.mfaEnrollConfirm(code, challenge.challenge));
        }}
        onCancel={onBack}
        startLabel="Begin setup"
        cancelLabel="Back to sign-in"
      />
      <ChallengeDeadline challenge={challenge} />
    </div>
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
  // Pending second factor (memory only; dropped on "Back to sign-in" or when signed in).
  const [mfa, setMfa] = useState<MfaChallenge | null>(null);

  return (
    <main id="main" className="flex min-h-screen items-center justify-center bg-slate-50 p-4">
      <div className="studio-enter w-full max-w-md rounded-2xl border border-slate-200 bg-card p-8">
        <Link to="/" className="mb-3 inline-block text-sm text-slate-600 underline-offset-2 hover:text-slate-900 hover:underline">
          ← About StrataOCR
        </Link>
        <h1 className="font-serif text-[1.75rem] font-medium leading-tight tracking-tight">Sign in to StrataOCR Studio</h1>
        {sessionExpired && !mfa ? (
          <p role="status" className="mt-3 rounded bg-amber-50 p-2 text-sm text-amber-900">
            {expiredMode === "api_key"
              ? "Your session ended: the server rejected the key (invalid or revoked). Sign in again."
              : "Your session ended (expired, signed out elsewhere, or your password changed). Sign in again."}
          </p>
        ) : null}
        {mfa?.next === "mfa_verify" ? (
          <MfaVerifyStep challenge={mfa} onBack={() => setMfa(null)} />
        ) : mfa?.next === "mfa_enroll" ? (
          <MfaEnrollStep challenge={mfa} onBack={() => setMfa(null)} />
        ) : (
          <>
            {method === "password" ? <PasswordForm onMfa={setMfa} /> : <ApiKeyForm />}
            <div className="mt-4 border-t border-slate-200 pt-3 text-center">
              <Button variant="ghost" onClick={() => setMethod(method === "password" ? "api_key" : "password")}>
                {method === "password" ? "Use an API key instead" : "Use username and password instead"}
              </Button>
            </div>
          </>
        )}
      </div>
    </main>
  );
}
