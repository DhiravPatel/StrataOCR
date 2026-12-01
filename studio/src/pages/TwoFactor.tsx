// "Two-factor authentication" section of Settings (browser sessions only): status, turn on (enroll an authenticator),
// regenerate recovery codes, turn off (password + code; not offered when the workspace policy requires MFA).
// Secrets, codes and passwords live in component state only and are cleared after each request.
import { useId, useState, type FormEvent, type ReactNode } from "react";
import type { RecoveryCodes } from "../api/types";
import { useApi, useAuth } from "../lib/auth";
import { useAsync } from "../lib/hooks";
import { formatTime } from "../lib/format";
import { Button, Card, ErrorNotice, KeyValue, LiveStatus, Loading, StatusBadge } from "../components/ui";
import { CodeField, MfaEnrollmentPanel, RecoveryCodesPanel } from "../components/Mfa";

const FIELD = "mt-1 w-full rounded border border-slate-400 px-2 py-1 text-sm";
const LOW_RECOVERY_CODES = 3;

type View = "idle" | "enroll" | "regenerate" | "disable";

function RegenerateForm({ onDone, onCancel }: { onDone: (r: RecoveryCodes) => void; onCancel: () => void }) {
  const { regenerateRecoveryCodes } = useAuth();
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    const c = code;
    setCode("");
    setBusy(true);
    setError(null);
    try {
      onDone(await regenerateRecoveryCodes(c));
    } catch (err) {
      setError(err);
      setBusy(false);
    }
  }

  return (
    <form onSubmit={onSubmit} aria-label="Regenerate recovery codes" className="space-y-3" noValidate>
      <p className="text-sm text-slate-700">New codes replace all existing ones; the old codes stop working immediately.</p>
      <CodeField value={code} onChange={setCode} disabled={busy} />
      <div className="flex flex-wrap gap-2">
        <Button type="submit" variant="primary" disabled={busy || !code.trim()}>
          {busy ? "Generating…" : "Generate new codes"}
        </Button>
        <Button onClick={onCancel} disabled={busy}>
          Cancel
        </Button>
      </div>
      <ErrorNotice error={error} title="Could not regenerate recovery codes" />
    </form>
  );
}

function DisableForm({ onDone, onCancel }: { onDone: () => void; onCancel: () => void }) {
  const { disableMfa } = useAuth();
  const [password, setPassword] = useState("");
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const pwId = useId();

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    const [pw, c] = [password, code];
    setPassword(""); // never keep the password or a code around longer than the request
    setCode("");
    setBusy(true);
    setError(null);
    try {
      await disableMfa(pw, c);
      onDone();
    } catch (err) {
      setError(err);
      setBusy(false);
    }
  }

  return (
    <form onSubmit={onSubmit} aria-label="Turn off two-factor authentication" className="space-y-3" noValidate>
      <p className="text-sm text-slate-700">
        Turning it off removes your authenticator and recovery codes and signs out your other sessions. Sign-in then needs only your password.
      </p>
      <div>
        <label htmlFor={pwId} className="block text-sm font-medium">
          Current password
        </label>
        <input id={pwId} type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} className={FIELD} />
      </div>
      <CodeField value={code} onChange={setCode} allowRecovery disabled={busy} />
      <div className="flex flex-wrap gap-2">
        <Button type="submit" variant="danger" disabled={busy || !password || !code.trim()}>
          {busy ? "Turning off…" : "Turn off two-factor authentication"}
        </Button>
        <Button onClick={onCancel} disabled={busy}>
          Cancel
        </Button>
      </div>
      <ErrorNotice error={error} title="Could not turn off two-factor authentication" />
    </form>
  );
}

export function TwoFactorSettings() {
  const api = useApi();
  const { confirmMfaEnrollment, session } = useAuth();
  const status = useAsync((s) => api.mfaStatus(s), [api]);
  const [view, setView] = useState<View>("idle");
  // Recovery codes just issued (enrollment or regeneration): shown once, dropped on "Done".
  const [codes, setCodes] = useState<RecoveryCodes | null>(null);
  const [notice, setNotice] = useState("");
  const st = status.data;

  const back = () => setView("idle");
  const open = (v: View) => {
    setNotice("");
    setView(v);
  };

  let body;
  if (codes) {
    body = (
      <RecoveryCodesPanel
        codes={codes.recovery_codes}
        warning={codes.warning}
        username={session?.user.username}
        doneLabel="Done"
        onDone={() => {
          setCodes(null);
          status.reload();
        }}
      />
    );
  } else if (view === "enroll") {
    body = (
      <MfaEnrollmentPanel
        start={() => api.mfaEnrollStart()}
        confirm={async (code) => {
          const r = await confirmMfaEnrollment(code);
          setView("idle");
          setCodes(r);
          setNotice("Two-factor authentication is on. Your other sessions were signed out.");
          status.reload();
        }}
        onCancel={back}
        intro={<p className="text-sm text-slate-700">You will need an authenticator app on your phone or computer.</p>}
      />
    );
  } else if (view === "regenerate") {
    body = (
      <RegenerateForm
        onCancel={back}
        onDone={(r) => {
          setView("idle");
          setCodes(r);
          setNotice("New recovery codes generated; the previous ones no longer work.");
        }}
      />
    );
  } else if (view === "disable") {
    body = (
      <DisableForm
        onCancel={back}
        onDone={() => {
          setView("idle");
          setNotice("Two-factor authentication is off. Your other sessions were signed out.");
          status.reload();
        }}
      />
    );
  } else if (st) {
    body = st.enabled ? (
      <div className="space-y-3">
        <div className="flex flex-wrap gap-2">
          <Button onClick={() => open("regenerate")}>Regenerate recovery codes</Button>
          {!st.required_by_policy ? (
            <Button variant="danger" onClick={() => open("disable")}>
              Turn off…
            </Button>
          ) : null}
        </div>
        {st.required_by_policy ? (
          <p className="text-sm text-slate-700">
            Your workspace requires two-factor authentication for your role, so it cannot be turned off. If you lose your authenticator, use a
            recovery code or ask an admin to reset it.
          </p>
        ) : null}
      </div>
    ) : (
      <div className="space-y-3">
        <p className="text-sm text-slate-700">
          Protect your account with a code from an authenticator app in addition to your password.
          {st.required_by_policy ? " Your workspace requires it for your role: you will be asked to set it up at your next sign-in." : ""}
        </p>
        <Button variant="primary" onClick={() => open("enroll")}>
          Turn on two-factor authentication
        </Button>
      </div>
    );
  }

  return (
    <Card title="Two-factor authentication">
      <div className="space-y-3">
        {status.loading && !st ? <Loading /> : null}
        <ErrorNotice error={status.error} title="Could not load two-factor status" />
        {st ? (
          <KeyValue
            items={[
              ["Status", st.enabled ? <StatusBadge status="live" label="on" /> : <StatusBadge status="cancelled" label="off" />],
              ...(st.enabled
                ? ([
                    ["Turned on", formatTime(st.enabled_at)],
                    [
                      "Recovery codes left",
                      <span className={st.recovery_codes_left <= LOW_RECOVERY_CODES ? "font-semibold text-amber-900" : undefined}>
                        {st.recovery_codes_left}
                        {st.recovery_codes_left <= LOW_RECOVERY_CODES ? " (running low: generate new ones)" : ""}
                      </span>,
                    ],
                  ] as [string, ReactNode][])
                : []),
              ["Required by workspace", st.required_by_policy ? "yes" : "no"],
            ]}
          />
        ) : null}
        {body}
        <LiveStatus>{notice}</LiveStatus>
      </div>
    </Card>
  );
}
