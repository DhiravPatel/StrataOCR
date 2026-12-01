// Two-factor authentication (TOTP) building blocks shared by the sign-in page and Settings.
//
// Security notes:
// - The authenticator secret, the otpauth:// URI and recovery codes are server responses that are shown once. They
//   live in component state only (never in storage, URLs or logs) and are dropped when the panel is closed.
// - No QR code: Studio adds no dependencies for it. The secret is shown for manual entry and the otpauth:// URI is
//   offered as a link, which authenticator apps on the same device can open.
import { useId, useState, type FormEvent, type ReactNode } from "react";
import type { MfaEnrollment } from "../api/types";
import { downloadBlob } from "../lib/format";
import { Button, CopyButton, ErrorNotice, LiveStatus } from "./ui";

const FIELD = "mt-1 w-full rounded-md border border-slate-400 px-3 py-2 text-sm focus:border-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-700";

/** "JBSWY3DPEHPK3PXP" -> "JBSW Y3DP EHPK 3PXP" (display only; copy the raw value). */
export function groupSecret(secret: string): string {
  return (secret.replace(/\s+/g, "").match(/.{1,4}/g) ?? []).join(" ");
}

/** Server warnings are lower-case phrases ("shown once; …"): capitalize and end with a period. */
function asSentence(w: string): string {
  const t = w.trim();
  if (!t) return "";
  const c = t.charAt(0).toUpperCase() + t.slice(1);
  return /[.!?]$/.test(c) ? c : `${c}.`;
}

/** Accept only otpauth:// URIs as link targets; anything else is shown as text. */
function isOtpauthUri(uri: string): boolean {
  return /^otpauth:\/\/totp\//i.test(uri);
}

/**
 * One input for a second-factor code. With `allowRecovery`, a "Use a recovery code" toggle switches the label, hint
 * and keyboard; the value goes to the same field either way (the server tells the two formats apart).
 */
export function CodeField({
  value,
  onChange,
  allowRecovery = false,
  label = "Authentication code",
  disabled,
}: {
  value: string;
  onChange: (v: string) => void;
  allowRecovery?: boolean;
  label?: string;
  disabled?: boolean;
}) {
  const [recovery, setRecovery] = useState(false);
  const id = useId();
  const helpId = useId();
  return (
    <div>
      <label htmlFor={id} className="block text-sm font-medium text-slate-800">
        {recovery ? "Recovery code" : label}
      </label>
      <input
        id={id}
        name="one-time-code"
        type="text"
        autoComplete="one-time-code"
        autoCapitalize="none"
        spellCheck={false}
        inputMode={recovery ? "text" : "numeric"}
        maxLength={64}
        aria-describedby={helpId}
        disabled={disabled}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={recovery ? "abcd-efgh-ijkl-mnop" : "123456"}
        className={`${FIELD} font-mono tracking-wider`}
      />
      <p id={helpId} className="mt-1 text-xs text-slate-600">
        {recovery
          ? "Enter one of the recovery codes you saved when you set up two-factor authentication. Each code works once."
          : allowRecovery
            ? "Enter the 6-digit code from your authenticator app, or a recovery code if you lost your device."
            : "Enter the 6-digit code from your authenticator app."}
      </p>
      {allowRecovery ? (
        <Button variant="ghost" className="mt-1 px-0 text-blue-800 underline" onClick={() => setRecovery(!recovery)}>
          {recovery ? "Use an authenticator code" : "Use a recovery code"}
        </Button>
      ) : null}
    </div>
  );
}

/**
 * Enroll an authenticator: a button starts enrollment (no request on mount, so a re-render never replaces the secret
 * the user is typing into their app), then the secret and a code form are shown. `confirm` throws to keep the form.
 */
export function MfaEnrollmentPanel({
  start,
  confirm,
  onCancel,
  startLabel = "Set up authenticator",
  cancelLabel = "Cancel",
  intro,
}: {
  start: () => Promise<MfaEnrollment>;
  confirm: (code: string) => Promise<void>;
  onCancel: () => void;
  startLabel?: string;
  cancelLabel?: string;
  intro?: ReactNode;
}) {
  const [enrollment, setEnrollment] = useState<MfaEnrollment | null>(null);
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const secretId = useId();
  const uriId = useId();

  async function onStart() {
    setBusy(true);
    setError(null);
    try {
      setEnrollment(await start());
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  async function onConfirm(e: FormEvent) {
    e.preventDefault();
    const c = code.trim();
    setCode("");
    setError(null);
    setBusy(true);
    try {
      await confirm(c);
      setEnrollment(null); // drop the secret from memory
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  if (!enrollment) {
    return (
      <div className="space-y-3">
        {intro}
        <div className="flex flex-wrap gap-2">
          <Button variant="primary" onClick={() => void onStart()} disabled={busy}>
            {busy ? "Starting…" : startLabel}
          </Button>
          <Button onClick={onCancel} disabled={busy}>
            {cancelLabel}
          </Button>
        </div>
        <ErrorNotice error={error} title="Could not start two-factor setup" />
      </div>
    );
  }

  return (
    <form className="space-y-3" onSubmit={onConfirm} aria-label="Confirm authenticator" noValidate>
      <ol className="list-decimal space-y-1 pl-5 text-sm text-slate-800">
        <li>Open an authenticator app (any app that supports time-based one-time codes).</li>
        <li>Add an account by entering the setup key below, or open the setup link on this device.</li>
        <li>Enter the {enrollment.digits}-digit code the app shows (it changes every {enrollment.period} seconds).</li>
      </ol>
      <div>
        <p id={secretId} className="text-sm font-medium text-slate-800">
          Setup key
        </p>
        <div className="mt-1 flex flex-wrap items-center gap-2">
          <code aria-labelledby={secretId} className="select-all break-all rounded bg-slate-100 px-2 py-1 font-mono text-base tracking-wider text-slate-900">
            {groupSecret(enrollment.secret)}
          </code>
          <CopyButton text={enrollment.secret.replace(/\s+/g, "")} label="Copy setup key" />
        </div>
      </div>
      <div>
        <p id={uriId} className="text-sm font-medium text-slate-800">
          Setup link
        </p>
        {isOtpauthUri(enrollment.otpauth_uri) ? (
          <a aria-describedby={uriId} href={enrollment.otpauth_uri} className="mt-1 block break-all font-mono text-xs text-blue-800 underline">
            {enrollment.otpauth_uri}
          </a>
        ) : (
          <p className="mt-1 break-all font-mono text-xs">{enrollment.otpauth_uri}</p>
        )}
      </div>
      <p className="rounded-md bg-amber-50 p-2 text-xs text-amber-950">
        {asSentence(enrollment.warning)} Studio does not keep this key; anyone who sees it can generate your codes.
      </p>
      <CodeField value={code} onChange={setCode} label={`${enrollment.digits}-digit code from the app`} disabled={busy} />
      <div className="flex flex-wrap gap-2">
        <Button type="submit" variant="primary" disabled={busy || !code.trim()}>
          {busy ? "Verifying…" : "Verify and turn on"}
        </Button>
        <Button
          onClick={() => {
            setEnrollment(null);
            onCancel();
          }}
          disabled={busy}
        >
          {cancelLabel}
        </Button>
      </div>
      <ErrorNotice error={error} title="Could not verify the code" />
    </form>
  );
}

/** Recovery codes shown once: copy, download as .txt, and an acknowledgement before continuing. */
export function RecoveryCodesPanel({
  codes,
  warning,
  username,
  onDone,
  doneLabel = "Continue",
}: {
  codes: string[];
  warning: string;
  username?: string;
  onDone: () => Promise<void> | void;
  doneLabel?: string;
}) {
  const [saved, setSaved] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [notice, setNotice] = useState("");
  const titleId = useId();
  const checkId = useId();
  const text = codes.join("\n");

  function onDownload() {
    const header = `StrataOCR recovery codes${username ? ` for ${username}` : ""}\nEach code can be used once instead of an authenticator code.\n\n`;
    try {
      downloadBlob(new Blob([`${header}${text}\n`], { type: "text/plain;charset=utf-8" }), "strataocr-recovery-codes.txt");
      setNotice("Downloaded strataocr-recovery-codes.txt");
    } catch {
      setNotice("Download failed; copy the codes instead");
    }
  }

  async function onContinue() {
    setBusy(true);
    setError(null);
    try {
      await onDone();
    } catch (err) {
      setError(err);
      setBusy(false);
    }
  }

  return (
    <section aria-labelledby={titleId} className="space-y-3 rounded-md border-2 border-amber-500 bg-amber-50 p-3 text-sm">
      <h2 id={titleId} className="text-base font-semibold text-slate-900">
        Save your recovery codes
      </h2>
      <p role="alert">
        {asSentence(warning)} Each code signs you in once if you lose your authenticator. Studio does not keep them and cannot show them again.
      </p>
      <ol aria-label="Recovery codes" className="grid grid-cols-2 gap-x-6 gap-y-1 rounded bg-white p-3 font-mono text-sm text-slate-900">
        {codes.map((c, i) => (
          <li key={`${i}-${c}`}>{c}</li>
        ))}
      </ol>
      <div className="flex flex-wrap items-center gap-2">
        <CopyButton text={text} label="Copy codes" />
        <Button onClick={onDownload}>Download .txt</Button>
      </div>
      <LiveStatus>{notice}</LiveStatus>
      <div className="flex items-center gap-2">
        <input id={checkId} type="checkbox" checked={saved} onChange={(e) => setSaved(e.target.checked)} className="h-4 w-4" />
        <label htmlFor={checkId} className="text-sm font-medium">
          I have saved these codes
        </label>
      </div>
      <Button variant="primary" disabled={!saved || busy} onClick={() => void onContinue()}>
        {busy ? "Working…" : doneLabel}
      </Button>
      <ErrorNotice error={error} />
    </section>
  );
}
