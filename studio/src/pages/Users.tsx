// Settings sections for password accounts: "Your account" (change your own password, session mode only)
// and "Users" (admin: create, change role, disable/enable, reset password, reset MFA, workspace MFA policy).
// Passwords are never stored: form fields are cleared after every submit, and a server-generated one-time
// password is held only in component state until the admin hides it or leaves the page.
import { useId, useState, type FormEvent } from "react";
import type { MfaPolicyValue, Role, UserInfo } from "../api/types";
import { useApi, useAuth } from "../lib/auth";
import { useAsync } from "../lib/hooks";
import { formatTime } from "../lib/format";
import { Button, Card, ConfirmDialog, CopyButton, ErrorNotice, Loading, LiveStatus, StatusBadge } from "../components/ui";

const ROLES: Role[] = ["readonly", "reviewer", "operator", "admin"];
export const PASSWORD_MIN = 12;
export const PASSWORD_MAX = 256;
const USERNAME_RE = /^[a-z0-9][a-z0-9_.@-]{1,63}$/;
const FIELD = "mt-1 rounded border border-slate-400 px-2 py-1 text-sm";

/** Client-side mirror of the server's password policy (the server remains the authority). */
export function passwordProblem(pw: string, username?: string): string | null {
  if (pw.length < PASSWORD_MIN) return `The new password must be at least ${PASSWORD_MIN} characters.`;
  if (pw.length > PASSWORD_MAX) return `The new password must be at most ${PASSWORD_MAX} characters.`;
  if (username && pw.toLowerCase() === username.toLowerCase()) return "The new password must not equal the username.";
  if (new Set(pw).size < 4) return "The new password is too repetitive.";
  return null;
}

// ------------------------------------------------------------------ your account
export function AccountSettings() {
  const { changePassword, session } = useAuth();
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [confirm, setConfirm] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [notice, setNotice] = useState("");
  const curId = useId();
  const newId = useId();
  const confId = useId();
  const helpId = useId();

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    const [cur, pw, pw2] = [current, next, confirm];
    // Never keep passwords in state longer than needed.
    setCurrent("");
    setNext("");
    setConfirm("");
    setError(null);
    setNotice("");
    const p = pw !== pw2 ? "The new passwords do not match." : passwordProblem(pw, session?.user.username);
    setProblem(p);
    if (p) return;
    setBusy(true);
    try {
      await changePassword(cur, pw);
      setNotice("Password changed. Your other sessions were signed out.");
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card title="Your account">
      <form onSubmit={onSubmit} className="space-y-3" aria-label="Change password" noValidate>
        <p className="text-sm text-slate-700">
          Signed in as <strong>{session?.user.username ?? "—"}</strong>. Changing your password signs out all your other sessions.
        </p>
        <div>
          <label htmlFor={curId} className="block text-sm font-medium">
            Current password
          </label>
          <input id={curId} type="password" autoComplete="current-password" value={current} onChange={(e) => setCurrent(e.target.value)} className={`${FIELD} w-full`} />
        </div>
        <div>
          <label htmlFor={newId} className="block text-sm font-medium">
            New password
          </label>
          <input
            id={newId}
            type="password"
            autoComplete="new-password"
            aria-describedby={helpId}
            value={next}
            onChange={(e) => setNext(e.target.value)}
            className={`${FIELD} w-full`}
          />
          <p id={helpId} className="mt-1 text-xs text-slate-600">
            {PASSWORD_MIN}–{PASSWORD_MAX} characters, not your username, not repetitive. A long passphrase is best.
          </p>
        </div>
        <div>
          <label htmlFor={confId} className="block text-sm font-medium">
            Confirm new password
          </label>
          <input id={confId} type="password" autoComplete="new-password" value={confirm} onChange={(e) => setConfirm(e.target.value)} className={`${FIELD} w-full`} />
        </div>
        <Button type="submit" variant="primary" disabled={busy || !current || !next || !confirm}>
          {busy ? "Changing…" : "Change password"}
        </Button>
        {problem ? (
          <p role="alert" className="rounded-md border border-red-300 bg-red-50 p-2 text-sm text-red-900">
            {problem}
          </p>
        ) : null}
        <ErrorNotice error={error} title="Could not change password" />
        <LiveStatus>{notice}</LiveStatus>
      </form>
    </Card>
  );
}

// ------------------------------------------------------------------ user management (users:manage)
interface OneTime {
  username: string;
  password: string;
  warning: string;
  what: "created" | "reset";
}

type Pending =
  | { kind: "role"; user: UserInfo; role: Role }
  | { kind: "disable"; user: UserInfo }
  | { kind: "enable"; user: UserInfo }
  | { kind: "reset"; user: UserInfo }
  | { kind: "mfa_reset"; user: UserInfo };

const MFA_POLICY_LABELS: Record<MfaPolicyValue, string> = {
  none: "Nobody (optional for everyone)",
  admin: "Admins",
  all: "Everyone",
};

/** Workspace policy: which roles must use two-factor authentication. */
function MfaPolicyForm() {
  const api = useApi();
  const policy = useAsync((s) => api.mfaPolicy(s), [api]);
  const [choice, setChoice] = useState<MfaPolicyValue | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [notice, setNotice] = useState("");
  const selectId = useId();
  const helpId = useId();
  const current = policy.data?.require_mfa_for;
  const selected = choice ?? current ?? "none";
  const choices = policy.data?.choices ?? (["none", "admin", "all"] as MfaPolicyValue[]);

  async function onSave(e: FormEvent) {
    e.preventDefault();
    setSaving(true);
    setError(null);
    setNotice("");
    try {
      const r = await api.setMfaPolicy(selected);
      setChoice(null);
      policy.reload();
      setNotice(`Two-factor authentication is now required for: ${MFA_POLICY_LABELS[r.require_mfa_for] ?? r.require_mfa_for}.`);
    } catch (err) {
      setError(err);
    } finally {
      setSaving(false);
    }
  }

  return (
    <form onSubmit={onSave} aria-label="Two-factor policy" className="mb-4 space-y-2 border-b border-slate-200 pb-4" noValidate>
      {policy.loading && !policy.data ? <Loading label="Loading two-factor policy…" /> : null}
      <ErrorNotice error={policy.error} title="Could not load the two-factor policy" />
      {policy.data ? (
        <div className="flex flex-wrap items-end gap-3">
          <div>
            <label htmlFor={selectId} className="block text-sm font-medium">
              Require two-factor authentication for
            </label>
            <select
              id={selectId}
              aria-describedby={helpId}
              value={selected}
              onChange={(e) => {
                setNotice("");
                setChoice(e.target.value as MfaPolicyValue);
              }}
              className={FIELD}
            >
              {choices.map((c) => (
                <option key={c} value={c}>
                  {MFA_POLICY_LABELS[c] ?? c}
                </option>
              ))}
            </select>
          </div>
          <Button type="submit" variant="primary" disabled={saving || selected === current}>
            {saving ? "Saving…" : "Save policy"}
          </Button>
        </div>
      ) : null}
      <p id={helpId} className="text-xs text-slate-600">
        Covered users without two-factor authentication must set it up at their next sign-in (including you). Sessions that are already open
        continue until they expire.
      </p>
      <ErrorNotice error={error} title="Could not change the two-factor policy" />
      <LiveStatus>{notice}</LiveStatus>
    </form>
  );
}

function isLocked(u: UserInfo): boolean {
  return !!u.locked_until && new Date(u.locked_until).getTime() > Date.now();
}

function OneTimePasswordPanel({ value, onHide }: { value: OneTime; onHide: () => void }) {
  const id = useId();
  return (
    <div role="alert" className="mt-3 rounded-md border-2 border-amber-500 bg-amber-50 p-3 text-sm">
      <p className="font-semibold">
        {value.what === "created" ? "User" : "New password for"} “{value.username}” {value.what === "created" ? "created" : "set"} — one-time password shown once.
      </p>
      <p className="mt-1">{value.warning}</p>
      <p className="mt-1">It is not stored by Studio and cannot be shown again. Ask the user to change it after signing in.</p>
      <label htmlFor={id} className="mt-2 block text-xs font-medium">
        One-time password
      </label>
      <div className="mt-1 flex flex-wrap items-center gap-2">
        <input id={id} readOnly value={value.password} className="w-full max-w-md rounded border border-slate-400 bg-white px-2 py-1 font-mono text-xs" onFocus={(e) => e.currentTarget.select()} />
        <CopyButton text={value.password} />
        <Button variant="ghost" onClick={onHide}>
          I have shared it — hide
        </Button>
      </div>
    </div>
  );
}

export function UserManagement() {
  const api = useApi();
  const { identity } = useAuth();
  const users = useAsync((s) => api.listUsers(s), [api]);
  const [username, setUsername] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [role, setRole] = useState<Role>("readonly");
  const [initialPw, setInitialPw] = useState("");
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<unknown>(null);
  const [createProblem, setCreateProblem] = useState<string | null>(null);
  const [oneTime, setOneTime] = useState<OneTime | null>(null);
  const [pending, setPending] = useState<Pending | null>(null);
  const [acting, setActing] = useState(false);
  const [actionError, setActionError] = useState<unknown>(null);
  const [notice, setNotice] = useState("");
  const userId = useId();
  const nameId = useId();
  const roleId = useId();
  const pwId = useId();
  const pwHelpId = useId();
  const userHelpId = useId();

  async function onCreate(e: FormEvent) {
    e.preventDefault();
    const u = username.trim().toLowerCase();
    const pw = initialPw;
    setInitialPw("");
    setCreateError(null);
    setNotice("");
    setOneTime(null);
    let problem: string | null = null;
    if (!USERNAME_RE.test(u)) problem = "Username: 2–64 characters, lowercase letters, digits and _ . @ - (starting with a letter or digit).";
    else if (pw) problem = passwordProblem(pw, u);
    setCreateProblem(problem);
    if (problem) return;
    setCreating(true);
    try {
      const created = await api.createUser({
        username: u,
        role,
        ...(displayName.trim() ? { display_name: displayName.trim() } : {}),
        ...(pw ? { password: pw } : {}),
      });
      if (created.password) {
        setOneTime({ username: created.username, password: created.password, warning: created.warning ?? "", what: "created" });
      } else {
        setNotice(`Created user ${created.username} (${created.role}).`);
      }
      setUsername("");
      setDisplayName("");
      users.reload();
    } catch (err) {
      setCreateError(err);
    } finally {
      setCreating(false);
    }
  }

  async function onConfirm() {
    if (!pending) return;
    setActing(true);
    setActionError(null);
    setNotice("");
    const u = pending.user;
    try {
      if (pending.kind === "role") {
        await api.updateUser(u.id, { role: pending.role });
        setNotice(`${u.username} is now ${pending.role}.`);
      } else if (pending.kind === "disable" || pending.kind === "enable") {
        await api.updateUser(u.id, { disabled: pending.kind === "disable" });
        setNotice(`${u.username} ${pending.kind === "disable" ? "disabled; their sessions were signed out" : "enabled"}.`);
      } else if (pending.kind === "mfa_reset") {
        const r = await api.resetUserMfa(u.id);
        setNotice(`Two-factor authentication reset for ${u.username}; ${r.sessions_revoked} session(s) signed out.`);
      } else {
        const r = await api.resetUserPassword(u.id);
        if (r.password) setOneTime({ username: r.username, password: r.password, warning: r.warning ?? "", what: "reset" });
        setNotice(`Password reset for ${u.username}; ${r.sessions_revoked} session(s) signed out.`);
      }
      setPending(null);
      users.reload();
    } catch (err) {
      setActionError(err);
    } finally {
      setActing(false);
    }
  }

  const dialog = pending
    ? {
        role: { title: "Change role?", label: "Change role" },
        disable: { title: "Disable user?", label: "Disable" },
        enable: { title: "Enable user?", label: "Enable" },
        reset: { title: "Reset password?", label: "Reset password" },
        mfa_reset: { title: "Reset two-factor authentication?", label: "Reset MFA" },
      }[pending.kind]
    : { title: "", label: "" };

  return (
    <Card title="Users (password sign-in)" className="xl:col-span-2">
      <MfaPolicyForm />
      <form onSubmit={onCreate} aria-label="Create user" className="flex flex-wrap items-end gap-3" noValidate>
        <div>
          <label htmlFor={userId} className="block text-sm font-medium">
            Username
          </label>
          <input
            id={userId}
            value={username}
            maxLength={64}
            autoComplete="off"
            autoCapitalize="none"
            spellCheck={false}
            aria-describedby={userHelpId}
            onChange={(e) => setUsername(e.target.value)}
            className={FIELD}
          />
          <p id={userHelpId} className="sr-only">
            2 to 64 characters: lowercase letters, digits, underscore, dot, at sign or hyphen
          </p>
        </div>
        <div>
          <label htmlFor={nameId} className="block text-sm font-medium">
            Display name (optional)
          </label>
          <input id={nameId} value={displayName} maxLength={100} onChange={(e) => setDisplayName(e.target.value)} className={FIELD} />
        </div>
        <div>
          <label htmlFor={roleId} className="block text-sm font-medium">
            Role
          </label>
          <select id={roleId} value={role} onChange={(e) => setRole(e.target.value as Role)} className={FIELD}>
            {ROLES.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
        </div>
        <div>
          <label htmlFor={pwId} className="block text-sm font-medium">
            Initial password (optional)
          </label>
          <input id={pwId} type="password" autoComplete="new-password" aria-describedby={pwHelpId} value={initialPw} onChange={(e) => setInitialPw(e.target.value)} className={FIELD} />
          <p id={pwHelpId} className="mt-0.5 text-xs text-slate-600">
            Leave empty to generate a one-time password.
          </p>
        </div>
        <Button type="submit" variant="primary" disabled={creating || !username.trim()}>
          {creating ? "Creating…" : "Create user"}
        </Button>
      </form>
      <div className="mt-2 space-y-2">
        {createProblem ? (
          <p role="alert" className="rounded-md border border-red-300 bg-red-50 p-2 text-sm text-red-900">
            {createProblem}
          </p>
        ) : null}
        <ErrorNotice error={createError} title="Could not create user" />
      </div>
      {oneTime ? <OneTimePasswordPanel value={oneTime} onHide={() => setOneTime(null)} /> : null}
      <div className="mt-2">
        <LiveStatus>{notice}</LiveStatus>
      </div>

      <div className="mt-3 overflow-x-auto">
        {users.loading && !users.data ? <Loading /> : null}
        <ErrorNotice error={users.error} title="Could not load users" />
        {users.data ? (
          users.data.length === 0 ? (
            <p className="text-sm text-slate-700">No users yet.</p>
          ) : (
            <table className="w-full text-left text-sm">
              <caption className="sr-only">Users</caption>
              <thead className="text-slate-600">
                <tr>
                  <th scope="col" className="py-1 pr-2">Username</th>
                  <th scope="col" className="py-1 pr-2">Display name</th>
                  <th scope="col" className="py-1 pr-2">Role</th>
                  <th scope="col" className="py-1 pr-2">State</th>
                  <th scope="col" className="py-1 pr-2">MFA</th>
                  <th scope="col" className="py-1 pr-2">Last sign-in</th>
                  <th scope="col" className="py-1 pr-2">Password changed</th>
                  <th scope="col" className="py-1"><span className="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody>
                {users.data.map((u) => {
                  const self = !!identity?.user_id && u.id === identity.user_id;
                  return (
                    <tr key={u.id} className="border-t border-slate-100">
                      <td className="py-1 pr-2 font-mono text-xs">
                        {u.username} {self ? <span className="font-sans text-xs text-slate-600">(you)</span> : null}
                      </td>
                      <td className="py-1 pr-2">{u.display_name}</td>
                      <td className="py-1 pr-2">
                        <select
                          aria-label={`Role for ${u.username}`}
                          value={u.role}
                          disabled={self}
                          title={self ? "You cannot change your own role" : undefined}
                          onChange={(e) => {
                            setActionError(null);
                            setPending({ kind: "role", user: u, role: e.target.value as Role });
                          }}
                          className="rounded border border-slate-400 px-1 py-0.5 text-sm"
                        >
                          {ROLES.map((r) => (
                            <option key={r} value={r}>
                              {r}
                            </option>
                          ))}
                        </select>
                      </td>
                      <td className="py-1 pr-2">
                        {!u.active ? (
                          <StatusBadge status="revoked" label="disabled" />
                        ) : isLocked(u) ? (
                          <StatusBadge status="failed" label="locked" />
                        ) : (
                          <StatusBadge status="live" label="active" />
                        )}
                      </td>
                      <td className="py-1 pr-2">
                        {u.mfa_enabled ? (
                          <StatusBadge status="live" label="enabled" />
                        ) : (
                          <>
                            <span aria-hidden="true">—</span>
                            <span className="sr-only">not enabled</span>
                          </>
                        )}
                      </td>
                      <td className="py-1 pr-2 text-xs">{formatTime(u.last_login_at)}</td>
                      <td className="py-1 pr-2 text-xs">{formatTime(u.password_changed_at)}</td>
                      <td className="whitespace-nowrap py-1">
                        {!self ? (
                          <Button
                            variant="ghost"
                            aria-label={`${u.active ? "Disable" : "Enable"} user ${u.username}`}
                            onClick={() => {
                              setActionError(null);
                              setPending({ kind: u.active ? "disable" : "enable", user: u });
                            }}
                          >
                            {u.active ? "Disable" : "Enable"}
                          </Button>
                        ) : null}
                        <Button
                          variant="ghost"
                          aria-label={`Reset password for ${u.username}`}
                          onClick={() => {
                            setActionError(null);
                            setPending({ kind: "reset", user: u });
                          }}
                        >
                          Reset password
                        </Button>
                        {!self && u.mfa_enabled ? (
                          <Button
                            variant="ghost"
                            aria-label={`Reset MFA for ${u.username}`}
                            onClick={() => {
                              setActionError(null);
                              setPending({ kind: "mfa_reset", user: u });
                            }}
                          >
                            Reset MFA
                          </Button>
                        ) : null}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )
        ) : null}
      </div>
      <ConfirmDialog
        open={!!pending}
        title={dialog.title}
        confirmLabel={dialog.label}
        busy={acting}
        onConfirm={() => void onConfirm()}
        onCancel={() => {
          setPending(null);
          setActionError(null);
        }}
      >
        {pending?.kind === "role" ? (
          <p>
            Change <strong>{pending.user.username}</strong> from {pending.user.role} to <strong>{pending.role}</strong>? It applies to their next request.
          </p>
        ) : pending?.kind === "disable" ? (
          <p>
            <strong>{pending.user.username}</strong> will be signed out everywhere and will not be able to sign in until re-enabled.
          </p>
        ) : pending?.kind === "enable" ? (
          <p>
            <strong>{pending.user.username}</strong> will be able to sign in again.
          </p>
        ) : pending?.kind === "reset" ? (
          <p>
            A new one-time password will be generated for <strong>{pending.user.username}</strong> and all their sessions will be signed out
            {pending.user.id === identity?.user_id ? " (including this one: you will need to sign in again)" : ""}.
          </p>
        ) : pending?.kind === "mfa_reset" ? (
          <p>
            The authenticator and recovery codes of <strong>{pending.user.username}</strong> will be removed and all their sessions signed out.
            Do this only after confirming their identity (for example, a lost device). If the workspace policy requires two-factor
            authentication, they set it up again at their next sign-in.
          </p>
        ) : null}
        <div className="mt-2">
          <ErrorNotice error={actionError} title="Action failed" />
        </div>
      </ConfirmDialog>
    </Card>
  );
}
