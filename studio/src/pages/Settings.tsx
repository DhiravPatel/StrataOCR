import { useId, useState, type FormEvent } from "react";
import type { ApiKeyInfo, CreatedApiKey, Role } from "../api/types";
import { AccountSettings, UserManagement } from "./Users";
import { TwoFactorSettings } from "./TwoFactor";
import { useApi, useAuth } from "../lib/auth";
import { useAsync } from "../lib/hooks";
import { formatBytes, formatTime } from "../lib/format";
import { Button, Card, ConfirmDialog, CopyButton, ErrorNotice, KeyValue, Loading, PageHeader, StatusBadge } from "../components/ui";

const ROLES: Role[] = ["readonly", "reviewer", "operator", "admin"];

function KeyManagement() {
  const api = useApi();
  const { identity, signOut } = useAuth();
  const keys = useAsync((s) => api.listKeys(s), [api]);
  const [name, setName] = useState("");
  const [role, setRole] = useState<Role>("readonly");
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<unknown>(null);
  const [created, setCreated] = useState<CreatedApiKey | null>(null);
  const [toRevoke, setToRevoke] = useState<ApiKeyInfo | null>(null);
  const [revoking, setRevoking] = useState(false);
  const [revokeError, setRevokeError] = useState<unknown>(null);
  const nameId = useId();
  const roleId = useId();
  const rawId = useId();

  async function onCreate(e: FormEvent) {
    e.preventDefault();
    setCreating(true);
    setCreateError(null);
    setCreated(null);
    try {
      const k = await api.createKey(name.trim(), role);
      setCreated(k);
      setName("");
      keys.reload();
    } catch (err) {
      setCreateError(err);
    } finally {
      setCreating(false);
    }
  }

  async function onRevoke() {
    if (!toRevoke) return;
    setRevoking(true);
    setRevokeError(null);
    try {
      await api.revokeKey(toRevoke.id);
      if (toRevoke.id === identity?.key_id) {
        void signOut();
        return;
      }
      setToRevoke(null);
      keys.reload();
    } catch (err) {
      setRevokeError(err);
    } finally {
      setRevoking(false);
    }
  }

  return (
    <Card title="API keys (this workspace)" className="xl:col-span-2">
      <form onSubmit={onCreate} className="flex flex-wrap items-end gap-3">
        <div>
          <label htmlFor={nameId} className="block text-sm font-medium">
            Name
          </label>
          <input
            id={nameId}
            required
            maxLength={100}
            value={name}
            onChange={(e) => setName(e.target.value)}
            className="mt-1 rounded border border-slate-400 px-2 py-1 text-sm"
          />
        </div>
        <div>
          <label htmlFor={roleId} className="block text-sm font-medium">
            Role
          </label>
          <select id={roleId} value={role} onChange={(e) => setRole(e.target.value as Role)} className="mt-1 rounded border border-slate-400 px-2 py-1 text-sm">
            {ROLES.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
        </div>
        <Button type="submit" variant="primary" disabled={creating || !name.trim()}>
          {creating ? "Creating…" : "Create key"}
        </Button>
      </form>
      <div className="mt-2">
        <ErrorNotice error={createError} title="Could not create key" />
      </div>
      {created ? (
        <div role="alert" className="mt-3 rounded-md border-2 border-amber-500 bg-amber-50 p-3 text-sm">
          <p className="font-semibold">New {created.role} key “{created.name}” — shown once.</p>
          <p className="mt-1">{created.warning}</p>
          <label htmlFor={rawId} className="mt-2 block text-xs font-medium">
            Raw key
          </label>
          <div className="mt-1 flex flex-wrap items-center gap-2">
            <input id={rawId} readOnly value={created.key} className="w-full max-w-xl rounded border border-slate-400 bg-white px-2 py-1 font-mono text-xs" onFocus={(e) => e.currentTarget.select()} />
            <CopyButton text={created.key} />
            <Button variant="ghost" onClick={() => setCreated(null)}>
              I have stored it — hide
            </Button>
          </div>
        </div>
      ) : null}

      <div className="mt-4">
        {keys.loading && !keys.data ? <Loading /> : null}
        <ErrorNotice error={keys.error} />
        {keys.data ? (
          <table className="w-full text-left text-sm">
            <caption className="sr-only">API keys</caption>
            <thead className="text-slate-600">
              <tr>
                <th scope="col" className="py-1 pr-2">Name</th>
                <th scope="col" className="py-1 pr-2">Role</th>
                <th scope="col" className="py-1 pr-2">Prefix</th>
                <th scope="col" className="py-1 pr-2">Created</th>
                <th scope="col" className="py-1 pr-2">Last used</th>
                <th scope="col" className="py-1 pr-2">State</th>
                <th scope="col" className="py-1"><span className="sr-only">Actions</span></th>
              </tr>
            </thead>
            <tbody>
              {keys.data.map((k) => (
                <tr key={k.id} className="border-t border-slate-100">
                  <td className="py-1 pr-2">
                    {k.name} {k.id === identity?.key_id ? <span className="text-xs text-slate-600">(this session)</span> : null}
                  </td>
                  <td className="py-1 pr-2">{k.role}</td>
                  <td className="py-1 pr-2 font-mono text-xs">{k.prefix}…</td>
                  <td className="py-1 pr-2 text-xs">{formatTime(k.created_at)}</td>
                  <td className="py-1 pr-2 text-xs">{formatTime(k.last_used_at)}</td>
                  <td className="py-1 pr-2">{k.revoked_at ? <StatusBadge status="revoked" /> : <StatusBadge status="live" label="active" />}</td>
                  <td className="py-1">
                    {!k.revoked_at ? (
                      <Button variant="ghost" onClick={() => setToRevoke(k)} aria-label={`Revoke key ${k.name}`}>
                        Revoke
                      </Button>
                    ) : null}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : null}
      </div>
      <ConfirmDialog
        open={!!toRevoke}
        title="Revoke API key?"
        confirmLabel="Revoke"
        busy={revoking}
        onConfirm={() => void onRevoke()}
        onCancel={() => {
          setToRevoke(null);
          setRevokeError(null);
        }}
      >
        <p>
          Key <strong>{toRevoke?.name}</strong> ({toRevoke?.role}) will stop working immediately.
          {toRevoke?.id === identity?.key_id ? " This is the key you are signed in with; you will be signed out." : ""}
        </p>
        <div className="mt-2">
          <ErrorNotice error={revokeError} title="Revoke failed" />
        </div>
      </ConfirmDialog>
    </Card>
  );
}

export function Settings() {
  const { identity, capabilities, signOut, mode, session, can } = useAuth();
  const l = capabilities?.limits;
  return (
    <>
      <PageHeader title="Settings" actions={<Button onClick={() => void signOut()}>Sign out</Button>} />
      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Current session">
          {identity && mode === "session" ? (
            <KeyValue
              items={[
                ["User", session ? `${session.user.display_name} (${session.user.username})` : identity.name],
                ["User id", <span className="font-mono text-xs">{identity.user_id ?? "—"}</span>],
                ["Role", <strong>{identity.role}</strong>],
                ["Permissions", identity.permissions.join(", ")],
                ["Session expires", session ? formatTime(session.expires_at) : "—"],
                ["Idle timeout", session ? `${Math.round(session.idle_timeout_s / 60)} min` : "—"],
                ["Credentials", "HttpOnly session cookie (not readable by this page); CSRF token held in memory only"],
              ]}
            />
          ) : identity ? (
            <KeyValue
              items={[
                ["Key name", identity.name],
                ["Key id", <span className="font-mono text-xs">{identity.key_id}</span>],
                ["Role", <strong>{identity.role}</strong>],
                ["Permissions", identity.permissions.join(", ")],
                ["Key storage", "sessionStorage of this tab only; cleared on sign-out or when the tab closes"],
              ]}
            />
          ) : (
            <Loading />
          )}
        </Card>
        {mode === "session" ? <AccountSettings /> : null}
        {mode === "session" ? <TwoFactorSettings /> : null}
        <Card title="Server limits (from /capabilities)">
          {l ? (
            <KeyValue
              items={[
                ["Max upload", formatBytes(l.max_upload_bytes)],
                ["Max pixels", l.max_pixels.toLocaleString()],
                ["Image side", `${l.min_side}–${l.max_side} px`],
                ["Max PDF pages", String(l.max_pdf_pages)],
                ["PDF DPI", String(l.pdf_dpi)],
                ["Preview max", formatBytes(l.preview_max_bytes)],
                ["Max queue", String(l.max_queue)],
                ["Job timeout", `${l.job_timeout_s} s`],
                ["Rate limit", `${l.rate_limit_per_minute} requests/minute per key`],
              ]}
            />
          ) : (
            <Loading />
          )}
        </Card>
        {can("users:manage") ? <UserManagement /> : null}
        {identity?.role === "admin" ? (
          <KeyManagement />
        ) : (
          <Card title="API keys" className="xl:col-span-2">
            <p className="text-sm text-slate-700">Key management requires the admin role.</p>
          </Card>
        )}
      </div>
    </>
  );
}
