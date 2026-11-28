import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ApiClient, ApiError } from "../api/client";
import type { AuthMode, Capabilities, Identity, SessionInfo } from "../api/types";

// Two sign-in modes:
// - API key: the key lives in sessionStorage only (cleared when the tab closes or on sign-out) and is sent
//   as an Authorization header. It is never written to localStorage, cookies, URLs or logs.
// - Password (browser session): the server sets an HttpOnly, SameSite=Strict cookie the page cannot read.
//   The CSRF token returned by /auth/login or /auth/session is kept in memory only (this module) and is
//   re-fetched with GET /auth/session after a reload. Passwords are never stored.
export const SESSION_KEY = "strataocr.studio.apiKey";

function readStoredKey(): string | null {
  try {
    return window.sessionStorage.getItem(SESSION_KEY);
  } catch {
    return null;
  }
}

interface AuthState {
  client: ApiClient;
  identity: Identity | null;
  capabilities: Capabilities | null;
  /** How the current user signed in (null when signed out). */
  mode: AuthMode | null;
  /** The signed-in user's session (password sign-in only). */
  session: Omit<SessionInfo, "csrf_token"> | null;
  /** True while a stored key or an existing cookie session is being re-validated on page load. */
  restoring: boolean;
  /** Set when the session ended because the server returned 401 during use. */
  sessionExpired: boolean;
  /** Mode that was active when the session expired (for the banner wording). */
  expiredMode: AuthMode | null;
  signIn: (key: string) => Promise<Identity>;
  signInWithPassword: (username: string, password: string) => Promise<Identity>;
  changePassword: (currentPassword: string, newPassword: string) => Promise<void>;
  signOut: () => Promise<void>;
  can: (permission: string) => boolean;
}

const AuthContext = createContext<AuthState | null>(null);

export function AuthProvider({ children, fetchImpl }: { children: ReactNode; fetchImpl?: typeof fetch }) {
  const keyRef = useRef<string | null>(readStoredKey());
  const csrfRef = useRef<string | null>(null);
  const modeRef = useRef<AuthMode | null>(keyRef.current !== null ? "api_key" : null);
  const [mode, setMode] = useState<AuthMode | null>(null);
  const [session, setSession] = useState<Omit<SessionInfo, "csrf_token"> | null>(null);
  const [identity, setIdentity] = useState<Identity | null>(null);
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
  const [restoring, setRestoring] = useState<boolean>(true);
  const [sessionExpired, setSessionExpired] = useState(false);
  const [expiredMode, setExpiredMode] = useState<AuthMode | null>(null);
  // A 401 while signing in or probing for an existing session is not an expired session (counter: nested/StrictMode).
  const signingInRef = useRef(0);

  const clear = useCallback(() => {
    keyRef.current = null;
    csrfRef.current = null;
    modeRef.current = null;
    try {
      window.sessionStorage.removeItem(SESSION_KEY);
    } catch {
      /* storage unavailable: nothing persisted */
    }
    setMode(null);
    setSession(null);
    setIdentity(null);
    setCapabilities(null);
  }, []);

  const client = useMemo(
    () =>
      new ApiClient({
        getKey: () => keyRef.current,
        getCsrfToken: () => (modeRef.current === "session" ? csrfRef.current : null),
        fetchImpl,
        onUnauthorized: () => {
          const m = modeRef.current;
          if (m !== null && signingInRef.current === 0) {
            clear();
            setExpiredMode(m);
            setSessionExpired(true);
          }
        },
      }),
    [fetchImpl, clear],
  );

  const validate = useCallback(async () => {
    // /me identifies the caller (role); /capabilities provides limits used for client-side checks.
    const [me, caps] = await Promise.all([client.me(), client.capabilities()]);
    setIdentity(me);
    setCapabilities(caps);
    return me;
  }, [client]);

  const adoptSession = useCallback((s: SessionInfo) => {
    csrfRef.current = s.csrf_token;
    modeRef.current = "session";
    setMode("session");
    const { csrf_token: _omit, ...rest } = s;
    void _omit;
    setSession(rest);
  }, []);

  useEffect(() => {
    let cancelled = false;
    signingInRef.current += 1;
    const restore = async () => {
      if (keyRef.current) {
        setMode("api_key");
        await validate();
        return;
      }
      // No stored key: is there a cookie session (e.g. after a reload)? 401 simply means signed out.
      let s: SessionInfo;
      try {
        s = await client.session();
      } catch {
        return;
      }
      if (cancelled) return;
      adoptSession(s);
      await validate();
    };
    restore()
      .catch(() => {
        if (!cancelled) clear();
      })
      .finally(() => {
        signingInRef.current -= 1;
        if (!cancelled) setRestoring(false);
      });
    return () => {
      cancelled = true;
    };
  }, [validate, clear, client, adoptSession]);

  const signIn = useCallback(
    async (raw: string) => {
      const key = raw.trim();
      if (!key) throw new ApiError({ code: "validation_failed", message: "Enter an API key", status: 0 });
      keyRef.current = key;
      csrfRef.current = null;
      modeRef.current = "api_key";
      signingInRef.current += 1;
      try {
        const me = await validate();
        try {
          window.sessionStorage.setItem(SESSION_KEY, key);
        } catch {
          /* still usable for this page view */
        }
        setMode("api_key");
        setSessionExpired(false);
        return me;
      } catch (e) {
        clear();
        throw e;
      } finally {
        signingInRef.current -= 1;
      }
    },
    [validate, clear],
  );

  const signInWithPassword = useCallback(
    async (username: string, password: string) => {
      const u = username.trim();
      if (!u || !password) {
        throw new ApiError({ code: "validation_failed", message: "Enter your username and password", status: 0 });
      }
      keyRef.current = null;
      signingInRef.current += 1;
      try {
        const s = await client.login(u, password);
        adoptSession(s);
        const me = await validate();
        setSessionExpired(false);
        return me;
      } catch (e) {
        clear();
        throw e;
      } finally {
        signingInRef.current -= 1;
      }
    },
    [client, validate, clear, adoptSession],
  );

  const changePassword = useCallback(
    async (currentPassword: string, newPassword: string) => {
      const s = await client.changePassword(currentPassword, newPassword);
      // The server signed out every other session and started a new one here: use its new CSRF token.
      adoptSession(s);
    },
    [client, adoptSession],
  );

  const signOut = useCallback(async () => {
    if (modeRef.current === "session") {
      try {
        await client.logout();
      } catch {
        /* the session may already be gone; sign out locally regardless */
      }
    }
    clear();
    setSessionExpired(false);
  }, [client, clear]);

  const can = useCallback((p: string) => identity?.permissions.includes(p) ?? false, [identity]);

  const value = useMemo<AuthState>(
    () => ({
      client,
      identity,
      capabilities,
      mode,
      session,
      restoring,
      sessionExpired,
      expiredMode,
      signIn,
      signInWithPassword,
      changePassword,
      signOut,
      can,
    }),
    [client, identity, capabilities, mode, session, restoring, sessionExpired, expiredMode, signIn, signInWithPassword, changePassword, signOut, can],
  );
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthState {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside <AuthProvider>");
  return ctx;
}

/** Convenience: the API client (requires an AuthProvider). */
export function useApi(): ApiClient {
  return useAuth().client;
}
