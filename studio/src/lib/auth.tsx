import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ApiClient, ApiError } from "../api/client";
import type { Capabilities, Identity } from "../api/types";

// The API key lives in sessionStorage only (cleared when the tab closes or on sign-out).
// It is never written to localStorage, cookies, URLs or logs.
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
  /** True while a stored key is being re-validated on page load. */
  restoring: boolean;
  /** Set when the session ended because the server returned 401. */
  sessionExpired: boolean;
  signIn: (key: string) => Promise<Identity>;
  signOut: () => void;
  can: (permission: string) => boolean;
}

const AuthContext = createContext<AuthState | null>(null);

export function AuthProvider({ children, fetchImpl }: { children: ReactNode; fetchImpl?: typeof fetch }) {
  const keyRef = useRef<string | null>(readStoredKey());
  const [identity, setIdentity] = useState<Identity | null>(null);
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
  const [restoring, setRestoring] = useState<boolean>(keyRef.current !== null);
  const [sessionExpired, setSessionExpired] = useState(false);
  // A 401 while validating a newly entered key is a sign-in failure, not an expired session.
  const signingInRef = useRef(false);

  const clear = useCallback(() => {
    keyRef.current = null;
    try {
      window.sessionStorage.removeItem(SESSION_KEY);
    } catch {
      /* storage unavailable: nothing persisted */
    }
    setIdentity(null);
    setCapabilities(null);
  }, []);

  const client = useMemo(
    () =>
      new ApiClient({
        getKey: () => keyRef.current,
        fetchImpl,
        onUnauthorized: () => {
          if (keyRef.current !== null && !signingInRef.current) {
            clear();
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

  useEffect(() => {
    if (!keyRef.current) return;
    let cancelled = false;
    validate()
      .catch(() => {
        if (!cancelled) clear();
      })
      .finally(() => {
        if (!cancelled) setRestoring(false);
      });
    return () => {
      cancelled = true;
    };
  }, [validate, clear]);

  const signIn = useCallback(
    async (raw: string) => {
      const key = raw.trim();
      if (!key) throw new ApiError({ code: "validation_failed", message: "Enter an API key", status: 0 });
      keyRef.current = key;
      signingInRef.current = true;
      try {
        const me = await validate();
        try {
          window.sessionStorage.setItem(SESSION_KEY, key);
        } catch {
          /* still usable for this page view */
        }
        setSessionExpired(false);
        return me;
      } catch (e) {
        clear();
        throw e;
      } finally {
        signingInRef.current = false;
      }
    },
    [validate, clear],
  );

  const signOut = useCallback(() => {
    clear();
    setSessionExpired(false);
  }, [clear]);

  const can = useCallback((p: string) => identity?.permissions.includes(p) ?? false, [identity]);

  const value = useMemo<AuthState>(
    () => ({ client, identity, capabilities, restoring, sessionExpired, signIn, signOut, can }),
    [client, identity, capabilities, restoring, sessionExpired, signIn, signOut, can],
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
