# ADR-0021: Users, browser sessions with CSRF protection, and audit review

## Status
Accepted. Implemented in:
- `strataocr/api/accounts.py`
- `strataocr/api/storage.py` (migration 2)
- `strataocr/api/app.py`
- `strataocr/cli/main.py` (`admin create-user | list-users | reset-password | set-user`)
- Studio: sign-in, Users and Audit pages

Tests are in `tests/security/test_sessions_csrf.py`. This ADR extends ADR-0013, the Studio–API boundary.

## Context
The specification asks for:
- Storage entities `User` and `AuditEvent`, plus the roles admin, operator, reviewer and read-only (§8, §11).
- For Studio: "authenticate admin actions; … CSRF protection for cookie auth; audit destructive operations and model promotions" (§10).

Until now the API knew only API keys, and Studio kept a raw API key in `sessionStorage`. That is acceptable for a single operator. For a team it is not: there are no individual identities, a secret token is readable by any script on the page, and no one can be locked out or signed out centrally.

## Decision
1. **Users** are workspace-scoped and have one of the four roles. Usernames are NFKC-normalized, lowercased and globally unique, so sign-in needs no workspace field. Passwords:
   - are hashed with scrypt (N=2^14, r=8, p=1, 16-byte salt; the parameters are stored in the hash);
   - follow a length-based policy of 12–256 characters, with no composition rules (NIST SP 800-63B);
   - are set by an admin (API or CLI), or generated as one-time passwords. The CLI never takes a password from argv.
2. **Sessions** use a random 256-bit token in an `HttpOnly`, `SameSite=Strict`, `Secure` cookie with `Path=/api/v1`.
   - Only its SHA-256 is stored.
   - Sessions have a sliding idle timeout (30 min) and an absolute lifetime (12 h).
   - A new token is issued at every login and password change, so session fixation is not possible.
   - Sessions are revoked on sign-out, password change or reset, role change and disable.
   - The maintenance thread deletes dead sessions.
3. **CSRF** protection is a synchronizer token: a per-session random token is returned at login and by `GET /auth/session`, and must come back as `X-CSRF-Token` on every cookie-authenticated non-safe request. Further checks are layered on top:
   - `SameSite=Strict`;
   - `Sec-Fetch-Site` must be `same-origin` or `none`;
   - `Origin` must be the API's own host, a CORS origin or `TRUSTED_ORIGINS`.

   Login applies the same origin checks, to prevent login CSRF. Header credentials (API keys) take precedence over the cookie and are exempt, because browsers never attach them automatically. Credentialed CORS stays off.
4. **Brute force and enumeration.**
   - After N consecutive failures the account is locked for M minutes. The defaults are 5 and 15, configurable, and an admin reset clears the lock.
   - Failed authentication is also rate limited per address.
   - All failure kinds return one message, and unknown users still pay for a hash on a dummy value.
5. **Administrative safety.**
   - Admins cannot change their own role or disable themselves.
   - A change that would remove a workspace's last active admin is refused (409). Admin users and admin keys both count.
   - Users are disabled, never deleted, so audit references stay resolvable.
6. **Audit.** `audit_events` gains a `user_id` actor column (migration 2; existing rows keep their `key_id`). The new events are:
   - `auth.login`, `auth.login_failed` (with reason and lock), `auth.logout`;
   - `auth.password_change[_failed]`;
   - `user.create`, `user.update`, `user.password_reset`.

   `GET /audit` gains filters (action or action prefix, actor, time range) and a total count. The actor's username or key name is joined in. Studio gets an Audit page for `audit:read`.

## Alternatives considered
- **Keep API keys in the browser.** This is simpler, but every page script can read a long-lived bearer secret, and there is no per-person identity. API-key sign-in remains available in Studio for automation and operators.
- **Double-submit cookie CSRF.** It is stateless but weaker: it depends on cookie integrity, and subdomains can overwrite cookies. The session row already exists, so a synchronizer token costs nothing.
- **Argon2id.** It is preferred by OWASP, but needs a new native dependency. scrypt is in the standard library and memory-hard. The encoded hash carries its algorithm, so we can migrate later.
- **OIDC/SAML SSO and MFA.** Deferred: they need external identity providers, and local accounts come first. This is listed as a known gap in the threat model.

## Consequences
- Studio users never see an API key. API keys remain the integration mechanism.
- One more SQLite table is written on login, and `last_seen_at` is written at most once a minute per session.
- An attacker who knows a username can lock that account for the lockout window. This is accepted, and the per-address rate limit slows it down.
- Behind a TLS proxy that rewrites `Host`, the proxy's public origin must be listed in `STRATAOCR_TRUSTED_ORIGINS`.
