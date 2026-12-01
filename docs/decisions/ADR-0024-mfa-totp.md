# ADR-0024: Multi-factor authentication (TOTP) for Studio users

## Status
**Accepted (2026-11-30).** The owner asked for the pending work to be finished production-ready, which settles the
dependency question in favour of option A: `cryptography` (pyca) is now a pinned dependency (`requirements.lock`,
`pip-audit` clean, in the SBOM). The full flow is implemented and tested (`tests/security/test_mfa.py`).

## Context
ADR-0021 added password sign-in and listed "no MFA" as a known gap in the threat model. Admin accounts can create
users, issue API keys and export annotation datasets, so a stolen admin password currently means full workspace
compromise.

## Decision
1. **TOTP** (RFC 6238, SHA-1, 6 digits, 30 s, ±1 step of skew), compatible with standard authenticator apps.
   - Enrollment shows the seed once (`otpauth://` URI) and requires one valid code before MFA is active.
   - Ten single-use recovery codes are hashed like passwords.
2. **Login becomes two steps** when MFA is active.
   - The password step returns a short-lived, single-use `mfa_challenge` token, not a session.
   - The second step needs a valid TOTP or recovery code. A replayed code is refused: the last used step is stored.
   - Failures count toward the account lockout (ADR-0021).
3. **Policy.** A workspace setting `require_mfa_for: none | admin | all`. When it is not met, users must enroll at their next login.
   - An admin can reset another user's MFA. The reset is audited and revokes that user's sessions.
   - Admins cannot reset their own MFA through the API.
4. **Audit events:** `auth.mfa_enroll`, `auth.mfa_verify_failed`, `auth.mfa_recovery_used`, `user.mfa_reset`.

## The open question: storing TOTP seeds
The seed must be recoverable, because the server recomputes codes. So unlike passwords it cannot be hashed; it has to
be **encrypted at rest**, or else a stolen database copy would let anyone mint second factors. The Python standard library has no
authenticated encryption. The options:

| option | assessment |
|---|---|
| **A. Add `cryptography` (pyca, Apache-2.0/BSD, offline)** and use AES-256-GCM, with a key from `STRATAOCR_SECRET_KEY` or a generated `0600` key file kept outside backups | **Recommended.** The de-facto standard library. It needs a new pinned dependency: `make lock audit sbom`. |
| B. Build encryption from stdlib primitives (HMAC-based keystream + MAC) | Rejected: home-made cryptography. |
| C. Store seeds in plaintext in SQLite | Rejected for production: database or backup theft would defeat MFA. |
| D. Use WebAuthn/passkeys instead of TOTP | Phishing-resistant, but needs a CBOR/COSE verifier: also a dependency, and more client work. A good later addition. |

Adding a dependency to the hash-pinned supply chain (ADR-0018) is an owner's decision, so this ADR waits for it. In this
session, an attempt to install `cryptography` was refused by the environment's permission policy, and it was not worked around.

## Consequences (once accepted)
- Backups would contain encrypted seeds. The key must be backed up separately, or enrolled users lose MFA on restore.
- No SMS or e-mail factors: they would need network services, which the project forbids at runtime.

## Implementation (2026-11-30)
| Part | Where | Notes |
|---|---|---|
| Sealed seeds | `strataocr/api/secretbox.py` | AES-256-GCM, random 96-bit nonce, associated data `totp:<user id>` (a seed moved to another row does not decrypt). Format `v1.<key id>.<b64>`; a different key fails with `SecretKeyMismatch` |
| Server key | `STRATAOCR_SECRET_KEY` (32 bytes base64url, `strataocr admin secret-keygen`) or `<data_dir>/keys/secret.key` (0600, created on first use) | `keys/` is **excluded from backups** (`SKIP_TOP_DIRS`), so a stolen backup cannot open the seeds. Back the key up separately |
| Recovery codes | `strataocr/api/mfa.py` | 10 × 80-bit codes, shown once. Stored as HMAC-SHA256(server key, user id + code) instead of a slow password hash: the codes are high-entropy, and the keyed hash means a stolen database without the key cannot be searched offline. A deviation from "hashed like passwords" above, for that reason |
| Replay | `Store.mfa_advance_step` | atomic compare-and-set of the last used step: a code (or a concurrent duplicate request) is accepted once |
| Two-step sign-in | `POST /auth/login` → `{mfa_required, next, challenge}`; `POST /auth/mfa/verify` | challenge: 256-bit, stored hashed, single use, 5 min (`MFA_CHALLENGE_TTL_S`), at most 5 attempts (`MFA_MAX_ATTEMPTS`), one open challenge per user. Wrong codes count toward the account lockout. No cookie is set before the second factor |
| Enrollment | `POST /auth/mfa/enroll/start`, `/confirm` | signed in, or with an `enroll` challenge when the policy requires MFA at login. Confirming revokes the user's other sessions and returns recovery codes once |
| Self-service | `GET /auth/mfa`, `POST /auth/mfa/recovery-codes`, `POST /auth/mfa/disable` | disable needs the password and a code, and is refused while the policy covers the user |
| Policy | `GET/PUT /admin/security/mfa-policy`, `strataocr admin mfa-policy` | `none` (default, also for upgraded databases) / `admin` / `all`. Existing sessions run until they expire (≤ `SESSION_MAX_HOURS`) |
| Admin reset | `POST /admin/users/{id}/mfa/reset` | revokes sessions; refused for yourself. Local break-glass: `strataocr admin reset-mfa --username <u>` |
| Fail closed | `mfa_unavailable` (503) | when the seed cannot be opened (key lost or replaced) sign-in stops; an admin restores the key or resets that user's MFA |
| Audit | `auth.mfa_challenge`, `auth.mfa_enroll_started`, `auth.mfa_enroll`, `auth.mfa_enroll_failed`, `auth.mfa_verify_failed`, `auth.mfa_recovery_used`, `auth.mfa_recovery_regenerated`, `auth.mfa_disable`, `user.mfa_reset`, `workspace.mfa_policy` | codes and seeds are never logged |

API keys are unaffected: MFA protects interactive (password) sign-in. Keys remain long random secrets with roles.
WebAuthn (option D) stays a possible later addition. Schema migration 4 adds the tables and the workspace column.
