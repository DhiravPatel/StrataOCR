# ADR-0024: Multi-factor authentication (TOTP) for Studio users

## Status
**Proposed. Blocked on a dependency decision.** Only the RFC 6238 algorithm is implemented (`strataocr/api/totp.py`,
tested against the RFC 4226 Appendix D and RFC 6238 Appendix B vectors). Nothing is wired into login yet.

## Context
ADR-0021 added password sign-in and listed "no MFA" as a known gap in the threat model. Admin accounts can create
users, issue API keys and export annotation datasets, so a stolen admin password currently means full workspace
compromise.

## Decision (intended)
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
