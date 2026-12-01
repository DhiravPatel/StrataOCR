# ADR-0025: Signed model bundles

## Status
Accepted (2026-12-01).

## Context
Model artifacts are safetensors whose SHA-256 is checked against their provenance on every load (ADR-0012). That
detects accidental corruption, but not an attacker who can write the artifact directory: they can replace a checkpoint
*and* its provenance together. The threat model listed "no artifact signing" as a known gap. Deployments now receive
models as a bundle (`strataocr models bundle`, T-026). Its `BUNDLE_MANIFEST.json` pins every model file and the
registry content, so one signature over the manifest authenticates everything a server will load.

## Decision
- **Algorithm:** Ed25519 (pyca/cryptography, already a pinned dependency for ADR-0024). Small keys and signatures,
  no parameter choices, deterministic signatures.
- **Message:** `b"strataocr-model-bundle-v1\n" + BUNDLE_MANIFEST.json bytes`. The prefix separates domains, so the
  signature cannot be replayed as a signature over another document type.
- **Signature file:** `BUNDLE_SIGNATURE.json`, holding the key id (first 16 hex of SHA-256 of the raw public key), the
  manifest SHA-256, a timestamp and a base64 signature. It is written after the manifest and excluded from it.
- **Keys:**
  - `strataocr models keygen --out <dir>` writes `signing-<id>.pem` (PKCS#8, mode 0600, never overwritten; encrypted
    when `STRATAOCR_SIGNING_PASSPHRASE` is set) and `<id>.pub`.
  - Private keys stay on the release machine or in a KMS/HSM: never in the repository, a bundle or a server.
- **Verification:**
  - `strataocr models verify-bundle <dir> --trusted-keys <dir of *.pub>`. Key ids are recomputed from the trusted
    public keys, never taken from the signature file.
  - Files and registry content are verified first, so a swapped model file fails even under a valid signature.
- **Enforcement:** a server started with `STRATAOCR_TRUSTED_KEYS` (compose: `STRATAOCR_TRUSTED_KEYS_DIR`, mounted
  read-only) verifies its bundle while the app is created. It refuses to start on an unsigned, untrusted, tampered or
  malformed bundle. `/health/ready` reports `bundle_signed_by`. The offline `install.sh` verifies the signature when
  `STRATAOCR_TRUSTED_KEYS` is set and warns otherwise.

## Alternatives
| option | assessment |
|---|---|
| Sign every artifact directory in the registry | More keys in use on the build machine and more to verify. The bundle is the unit that leaves the build machine, so signing there covers deployments with one signature. |
| Sigstore/cosign | Needs network transparency-log services at sign or verify time, which conflicts with offline-first. A later option for container images. |
| GPG | Heavier tooling and keyring state; Ed25519 via an existing pinned dependency is simpler to audit. |
| HMAC with a shared secret | Every verifier could also forge. Rejected. |

## Consequences
- Enforcement is **opt-in** per deployment (setting trusted keys), so existing setups keep working. Production runbooks
  should enable it.
- Rotating a key: sign new bundles with the new key and add its `.pub` to servers before removing the old one.
- Release gate P9 records whether the deployment smoke run required signatures.

## Risks
- A compromised release machine can sign malicious bundles. Keep the private key encrypted or in an HSM, and review
  what is bundled (`BUNDLE_MANIFEST.json` lists provenance per model).
- Development registries in `artifacts/` stay unsigned. Only bundles are signed.
