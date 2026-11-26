# Security policy

## Status
StrataOCR is pre-release. No version has passed a security review, and no production-readiness claim is made.

## Reporting a vulnerability
Do not open a public issue for a vulnerability. Report it privately to the maintainers using the repository host's private vulnerability reporting feature, if enabled, or by contacting a maintainer directly. (A dedicated security contact address has not been set up yet; add one here before a public release.) Include affected version or commit, steps to reproduce, impact, and any proof-of-concept inputs. Do not send real personal documents.

## Controls summary
Implemented (see the threat model for file references):
- Fail-closed dataset license policy and dataset validator (decompression-bomb limits, path traversal checks, checksums).
- Safetensors artifacts verified by SHA-256 before load; resume state loaded with `weights_only=True` from the trainer's own directory.
- Provenance validation that rejects contradictory scratch-model claims.
- Atomic file writes; registry promotion gates and audit log.

Planned, not implemented: upload validation, worker isolation and quotas, API authentication and workspace isolation, log redaction, container hardening, dependency pinning and vulnerability scanning, artifact signing.

Full list with status: [docs/security/threat-model.md](docs/security/threat-model.md).

## Guidance for users
- Do not load model artifacts from untrusted sources without checking their provenance and checksums.
- Treat evaluation reports and dataset manifests built from private data as sensitive.
- The `strataocr serve` command is not functional yet; do not expose any service publicly.
