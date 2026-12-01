# Trusted bundle-signing keys (ADR-0025)

Default mount point for trusted public keys (`<key id>.pub`, Ed25519 PEM) when no `STRATAOCR_TRUSTED_KEYS_DIR` is set.
It is empty on purpose. Signature enforcement is switched on only by setting `STRATAOCR_TRUSTED_KEYS_DIR` to a
directory of public keys. The server then refuses to start unless the mounted model bundle is signed by one of them.
Never put private keys here.
