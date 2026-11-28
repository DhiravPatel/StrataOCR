"""TOTP algorithm (T-049): RFC 4226 Appendix D and RFC 6238 Appendix B test vectors, skew and replay."""

from __future__ import annotations

import pytest

from strataocr.api import totp

RFC4226_SECRET = b"12345678901234567890"
RFC4226_CODES = ["755224", "287082", "359152", "969429", "338314", "254676", "287922", "162583", "399871", "520489"]


def test_hotp_matches_rfc4226_appendix_d():
    assert [totp.hotp(RFC4226_SECRET, i) for i in range(10)] == RFC4226_CODES


@pytest.mark.parametrize(
    ("t", "sha1", "sha256", "sha512"),
    [
        (59, "94287082", "46119246", "90693936"),
        (1111111109, "07081804", "68084774", "25091201"),
        (1111111111, "14050471", "67062674", "99943326"),
        (1234567890, "89005924", "91819424", "93441116"),
        (2000000000, "69279037", "90698825", "38618901"),
        (20000000000, "65353130", "77737706", "47863826"),
    ],
)
def test_totp_matches_rfc6238_appendix_b(t, sha1, sha256, sha512):
    seeds = {
        "SHA1": b"12345678901234567890",
        "SHA256": b"12345678901234567890123456789012",
        "SHA512": b"1234567890123456789012345678901234567890123456789012345678901234",
    }
    for alg, want in (("SHA1", sha1), ("SHA256", sha256), ("SHA512", sha512)):
        assert totp.totp(seeds[alg], t, digits=8, algorithm=alg) == want


def test_verify_accepts_one_step_of_skew_and_refuses_replay():
    s = totp.new_secret()
    now = 1_800_000_000.0
    code = totp.totp(s, now)
    step = totp.verify(s, code, now=now)
    assert step == totp.time_step(now)
    assert totp.verify(s, code, now=now + 30) == step  # previous step still accepted (clock drift)
    assert totp.verify(s, code, now=now + 90) is None  # too old
    assert totp.verify(s, code, now=now, last_used_step=step) is None  # replay of the same code
    assert totp.verify(s, totp.totp(s, now + 30), now=now + 30, last_used_step=step) == step + 1
    for bad in ("", "12345", "1234567", "abcdef", None):
        assert totp.verify(s, bad, now=now) is None  # type: ignore[arg-type]


def test_secret_and_provisioning_uri():
    s = totp.new_secret()
    assert len(s) == 20 and totp.new_secret() != s
    uri = totp.provisioning_uri(s, "alice@example.org")
    assert uri.startswith("otpauth://totp/StrataOCR%3Aalice%40example.org?") and f"secret={totp.b32(s)}" in uri
    assert "digits=6" in uri and "period=30" in uri
    with pytest.raises(ValueError):
        totp.hotp(s, -1)
