"""Deterministic secp256k1 key management, canonical JSON signing, and verification."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from coincurve import PrivateKey, PublicKey


def canonical_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize a dict to deterministic UTF-8 JSON bytes (sorted keys, no whitespace)."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    """Return hex-encoded SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


class KeyPair:
    """Thin wrapper around a secp256k1 keypair (isolated from LLM reasoning)."""

    def __init__(self, private_key: PrivateKey | None = None) -> None:
        self._priv = private_key or PrivateKey()

    @classmethod
    def from_hex(cls, secret_hex: str) -> KeyPair:
        return cls(PrivateKey(bytes.fromhex(secret_hex)))

    @property
    def secret_hex(self) -> str:
        return self._priv.to_hex()

    @property
    def pubkey_hex(self) -> str:
        """Compressed 33-byte secp256k1 public key as hex."""
        return self._priv.public_key.format(compressed=True).hex()

    def sign_payload(self, payload: dict[str, Any], exclude_fields: tuple[str, ...] = ("signature", "engine_signature")) -> str:
        """Sign the canonical JSON representation of payload, returning DER signature hex."""
        unsigned = {k: v for k, v in payload.items() if k not in exclude_fields}
        sig_bytes = self._priv.sign(canonical_bytes(unsigned))
        return sig_bytes.hex()


def verify_payload(
    payload: dict[str, Any],
    pubkey_hex: str,
    signature_hex: str,
    exclude_fields: tuple[str, ...] = ("signature", "engine_signature"),
) -> bool:
    """Verify a DER-encoded secp256k1 signature over a payload dict."""
    try:
        pub = PublicKey(bytes.fromhex(pubkey_hex))
        sig = bytes.fromhex(signature_hex)
        unsigned = {k: v for k, v in payload.items() if k not in exclude_fields}
        return pub.verify(sig, canonical_bytes(unsigned))
    except (ValueError, TypeError):
        return False
