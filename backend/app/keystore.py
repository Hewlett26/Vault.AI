"""API keys saved from the app, encrypted at rest.

The master key is generated once in DATA_DIR/.secret_key with owner-only permissions. Encrypted
values live in the app_settings table, so a copied vault.db is useless without that key file.
AES-GCM is used when the optional `cryptography` package is installed; a standard-library
HMAC-SHA256 encrypt-then-MAC construction keeps the app working without it.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import os
import secrets
import threading
from pathlib import Path

from .config import KEY_ENVS
from .db import Repository

log = logging.getLogger("vault.secrets")
_PREFIX = "provider_key."

try:                                            # preferred, authenticated encryption
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
except Exception:                                # pragma: no cover - exercised when the extra is absent
    AESGCM = None


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text.encode("ascii"))


def _write_new_master(path: Path) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_bytes(32)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, key)
    finally:
        os.close(fd)
    try:
        os.chmod(tmp, 0o600)
    except OSError:                              # Windows and some filesystems don't support this
        pass
    os.replace(tmp, path)
    return key


def _read_master(path: Path) -> bytes:
    if path.is_file():
        key = path.read_bytes()
        if len(key) >= 32:
            try:
                os.chmod(path, 0o600)
            except OSError:
                pass
            return key[:32]
        log.warning("The API-key master key at %s is invalid; generating a new one. Saved keys must be entered again.", path)
    return _write_new_master(path)


def _xor_keystream(data: bytes, key: bytes, nonce: bytes) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < len(data):
        block = hmac.new(key, nonce + counter.to_bytes(8, "big"), hashlib.sha256).digest()
        out.extend(block)
        counter += 1
    return bytes(a ^ b for a, b in zip(data, out))


class KeyStore:
    def __init__(self, data_dir: str | Path, repo: Repository):
        self._path = Path(data_dir) / ".secret_key"
        self._repo = repo
        self._master: bytes | None = None
        self._lock = threading.Lock()

    def _key(self) -> bytes:
        with self._lock:
            if self._master is None:
                self._master = _read_master(self._path)
            return self._master

    def _encrypt(self, value: str) -> str:
        key, raw = self._key(), value.encode("utf-8")
        if AESGCM is not None:
            nonce = secrets.token_bytes(12)
            return "gcm:" + _b64(nonce + AESGCM(key).encrypt(nonce, raw, None))
        nonce = secrets.token_bytes(16)
        cipher = _xor_keystream(raw, key, nonce)
        tag = hmac.new(key, b"vault-key-v1" + nonce + cipher, hashlib.sha256).digest()
        return "hmac:" + _b64(nonce + tag + cipher)

    def _decrypt(self, blob: str) -> str:
        key = self._key()
        if blob.startswith("gcm:"):
            if AESGCM is None:
                raise ValueError("the cryptography package is needed to read this key")
            payload = _unb64(blob[4:])
            return AESGCM(key).decrypt(payload[:12], payload[12:], None).decode("utf-8")
        if blob.startswith("hmac:"):
            payload = _unb64(blob[5:])
            nonce, tag, cipher = payload[:16], payload[16:48], payload[48:]
            expected = hmac.new(key, b"vault-key-v1" + nonce + cipher, hashlib.sha256).digest()
            if not hmac.compare_digest(tag, expected):
                raise ValueError("the stored key could not be verified")
            return _xor_keystream(cipher, key, nonce).decode("utf-8")
        raise ValueError("unknown key format")

    def load(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for provider_id in KEY_ENVS:
            blob = self._repo.get_pref(_PREFIX + provider_id)
            if not blob:
                continue
            try:
                value = self._decrypt(blob)
            except Exception as e:
                log.warning("Could not read the saved API key for %s (%s); ignoring it.", provider_id, type(e).__name__)
                continue
            if value:
                out[provider_id] = value
        return out

    def set(self, provider_id: str, value: str) -> None:
        value = (value or "").strip()
        if not value:
            raise ValueError("the key is empty")
        self._repo.set_pref(_PREFIX + provider_id, self._encrypt(value))

    def delete(self, provider_id: str) -> None:
        self._repo.delete_pref(_PREFIX + provider_id)
