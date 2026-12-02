"""Provider keys can be entered in the app and are stored encrypted."""
import json
import stat

import pytest

from app.db import Repository
from app.keystore import KeyStore
from tests.test_rag_e2e import Env


@pytest.fixture
def env(tmp_path):
    with Env(tmp_path) as e:
        yield e


def test_key_store_roundtrip_never_stores_plaintext(tmp_path):
    repo = Repository(tmp_path / "vault.db")
    store = KeyStore(tmp_path, repo)
    store.set("openai", "sk-live-VERY-SECRET-abcdef")

    blob = repo.get_pref("provider_key.openai")
    assert blob and "VERY-SECRET" not in blob and blob.startswith(("gcm:", "hmac:"))
    assert store.load() == {"openai": "sk-live-VERY-SECRET-abcdef"}

    # a fresh instance reads the persisted value, and deleting it removes the app override
    assert KeyStore(tmp_path, repo).load() == {"openai": "sk-live-VERY-SECRET-abcdef"}
    store.delete("openai")
    assert store.load() == {}

    key_file = tmp_path / ".secret_key"
    assert key_file.is_file() and stat.S_IMODE(key_file.stat().st_mode) & 0o077 == 0


def test_keys_saved_from_the_app_are_masked_and_override_env(tmp_path):
    with Env(tmp_path) as e:
        assert "SECRETSECRET" not in json.dumps(e.c.get("/api/providers").json())

        r = e.c.put("/api/providers/openai/key", json={"key": "sk-live-SECRET-openai-9999"})
        assert r.status_code == 200, r.text
        p = r.json()
        assert p["configured"] is True and p["source"] == "app" and p["last4"] == "9999"
        assert "SECRET" not in json.dumps(e.c.get("/api/health").json())
        assert "SECRET" not in json.dumps(e.c.get("/api/providers").json())

        g = e.c.put("/api/providers/groq/key", json={"key": "gsk_REPLACEMENT_key_7777"}).json()
        assert g["last4"] == "7777" and g["source"] == "app"
        g = e.c.delete("/api/providers/groq/key").json()
        assert g["last4"] == "1234" and g["source"] in (".env", "environment")
        assert e.c.put("/api/providers/groq/key", json={"key": "gsk_REPLACEMENT_key_7777"}).json()["last4"] == "7777"

        # saved keys survive a restart of the app (same data folder)
    with Env(tmp_path) as e2:
        p = next(x for x in e2.c.get("/api/providers").json() if x["id"] == "groq")
        assert p["last4"] == "7777" and p["source"] == "app" and p["configured"] is True


@pytest.mark.parametrize("provider,key,status", [
    ("nope", "sk-real", 404),
    ("ollama", "anything", 400),
    ("openai", "sk-your-key-here", 422),
])
def test_key_endpoint_rejects_bad_input(env, provider, key, status):
    assert env.c.put(f"/api/providers/{provider}/key", json={"key": key}).status_code == status


def test_health_remembers_the_last_embedder_check(env):
    assert env.c.get("/api/health").json()["embedder"]["last_check"] is None
    assert env.c.post("/api/embedder/check").status_code == 200
    last = env.c.get("/api/health").json()["embedder"]["last_check"]
    assert last["ok"] is True and last["dimension"] == 384

    env.emb.fail = True
    assert env.c.post("/api/embedder/check").status_code == 503
    last = env.c.get("/api/health").json()["embedder"]["last_check"]
    assert last["ok"] is False and "test" in last["error"].lower()
