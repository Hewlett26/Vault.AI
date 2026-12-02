"""Large files, sources toggle, providers, overview."""
import json

import pytest

from app.config import Settings
from app.db import Repository
from app.ingestion.pipeline import process_document
from app.storage import LocalFileStore
from tests.fakes import FakeEmbedder, FakeProvider
from tests.test_rag_e2e import Env, POLICY, Q_REFUND


@pytest.fixture
def env(tmp_path):
    with Env(tmp_path) as e:
        yield e


def test_files_over_10mb_are_accepted_by_default_and_processed_in_parts(tmp_path):
    with Env(tmp_path, chunk_size=2000, chunk_overlap=100) as e:
        kb = e.kb()
        big = ("alpha beta gamma delta epsilon zeta eta theta iota kappa\n" * 220000 + "The secret passphrase is zebra-marmalade-42.\n" * 30).encode()
        assert len(big) > 11 * 1024 * 1024
        e.upload(kb, ("huge.txt", big, "text/plain"))
        d = e.docs(kb)[0]
        assert d["status"] == "ready" and d["chunk_count"] > 5000 and d["error"] is None
        assert e.app.state.repo.count_chunks(d["id"]) == d["chunk_count"]
        hits = e.c.get(f"/api/kbs/{kb}/search", params={"q": "secret passphrase zebra-marmalade-42"}).json()
        assert "zebra-marmalade-42" in hits[0]["content"] and hits[0]["location"].startswith("lines ")


def test_deleting_a_document_while_it_is_processing_stops_quietly(tmp_path):
    repo, files = Repository(tmp_path / "t.db"), LocalFileStore(tmp_path / "files")
    kb = repo.create_kb("k")["id"]
    data = b"hello world " * 5000
    doc = repo.create_document(kb, "a.txt", len(data), "h")
    files.save(doc["id"], data)

    class Killer(FakeEmbedder):
        def embed_documents(self, texts):
            repo.delete_document(doc["id"])
            return super().embed_documents(texts)
    process_document(doc["id"], repo, files, Killer(), Settings(data_dir=str(tmp_path), chunk_size=200, chunk_overlap=20))
    assert repo.get_document(doc["id"]) is None and repo.count_chunks() == 0


def test_sources_can_be_switched_off_in_settings(tmp_path):
    with Env(tmp_path, prov=FakeProvider(reply="Refunds take 5 days [1].")) as e:
        kb = e.kb(); e.upload(kb, ("policy.md", POLICY, "text/markdown")); sid = e.specialist([kb])
        assert e.c.get("/api/preferences").json() == {"show_sources": True}
        _, ev = e.chat(sid, Q_REFUND)
        assert ev[-1]["cited"] == [1] and "Cite the passage" in e.prov.calls[-1]["messages"][0].content
        assert e.c.put("/api/preferences", json={"show_sources": False}).json() == {"show_sources": False}
        _, ev = e.chat(sid, Q_REFUND)
        assert ev[-1]["text"] == "Refunds take 5 days." and ev[-1]["cited"] == [] and ev[0]["show_sources"] is False
        system = e.prov.calls[-1]["messages"][0].content
        assert "Cite the passage" not in system and "Do NOT include citation markers" in system
        assert e.c.get("/api/preferences").json()["show_sources"] is False


def test_providers_endpoint_lists_all_with_setup_state(env):
    ps = {p["id"]: p for p in env.c.get("/api/providers").json()}
    assert set(ps) == {"openai", "anthropic", "google", "groq", "ollama", "openrouter", "mistral", "xai", "deepseek"}
    assert ps["groq"]["configured"] and ps["groq"]["last4"] == "1234" and ps["groq"]["key_env"] == "GROQ_API_KEY"
    assert not ps["openai"]["configured"] and ps["openai"]["needs_key"]
    assert ps["ollama"]["configured"] and ps["ollama"]["local"] and not ps["ollama"]["needs_key"]
    assert "SECRETSECRET" not in json.dumps(ps)


def test_check_all_only_tests_configured_providers(env):
    r = env.c.post("/api/providers/check").json()
    assert {x["id"] for x in r} == {"groq", "ollama"} and all(x["ok"] for x in r)
    st = {p["id"]: p["status"] for p in env.c.get("/api/health").json()["providers"]}
    assert st["groq"] == "ok" and st["ollama"] == "ok" and st["openai"] == "unchecked"


def test_specialists_can_use_any_provider_with_per_provider_default_model(tmp_path):
    with Env(tmp_path, provider_models={"openai": "gpt-4o-mini"}) as e:
        sid = e.c.post("/api/specialists", json={"name": "O", "provider": "openai"}).json()["id"]
        e.chat(sid, "hi")
        assert e.prov.calls[-1]["model"] == "gpt-4o-mini"
        assert e.c.post("/api/specialists", json={"name": "x", "provider": "nope"}).status_code == 422
        assert e.c.post("/api/specialists", json={"name": "x", "provider": "openai", "model": "whisper-1"}).status_code == 422
        assert e.c.post("/api/specialists", json={"name": "x", "provider": "ollama", "model": "llama3.2:latest"}).status_code == 201


def test_overview_summarises_the_workspace(env):
    kb = env.kb(); env.upload(kb, ("policy.md", POLICY, "text/markdown")); sid = env.specialist([kb], name="Helper")
    env.chat(sid, Q_REFUND)
    o = env.c.get("/api/overview").json()
    c = o["counts"]
    assert (c["specialists"], c["knowledge_bases"], c["documents_ready"], c["conversations"]) == (1, 1, 1, 1) and c["chunks"] > 0
    assert o["recent_conversations"][0]["specialist_name"] == "Helper"
    assert o["recent_documents"][0]["filename"] == "policy.md" and o["recent_documents"][0]["kb_name"] == "Docs"
