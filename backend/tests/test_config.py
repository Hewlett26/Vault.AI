import os

from app.config import Settings, load_env_file


def test_nothing_is_required_but_missing_providers_are_flagged():
    s = Settings.from_env({})
    assert s.ready() and not [p for p in s.problems() if p.required]
    assert any(p.name == "PROVIDERS" and "Ollama" in p.message for p in s.problems())      # helpful, not blocking
    assert not any(p.name == "PROVIDERS" for p in Settings.from_env({"OPENAI_API_KEY": "sk-realkey123"}).problems())


def test_bad_values_become_problems():
    s = Settings.from_env({"GROQ_API_KEY": "k", "UPLOAD_LIMIT_MB": "abc", "EMBEDDER": "magic", "CHUNK_OVERLAP": "5000"})
    names = {p.name for p in s.problems() if p.required}
    assert {"UPLOAD_LIMIT_MB", "EMBEDDER", "CHUNK_OVERLAP"} <= names


def test_no_upload_limit_by_default():
    assert Settings.from_env({}).max_upload_mb == 0 and Settings.from_env({}).max_upload_bytes == 0
    assert Settings.from_env({"UPLOAD_LIMIT_MB": "25"}).max_upload_bytes == 25 * 1024 * 1024


def test_all_provider_keys_urls_and_models_are_read():
    s = Settings.from_env({"OPENAI_API_KEY": "sk-a", "ANTHROPIC_API_KEY": "sk-ant-b", "GOOGLE_API_KEY": "g-key",
                           "OPENAI_MODEL": "gpt-4o-mini", "OPENAI_BASE_URL": "https://proxy.example/v1/",
                           "OLLAMA_URL": "http://box:11434/", "MISTRAL_API_KEY": "m"})
    assert s.key_for("openai") == "sk-a" and s.key_for("anthropic") == "sk-ant-b" and s.key_for("google") == "g-key"
    assert s.default_model_for("openai") == "gpt-4o-mini" and s.default_model_for("groq") == ""
    assert s.base_url_for("openai", "x") == "https://proxy.example/v1" and s.base_url_for("ollama", "x") == "http://box:11434"
    assert Settings.from_env({"GEMINI_API_KEY": "primary", "GOOGLE_API_KEY": "secondary"}).key_for("google") == "primary"


def test_model_is_never_hardcoded():
    assert Settings.from_env({}).groq_model == ""


def test_env_file_wins_over_shell_and_notes_the_override(tmp_path, monkeypatch):
    from app.config import ENV_NOTES, LOADED_KEYS
    f = tmp_path / ".env"
    f.write_text('# comment\nGROQ_API_KEY="abc"\nGROQ_MODEL=m1   # trailing\nEMPTY=\nSHARED=file\n')
    monkeypatch.setenv("SHARED", "shell")
    monkeypatch.setenv("GROQ_API_KEY", "stale-key-from-shell")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    load_env_file(f)
    assert os.environ["GROQ_API_KEY"] == "abc" and os.environ["GROQ_MODEL"] == "m1"
    assert os.environ["SHARED"] == "file"                      # what you edited is what is used
    assert "EMPTY" not in os.environ                           # blank values never override
    assert any("GROQ_API_KEY" in n for n in ENV_NOTES) and "GROQ_API_KEY" in LOADED_KEYS
    monkeypatch.delenv("GROQ_MODEL"); LOADED_KEYS.clear(); ENV_NOTES.clear()


def test_placeholder_and_pasted_keys_are_diagnosed():
    from app.providers.base import ProviderNotConfigured
    from app.providers.registry import build_provider
    import pytest
    ph = Settings.from_env({"GROQ_API_KEY": "gsk_your_key_here", "OPENAI_API_KEY": "sk-your-key-here"})
    assert ph.groq_key_placeholder and not ph.groq_key_usable and not ph.key_usable("openai")
    assert any("placeholder" in p.message for p in ph.problems())
    for pid in ("groq", "openai"):
        with pytest.raises(ProviderNotConfigured):
            build_provider(pid, ph)
    assert Settings.from_env({"GROQ_API_KEY": '"Bearer gsk_abc123"'}).groq_api_key == "gsk_abc123"
    assert Settings.from_env({"GROQ_API_KEY": "  gsk_abc123  "}).groq_api_key == "gsk_abc123"
    odd = Settings.from_env({"GROQ_API_KEY": "sk-not-a-groq-key"})
    assert odd.ready() and any(not p.required and "gsk_" in p.message for p in odd.problems())


def test_an_old_max_upload_mb_in_env_cannot_pin_a_limit_any_more():
    s = Settings.from_env({"MAX_UPLOAD_MB": "10", "GROQ_API_KEY": "gsk_realkey123456"})   # what an older .env.example contained
    assert s.max_upload_mb == 0 and s.max_upload_bytes == 0 and s.ready()
    note = next(p for p in s.problems() if p.name == "MAX_UPLOAD_MB")
    assert not note.required and "ignored" in note.message and "no size limit" in note.message
