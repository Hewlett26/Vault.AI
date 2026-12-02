"""Environment-driven configuration with explicit, human-readable problems."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

LOADED_KEYS: set[str] = set()   # keys that came from the .env file
ENV_NOTES: list[str] = []       # human-readable notes about overrides
_PLACEHOLDER = re.compile(r"your[_-]?(api[_-]?)?key|^(x+|\.\.\.|changeme|paste.*|todo)$", re.I)


def load_env_file(path: str | Path) -> None:
    """Minimal .env loader. Values in the file WIN over the shell environment, because the file is
    what you edit and expect to take effect. Blank values are ignored."""
    LOADED_KEYS.clear(); ENV_NOTES.clear()
    p = Path(path)
    if not p.is_file():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if v[:1] in "\"'" and v[-1:] == v[:1] and len(v) >= 2:
            v = v[1:-1]
        elif " #" in v:
            v = v.split(" #", 1)[0].strip()
        if not v:
            continue
        existing = os.environ.get(k)
        if existing and existing != v:
            ENV_NOTES.append(f"{k} is set in both your shell environment and backend/.env. The .env value is used.")
        os.environ[k] = v
        LOADED_KEYS.add(k)


KEY_ENVS = {"groq": ["GROQ_API_KEY"], "openai": ["OPENAI_API_KEY"], "anthropic": ["ANTHROPIC_API_KEY"],
            "google": ["GEMINI_API_KEY", "GOOGLE_API_KEY"], "openrouter": ["OPENROUTER_API_KEY"],
            "mistral": ["MISTRAL_API_KEY"], "xai": ["XAI_API_KEY"], "deepseek": ["DEEPSEEK_API_KEY"]}
DEFAULT_OLLAMA_URL = "http://localhost:11434"


def clean_key(v: str) -> str:
    v = v.strip().strip("\"'").strip()
    return v[7:].strip() if v.lower().startswith("bearer ") else v


def looks_like_placeholder(v: str) -> bool:
    return bool(v) and bool(_PLACEHOLDER.search(v))


@dataclass(frozen=True)
class ConfigProblem:
    name: str
    required: bool
    message: str


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = ""
    groq_model: str = ""
    provider_keys: dict = field(default_factory=dict)     # every other provider's key, by provider id
    app_keys: dict = field(default_factory=dict, repr=False)  # keys saved in the app (they override env keys)
    provider_models: dict = field(default_factory=dict)   # optional default model per provider (<ID>_MODEL)
    provider_urls: dict = field(default_factory=dict)     # optional base-URL overrides (<ID>_BASE_URL)
    ollama_url: str = DEFAULT_OLLAMA_URL
    embedder: str = "fastembed"                     # fastembed | sentence-transformers
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    data_dir: str = "./data"
    model_cache_dir: str = ""
    max_upload_mb: int = 0          # 0 = no limit (big files are streamed and processed in parts)
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 5
    min_similarity: float = 0.25
    max_context_tokens: int = 6000
    allow_private_urls: bool = False
    legacy_upload_setting: bool = False   # an old MAX_UPLOAD_MB is present (ignored)
    allowed_origins: tuple[str, ...] = ()
    invalid: tuple[str, ...] = ()

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        e = os.environ if env is None else env
        g = lambda k, d="": (e.get(k) or d).strip()
        bad: list[str] = []

        def num(key, default, cast):
            try:
                v = cast(g(key, str(default)))
                if v <= 0:
                    raise ValueError
                return v
            except ValueError:
                bad.append(key)
                return default

        def first(envs):
            return next((clean_key(g(k)) for k in envs if g(k)), "")

        keys = {pid: first(envs) for pid, envs in KEY_ENVS.items() if pid != "groq"}
        models = {pid: g(f"{pid.upper()}_MODEL") for pid in [*KEY_ENVS, "ollama"] if g(f"{pid.upper()}_MODEL")}
        urls = {pid: g(f"{pid.upper()}_BASE_URL").rstrip("/") for pid in KEY_ENVS if g(f"{pid.upper()}_BASE_URL")}
        try:
            upload_mb = int(g("UPLOAD_LIMIT_MB", "0") or 0)
            if upload_mb < 0:
                raise ValueError
        except ValueError:
            bad.append("UPLOAD_LIMIT_MB"); upload_mb = 0
        origins = tuple(o.strip().rstrip("/") for o in g("ALLOWED_ORIGINS").split(",") if o.strip())
        return cls(
            groq_api_key=first(KEY_ENVS["groq"]), groq_model=g("GROQ_MODEL"),
            provider_keys={k: v for k, v in keys.items() if v}, provider_models=models, provider_urls=urls,
            ollama_url=(g("OLLAMA_URL") or DEFAULT_OLLAMA_URL).rstrip("/"),
            embedder=g("EMBEDDER", "fastembed").lower(),
            embedding_model=g("EMBEDDING_MODEL", cls.embedding_model),
            embedding_dim=num("EMBEDDING_DIM", 384, int),
            data_dir=g("DATA_DIR", "./data"), model_cache_dir=g("MODEL_CACHE_DIR"),
            max_upload_mb=upload_mb, legacy_upload_setting=bool(g("MAX_UPLOAD_MB")),
            chunk_size=num("CHUNK_SIZE", 1000, int), chunk_overlap=int(g("CHUNK_OVERLAP", "150") or 150),
            top_k=num("TOP_K", 5, int), min_similarity=float(g("MIN_SIMILARITY", "0.25") or 0.25),
            max_context_tokens=num("MAX_CONTEXT_TOKENS", 6000, int),
            allow_private_urls=g("ALLOW_PRIVATE_URLS").lower() in ("1", "true", "yes"),
            allowed_origins=origins, invalid=tuple(bad),
        )

    @property
    def max_upload_bytes(self) -> int:
        """0 means unlimited."""
        return self.max_upload_mb * 1024 * 1024

    def key_for(self, provider_id: str) -> str:
        saved = (self.app_keys.get(provider_id) or "").strip()
        if saved:
            return saved
        return self.groq_api_key if provider_id == "groq" else self.provider_keys.get(provider_id, "")

    def key_placeholder(self, provider_id: str) -> bool:
        return looks_like_placeholder(self.key_for(provider_id))

    def key_usable(self, provider_id: str) -> bool:
        return bool(self.key_for(provider_id)) and not self.key_placeholder(provider_id)

    def key_source(self, provider_id: str) -> str | None:
        if (self.app_keys.get(provider_id) or "").strip():
            return "app"
        if self.key_for(provider_id):
            return ".env" if any(e in LOADED_KEYS for e in KEY_ENVS.get(provider_id, [])) else "environment"
        return None

    def default_model_for(self, provider_id: str) -> str:
        return self.groq_model if provider_id == "groq" else self.provider_models.get(provider_id, "")

    def base_url_for(self, provider_id: str, default: str) -> str:
        return self.ollama_url if provider_id == "ollama" else self.provider_urls.get(provider_id, default)

    @property
    def groq_key_placeholder(self) -> bool:
        return self.key_placeholder("groq")

    @property
    def groq_key_usable(self) -> bool:
        return self.key_usable("groq")

    def problems(self) -> list[ConfigProblem]:
        out: list[ConfigProblem] = []
        for pid, envs in KEY_ENVS.items():
            if self.key_placeholder(pid):
                out.append(ConfigProblem(envs[0], False, f"{envs[0]} is still the example placeholder. Replace it with your real key in Settings (or backend/.env), then try again."))
        if self.key_for("groq") and not self.key_placeholder("groq") and not self.key_for("groq").startswith("gsk_"):
            out.append(ConfigProblem("GROQ_API_KEY", False, "The Groq key doesn't look like a Groq key (they start with gsk_). Check for extra characters."))
        if not any(self.key_usable(pid) for pid in KEY_ENVS):
            out.append(ConfigProblem("PROVIDERS", False, "No cloud AI provider key is set. Add one in Settings (or backend/.env, for example GROQ_API_KEY), or use Ollama for a fully local setup."))
        if self.legacy_upload_setting:
            out.append(ConfigProblem("MAX_UPLOAD_MB", False, "MAX_UPLOAD_MB comes from an older version and is ignored: uploads have no size limit. You can delete that line from backend/.env. (To set a cap, use UPLOAD_LIMIT_MB.)"))
        for k in self.invalid:
            out.append(ConfigProblem(k, True, f"{k} must be a positive number." if k != "UPLOAD_LIMIT_MB" else "UPLOAD_LIMIT_MB must be 0 (no limit) or a positive number."))
        if self.embedder not in ("fastembed", "sentence-transformers"):
            out.append(ConfigProblem("EMBEDDER", True, "EMBEDDER must be 'fastembed' or 'sentence-transformers'."))
        if self.chunk_overlap >= self.chunk_size:
            out.append(ConfigProblem("CHUNK_OVERLAP", True, "CHUNK_OVERLAP must be smaller than CHUNK_SIZE."))
        return out

    def ready(self) -> bool:
        return not any(p.required for p in self.problems())
