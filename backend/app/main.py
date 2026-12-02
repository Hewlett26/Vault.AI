from __future__ import annotations

import asyncio
import hashlib
import json
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Callable

from typing import Literal

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import ENV_NOTES, Settings, clean_key, load_env_file, looks_like_placeholder
from .db import Repository
from .embeddings.base import EmbeddingError, EmbeddingProvider
from .embeddings.factory import build_embedder
from .ingestion.detect import detect_source, safe_relpath
from .ingestion.parsers import iter_sections
from .ingestion.pipeline import ProcessingQueue
from .ingestion.source import Source
from .ingestion.types import IngestionError
from .keystore import KeyStore
from .providers.base import ChatMessage, LLMProvider, ProviderBadRequest, ProviderError
from .providers.registry import SPECS, ProviderSpec, build_provider, model_kind
from .ratelimit import SlidingWindowLimiter
from .rag.prompt import build_prompt, location_label, sanitize_citations
from .storage import FileStore, LocalFileStore
from .vectorstore import SqliteVectorStore

STATIC_DIR = Path(__file__).parent / "static"
SPECIALIST_DEFAULTS = {"temperature": 0.2, "top_k": 5, "min_similarity": 0.25,
                       "max_context_tokens": 6000, "max_output_tokens": 1500}
SETTING_LIMITS = {"temperature": (0, 2), "top_k": (1, 20), "min_similarity": (0, 1),
                  "max_context_tokens": (1000, 32000), "max_output_tokens": (64, 8192)}


INSTR_NAME = re.compile(r"^(instructions?|system[-_ ]?prompt|ai[-_ ]?instructions?|persona|agents?|claude)\.(md|markdown|txt)$", re.I)
GUIDANCE_MAX_CHARS = 8000
MAX_FILES_PER_REQUEST = 100
PROBLEM_ACTIONS = {
    "provider_not_configured": "Add the key in Settings (or backend/.env, then restart Vault.AI) and try again.",
    "provider_auth_failed": "Check the key in Settings, or in backend/.env (restart after editing the file), for typos or stray characters. Create a new key on the provider's website if needed, then try again.",
    "provider_rate_limited": "Wait a moment, then retry.",
    "provider_unavailable": "The service may be down or you may be offline (for Ollama: is it running?). Retry in a moment.",
    "provider_timeout": "Retry in a moment.",
}
STATUS_FOR = {"provider_auth_failed": "rejected", "provider_not_configured": "not_configured",
              "provider_unavailable": "unreachable", "provider_timeout": "unreachable", "provider_rate_limited": "unreachable"}


def problem_for(e: ProviderError) -> dict:
    return {"code": e.code, "message": e.user_message, "action": PROBLEM_ACTIONS.get(e.code, "Retry in a moment.")}


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict | None = None):
        self.status, self.code, self.message, self.headers = status, code, message, headers


def clean_settings(raw: dict) -> dict:
    out = {}
    for k, v in (raw or {}).items():
        if k not in SETTING_LIMITS:
            raise ValueError(f"Unknown setting '{k}'.")
        lo, hi = SETTING_LIMITS[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
            raise ValueError(f"{k} must be a number between {lo} and {hi}.")
        out[k] = v
    return out


class SpecialistIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=1000)
    purpose: str = Field(default="", max_length=2000)
    system_instructions: str = Field(default="", max_length=8000)
    provider: str = "groq"
    model: str | None = None
    settings: dict = Field(default_factory=dict)
    kb_ids: list[str] = Field(default_factory=list)


class KbIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=1000)


PREF_DEFAULTS = {"show_sources": True}


class PrefsIn(BaseModel):
    show_sources: bool | None = None


class ProviderKeyIn(BaseModel):
    key: str = Field(min_length=1, max_length=4096)


class RoleIn(BaseModel):
    role: Literal["reference", "instructions"]


class ChatIn(BaseModel):
    specialist_id: str
    message: str = Field(default="", max_length=8000)
    conversation_id: str | None = None
    regenerate: bool = False


def sse(obj: dict) -> str:
    return f"data: {json.dumps(obj)}\n\n"


def create_app(settings: Settings | None = None, *, repo: Repository | None = None,
               files: FileStore | None = None, embedder: EmbeddingProvider | None = None,
               provider_factory: Callable[[str, Settings], LLMProvider] = build_provider,
               start_queue: bool = True) -> FastAPI:
    settings = settings or Settings.from_env()
    data = Path(settings.data_dir)
    repo = repo or Repository(data / "vault.db")
    files = files or LocalFileStore(data / "files")
    key_store = KeyStore(data, repo)
    settings.app_keys.update(key_store.load())          # keys saved in the app override .env/shell keys
    state = {"embedder": embedder, "models": {}, "provider_status": {}, "guidance": {}, "embedder_check": None}
    queue_holder: dict = {}

    embedder_lock = threading.Lock()

    def get_embedder() -> EmbeddingProvider:
        if state["embedder"] is None:
            with embedder_lock:
                if state["embedder"] is None:
                    state["embedder"] = build_embedder(settings)
        return state["embedder"]

    class LazyEmbedder(EmbeddingProvider):  # lets the queue start before the model is loaded
        @property
        def model_id(self): return get_embedder().model_id
        @property
        def dimension(self): return get_embedder().dimension
        def embed_documents(self, texts): return get_embedder().embed_documents(texts)
        def embed_query(self, text): return get_embedder().embed_query(text)

    lazy = LazyEmbedder.__new__(LazyEmbedder)
    queue = ProcessingQueue(repo, files, lazy, settings)
    store = SqliteVectorStore(repo)
    chat_limiter = SlidingWindowLimiter(30, 60)
    upload_limiter = SlidingWindowLimiter(60, 60)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if start_queue:
            queue.recover()
        yield
        queue.shutdown()

    app = FastAPI(title="Vault.AI", docs_url=None, redoc_url=None, lifespan=lifespan)
    app.state.repo, app.state.queue, app.state.files = repo, queue, files

    @app.middleware("http")
    async def revalidate_ui_assets(request: Request, call_next):
        """Never let a browser keep an old app.js/style.css after an update."""
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    if settings.allowed_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(settings.allowed_origins),
                           allow_methods=["*"], allow_headers=["Content-Type"])

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, e: ApiError):
        return JSONResponse({"error": {"code": e.code, "message": e.message}}, status_code=e.status, headers=e.headers)

    @app.exception_handler(ProviderError)
    async def _provider_error(_: Request, e: ProviderError):
        h = {"Retry-After": str(int(e.retry_after))} if e.retry_after else None
        return JSONResponse({"error": {"code": e.code, "message": e.user_message}}, status_code=e.http_status, headers=h)

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, e: RequestValidationError):
        first = e.errors()[0] if e.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        return JSONResponse({"error": {"code": "invalid_request", "message": f"{where}: {first.get('msg', 'invalid input')}".strip(": ")}},
                            status_code=422)

    def need(obj, what):
        if not obj:
            raise ApiError(404, "not_found", f"{what} not found.")
        return obj

    def validated_settings(raw: dict) -> dict:
        try:
            return clean_settings(raw)
        except ValueError as e:
            raise ApiError(422, "invalid_request", str(e))

    # ── health / settings ──────────────────────────────────────────────────────
    @app.get("/api/health")
    async def health():
        e = state["embedder"]
        return {"ready": settings.ready(),
                "problems": [{"name": p.name, "required": p.required, "message": p.message} for p in settings.problems()],
                "embedder": {"kind": settings.embedder, "model": settings.embedding_model,
                             "dimension": settings.embedding_dim, "loaded": e is not None,
                             "last_check": state["embedder_check"]},
                "providers": providers_info(),
                "notes": list(ENV_NOTES),
                "limits": {"max_upload_mb": settings.max_upload_mb},
                "counts": {"chunks": repo.count_chunks()}}

    @app.post("/api/embedder/check")
    async def embedder_check():
        t = time.perf_counter()
        try:
            emb = get_embedder()
            vec = await asyncio.to_thread(emb.embed_query, "embedding self-test")
        except EmbeddingError as e:
            state["embedder_check"] = {"ok": False, "error": str(e)}
            raise ApiError(503, "embedding_unavailable", str(e))
        out = {"ok": True, "model": emb.model_id, "dimension": len(vec),
               "seconds": round(time.perf_counter() - t, 2)}
        state["embedder_check"] = out
        return out

    def providers_info() -> list[dict]:
        out = []
        for sp in SPECS.values():
            key = settings.key_for(sp.id)
            out.append({"id": sp.id, "label": sp.label, "local": sp.local, "needs_key": sp.key_required, "key_env": sp.key_env,
                        "configured": settings.key_usable(sp.id) if sp.key_required else True,
                        "placeholder": settings.key_placeholder(sp.id),
                        "source": settings.key_source(sp.id),
                        "last4": key[-4:] if len(key) >= 12 else None, "status": state["provider_status"].get(sp.id, "unchecked"),
                        "hint": sp.hint, "signup": sp.signup, "default_model": settings.default_model_for(sp.id) or None,
                        "base_url": settings.base_url_for(sp.id, sp.base_url) if sp.local else None})
        return out

    async def fetch_models(provider: str) -> dict:
        """Never raises for provider trouble: returns {'problem': ...} so the UI can stay calm and usable."""
        default = settings.default_model_for(provider) or None
        try:
            p = provider_factory(provider, settings)
            infos = await p.list_models()
        except ProviderError as e:
            state["provider_status"][provider] = STATUS_FOR.get(e.code, "error")
            return {"provider": provider, "default_model": default, "models": [], "hidden": {}, "problem": problem_for(e)}
        state["provider_status"][provider] = "ok"
        hidden: dict[str, int] = {}
        for m in infos:
            if m.kind != "chat":
                hidden[m.kind] = hidden.get(m.kind, 0) + 1
        return {"provider": provider, "default_model": default, "hidden": hidden,
                "models": [{"id": m.id, "context_window": m.context_window, "capabilities": vars(p.capabilities(m))}
                           for m in sorted(infos, key=lambda m: m.id) if m.kind == "chat"]}

    @app.get("/api/models")
    async def models(provider: str = "groq", refresh: bool = False):
        c = state["models"].get(provider)
        ttl = 300 if c and not c[1].get("problem") else 15
        if c and not refresh and time.monotonic() - c[0] < ttl:
            return c[1]
        out = await fetch_models(provider)
        state["models"][provider] = (time.monotonic(), out)
        return out

    @app.get("/api/providers")
    async def providers():
        return providers_info()

    @app.post("/api/provider/check")
    async def provider_check(provider: str = "groq"):
        out = await fetch_models(provider)
        state["models"][provider] = (time.monotonic(), out)
        return {"ok": "problem" not in out, "status": state["provider_status"].get(provider, "unchecked"),
                "models": len(out["models"]), "problem": out.get("problem")}

    @app.post("/api/providers/check")
    async def providers_check():
        ids = [sp.id for sp in SPECS.values() if (not sp.key_required) or settings.key_usable(sp.id)]
        outs = await asyncio.gather(*(fetch_models(i) for i in ids))
        for i, o in zip(ids, outs):
            state["models"][i] = (time.monotonic(), o)
        return [{"id": i, "ok": "problem" not in o, "status": state["provider_status"].get(i), "models": len(o["models"]),
                 "problem": o.get("problem")} for i, o in zip(ids, outs)]

    def key_provider(provider: str) -> ProviderSpec:
        sp = SPECS.get(provider)
        if sp is None:
            raise ApiError(404, "not_found", "Unknown provider.")
        if not sp.key_required:
            raise ApiError(400, "invalid_request", f"{sp.label} doesn't use an API key.")
        return sp

    def provider_info(provider: str) -> dict:
        return next(p for p in providers_info() if p["id"] == provider)

    @app.put("/api/providers/{provider}/key")
    async def save_provider_key(provider: str, body: ProviderKeyIn):
        sp = key_provider(provider)
        key = clean_key(body.key)
        if not key:
            raise ApiError(422, "invalid_request", "key: paste a key first.")
        if looks_like_placeholder(key):
            raise ApiError(422, "invalid_request", "key: that looks like an example placeholder. Paste your real key.")
        key_store.set(provider, key)
        settings.app_keys[provider] = key
        state["models"].pop(provider, None)
        state["provider_status"].pop(provider, None)
        return provider_info(sp.id)

    @app.delete("/api/providers/{provider}/key")
    async def delete_provider_key(provider: str):
        sp = key_provider(provider)
        key_store.delete(provider)
        settings.app_keys.pop(provider, None)
        state["models"].pop(provider, None)
        state["provider_status"].pop(provider, None)
        return provider_info(sp.id)

    @app.get("/api/preferences")
    async def get_prefs():
        return {k: repo.get_pref(k, v) for k, v in PREF_DEFAULTS.items()}

    @app.put("/api/preferences")
    async def put_prefs(body: PrefsIn):
        if body.show_sources is not None:
            repo.set_pref("show_sources", body.show_sources)
        return {k: repo.get_pref(k, v) for k, v in PREF_DEFAULTS.items()}

    @app.get("/api/overview")
    async def overview():
        return {"counts": repo.stats(), "recent_conversations": repo.recent_conversations(6), "recent_documents": repo.recent_documents(6)}

    def load_guidance(kb_ids: list[str]) -> list[dict]:
        """Text of files the user marked as instructions (trusted like their own instructions), capped and streamed."""
        out, budget = [], GUIDANCE_MAX_CHARS
        for d in repo.instruction_documents(kb_ids):
            if budget <= 0:
                break
            key = (d["id"], d["updated_at"])
            cached = state["guidance"].get(key)
            if cached is None:
                text, capped, path = "", False, files.path(d["id"])
                if path and d["detected_type"]:
                    try:
                        parts, n = [], 0
                        for sec in iter_sections(d["detected_type"], Source.from_path(path)):
                            parts.append(sec.text); n += len(sec.text)
                            if n > GUIDANCE_MAX_CHARS * 2:       # never read a giant file just for instructions
                                capped = True
                                break
                        text = "\n\n".join(parts).strip()
                    except IngestionError:
                        text = ""
                cached = state["guidance"][key] = (text, capped)
            text, capped = cached
            if not text:
                continue
            take = text[:budget]
            budget -= len(take)
            out.append({"filename": d["filename"], "kb_id": d["kb_id"], "text": take, "truncated": capped or len(take) < len(text), "chars": len(text)})
        return out

    # ── specialists ────────────────────────────────────────────────────────────
    @app.get("/api/specialists")
    async def list_specialists():
        return repo.list_specialists()

    def check_text_model(body: SpecialistIn) -> None:
        if body.provider not in SPECS:
            raise ApiError(422, "invalid_request", f"provider: unknown provider '{body.provider}'.")
        if body.model:
            kind = model_kind(body.provider, body.model)
            if kind != "chat":
                raise ApiError(422, "invalid_request", f'model: "{body.model}" is a {kind} model, not a text model. Choose a text model.')

    @app.post("/api/specialists", status_code=201)
    async def create_specialist(body: SpecialistIn):
        check_text_model(body)
        f = body.model_dump()
        f["settings"] = validated_settings(f["settings"])
        return repo.create_specialist(**f)

    @app.get("/api/specialists/{sid}")
    async def get_specialist(sid: str):
        return need(repo.get_specialist(sid), "Specialist")

    @app.put("/api/specialists/{sid}")
    async def update_specialist(sid: str, body: SpecialistIn):
        check_text_model(body)
        f = body.model_dump()
        f["settings"] = validated_settings(f["settings"])
        return need(repo.update_specialist(sid, **f), "Specialist")

    @app.delete("/api/specialists/{sid}", status_code=204)
    async def delete_specialist(sid: str):
        need(repo.delete_specialist(sid), "Specialist")

    # ── knowledge bases ────────────────────────────────────────────────────────
    @app.get("/api/kbs")
    async def list_kbs():
        return repo.list_kbs()

    @app.post("/api/kbs", status_code=201)
    async def create_kb(body: KbIn):
        return repo.create_kb(body.name.strip(), body.description)

    @app.get("/api/kbs/{kid}")
    async def get_kb(kid: str):
        return need(repo.get_kb(kid), "Knowledge base")

    @app.put("/api/kbs/{kid}")
    async def update_kb(kid: str, body: KbIn):
        return need(repo.update_kb(kid, name=body.name.strip(), description=body.description), "Knowledge base")

    @app.delete("/api/kbs/{kid}", status_code=204)
    async def delete_kb(kid: str):
        need(repo.get_kb(kid), "Knowledge base")
        for did in repo.delete_kb(kid):
            files.delete(did)

    # ── documents ──────────────────────────────────────────────────────────────
    @app.get("/api/kbs/{kid}/documents")
    async def list_documents(kid: str):
        need(repo.get_kb(kid), "Knowledge base")
        return repo.list_documents(kid)

    @app.post("/api/kbs/{kid}/documents", status_code=201)
    async def upload(kid: str, uploads: list[UploadFile] = File(..., alias="files")):
        need(repo.get_kb(kid), "Knowledge base")
        if len(uploads) > MAX_FILES_PER_REQUEST:
            raise ApiError(413, "too_many_files", f"Send at most {MAX_FILES_PER_REQUEST} files per request.")
        wait = upload_limiter.check()
        if wait:
            raise ApiError(429, "rate_limited", f"Too many uploads. Try again in {int(wait) + 1}s.")
        limit, out = settings.max_upload_bytes, []          # limit 0 = unlimited
        for up in uploads:
            try:
                name = safe_relpath(up.filename or "")  # keeps folder structure, drops ../ tricks
            except IngestionError:
                name = "unnamed"
            role = "instructions" if INSTR_NAME.match(name.rsplit("/", 1)[-1]) else "reference"
            tmp, sha, size, prefix, oversize = files.new_temp(), hashlib.sha256(), 0, None, False
            try:                                            # stream to disk in 1 MB pieces: memory stays flat for any file size
                with open(tmp, "wb") as fh:
                    while True:
                        piece = await up.read(1 << 20)
                        if not piece:
                            break
                        if prefix is None:
                            prefix = hashlib.sha256(piece[:65536]).hexdigest()
                        size += len(piece)
                        if limit and size > limit:
                            oversize = True
                            break
                        fh.write(piece); sha.update(piece)
            except OSError:
                files.discard(tmp)
                raise ApiError(507, "disk_full", "There isn't enough free disk space to store this file.")
            if oversize:
                files.discard(tmp)
                hh = (prefix or "") + ":oversize"
                existing = repo.find_document_by_hash(kid, hh)
                doc = existing or repo.create_document(kid, name, size, hh, status="failed", extraction_status="failed", role=role,
                                                       error=f"[validate] The file is larger than the {settings.max_upload_mb} MB limit.")
                out.append({"document": doc, "duplicate": bool(existing)})
                continue
            digest = sha.hexdigest()
            existing = repo.find_document_by_hash(kid, digest)
            if existing:
                files.discard(tmp)
                out.append({"document": existing, "duplicate": True})
                continue
            try:
                _, kind = detect_source(name, Source.from_path(tmp), limit)
            except IngestionError as e:  # rejected up-front: keep a record, store no file
                files.discard(tmp)
                doc = repo.create_document(kid, name, size, digest, status="failed", extraction_status="failed", role=role,
                                           error=f"[{e.stage}] {e.user_message}")
                out.append({"document": doc, "duplicate": False})
                continue
            doc = repo.create_document(kid, name, size, digest, detected_type=kind, role=role)
            files.adopt(tmp, doc["id"])
            queue.submit(doc["id"])
            out.append({"document": doc, "duplicate": False})
        return out

    @app.patch("/api/documents/{did}")
    async def set_document_role(did: str, body: RoleIn):
        need(repo.get_document(did), "Document")
        repo.update_document(did, role=body.role)
        return repo.get_document(did)

    @app.delete("/api/documents/{did}", status_code=204)
    async def delete_document(did: str):
        need(repo.delete_document(did), "Document")
        files.delete(did)

    @app.post("/api/documents/{did}/reprocess")
    async def reprocess(did: str):
        need(repo.get_document(did), "Document")
        if files.path(did) is None:
            raise ApiError(409, "nothing_to_retry",
                           "This file was rejected at upload, so there is nothing to retry. Delete it and upload a corrected file.")
        repo.update_document(did, status="queued", error=None)
        queue.submit(did)
        return repo.get_document(did)

    @app.get("/api/kbs/{kid}/search")
    async def search(kid: str, q: str, k: int = 5):
        need(repo.get_kb(kid), "Knowledge base")
        if not q.strip():
            raise ApiError(422, "invalid_request", "q: enter something to search for.")
        try:
            vec = await asyncio.to_thread(get_embedder().embed_query, q)
        except EmbeddingError as e:
            raise ApiError(503, "embedding_unavailable", str(e))
        hits = await asyncio.to_thread(store.search, vec, [kid], get_embedder().model_id,
                                       top_k=max(1, min(k, 20)), min_similarity=0.0)
        return [{"document_id": h.document_id, "filename": h.filename, "location": location_label(h.location),
                 "similarity": round(h.similarity, 3), "content": h.content} for h in hits]

    # ── conversations ──────────────────────────────────────────────────────────
    @app.get("/api/specialists/{sid}/guidance")
    async def specialist_guidance(sid: str):
        spec = need(repo.get_specialist(sid), "Specialist")
        return [{k: g[k] for k in ("filename", "kb_id", "truncated", "chars")} for g in load_guidance(spec["kb_ids"])]

    @app.get("/api/specialists/{sid}/conversations")
    async def list_conversations(sid: str):
        need(repo.get_specialist(sid), "Specialist")
        return repo.list_conversations(sid)

    @app.get("/api/conversations/{cid}")
    async def get_conversation(cid: str):
        c = need(repo.get_conversation(cid), "Conversation")
        return {**c, "messages": repo.list_messages(cid)}

    @app.delete("/api/conversations/{cid}", status_code=204)
    async def delete_conversation(cid: str):
        need(repo.delete_conversation(cid), "Conversation")

    # ── chat (RAG) ─────────────────────────────────────────────────────────────
    @app.post("/api/chat")
    async def chat(body: ChatIn):
        wait = chat_limiter.check()
        if wait:
            raise ApiError(429, "rate_limited", f"You're sending requests too quickly. Try again in {int(wait) + 1}s.",
                           {"Retry-After": str(int(wait) + 1)})
        spec = need(repo.get_specialist(body.specialist_id), "Specialist")
        model = spec["model"] or settings.default_model_for(spec["provider"])
        if not model:
            raise ApiError(400, "no_model", "This specialist has no model selected. Edit it and choose one.")
        kind = model_kind(spec["provider"], model)
        if kind != "chat":
            raise ApiError(400, "model_not_text", f'"{model}" is a {kind} model, not a text model, so it can\'t chat. '
                                                  "Edit the specialist and choose a text model.")
        provider = provider_factory(spec["provider"], settings)  # raises a clear error if not configured

        conv = None
        if body.conversation_id:
            conv = need(repo.get_conversation(body.conversation_id), "Conversation")
            if conv["specialist_id"] != spec["id"]:
                raise ApiError(404, "not_found", "Conversation not found.")
        if body.regenerate:
            if not conv:
                raise ApiError(400, "invalid_request", "Nothing to regenerate.")
            msgs = repo.list_messages(conv["id"])
            if msgs and msgs[-1]["role"] == "assistant":
                repo.delete_message(msgs[-1]["id"])
                msgs = msgs[:-1]
            if not msgs or msgs[-1]["role"] != "user":
                raise ApiError(400, "invalid_request", "Nothing to regenerate.")
            question, prior = msgs[-1]["content"], msgs[:-1]
        else:
            question = body.message.strip()
            if not question:
                raise ApiError(422, "invalid_request", "message: type a message first.")
            conv = conv or repo.create_conversation(spec["id"], question[:50])
            prior = repo.list_messages(conv["id"])
            repo.add_message(conv["id"], "user", question)
        history = [(m["role"], m["content"]) for m in prior]
        cfg = {**SPECIALIST_DEFAULTS, **{k: v for k, v in spec["settings"].items()}}
        cfg_ctx = int(cfg["max_context_tokens"])
        show = bool(repo.get_pref("show_sources", True))

        async def run() -> AsyncIterator[str]:
            try:
                hits = []
                use_kb = bool(spec["kb_ids"])
                if use_kb:
                    query = question
                    if len(question.split()) < 5:  # short follow-ups: add the previous user turn for context
                        prev = next((c for r, c in reversed(history) if r == "user"), "")
                        query = f"{prev} {question}".strip()
                    emb = get_embedder()
                    vec = await asyncio.to_thread(emb.embed_query, query)
                    hits = await asyncio.to_thread(store.search, vec, spec["kb_ids"], emb.model_id,
                                                   top_k=int(cfg["top_k"]), min_similarity=float(cfg["min_similarity"]))
                guidance = await asyncio.to_thread(load_guidance, spec["kb_ids"]) if use_kb else []
                built = build_prompt(spec["system_instructions"], history, question, hits, use_kb=use_kb, max_tokens=cfg_ctx, cite=show, guidance=[(g["filename"], g["text"]) for g in guidance])
                sources = [{"n": i, "document_id": h.document_id, "filename": h.filename, "location": location_label(h.location),
                            "snippet": h.content[:500], "similarity": round(h.similarity, 3)}
                           for i, h in enumerate(built.hits, start=1)]
                yield sse({"type": "meta", "conversation_id": conv["id"], "model": model, "sources": sources,
                           "searched": use_kb, "matched": len(sources), "show_sources": show,
                           "guidance": [{"filename": g["filename"], "truncated": g["truncated"]} for g in guidance]})
                full = ""
                async for tok in provider.stream(model, built.messages, temperature=float(cfg["temperature"]),
                                                 max_tokens=int(cfg["max_output_tokens"])):
                    full += tok
                    yield sse({"type": "token", "text": tok})
                if not full.strip():
                    raise ProviderBadRequest("The model returned an empty answer. Try again or pick another model.")
                clean, cited = sanitize_citations(full, len(sources) if show else 0)
                saved = [{**s, "cited": s["n"] in cited} for s in sources]
                msg = repo.add_message(conv["id"], "assistant", clean, saved)
                yield sse({"type": "done", "message_id": msg["id"], "text": clean, "cited": cited})
            except ProviderError as e:
                yield sse({"type": "error", "code": e.code, "message": e.user_message})
            except EmbeddingError as e:
                yield sse({"type": "error", "code": "embedding_unavailable", "message": str(e)})
            except asyncio.CancelledError:
                raise
            except Exception:
                yield sse({"type": "error", "code": "internal", "message": "Something went wrong while answering."})

        return StreamingResponse(run(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="ui")
    return app


def app_factory() -> FastAPI:
    load_env_file(Path(__file__).resolve().parent.parent / ".env")
    return create_app()
