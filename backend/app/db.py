"""SQLite data-access layer. All SQL lives here; the rest of the app uses these methods."""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS specialists(
  id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
  purpose TEXT NOT NULL DEFAULT '', system_instructions TEXT NOT NULL DEFAULT '',
  provider TEXT NOT NULL DEFAULT 'groq', model TEXT, settings TEXT NOT NULL DEFAULT '{}',
  capabilities TEXT NOT NULL DEFAULT '{}', config_version INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS knowledge_bases(
  id TEXT PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS specialist_kbs(
  specialist_id TEXT NOT NULL REFERENCES specialists(id) ON DELETE CASCADE,
  kb_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
  PRIMARY KEY (specialist_id, kb_id));
CREATE TABLE IF NOT EXISTS documents(
  id TEXT PRIMARY KEY, kb_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
  filename TEXT NOT NULL, detected_type TEXT, size_bytes INTEGER NOT NULL, content_hash TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'queued', extraction_status TEXT NOT NULL DEFAULT 'pending',
  embedding_status TEXT NOT NULL DEFAULT 'pending', chunk_count INTEGER NOT NULL DEFAULT 0,
  error TEXT, role TEXT NOT NULL DEFAULT 'reference', created_at TEXT NOT NULL, updated_at TEXT NOT NULL, UNIQUE(kb_id, content_hash));
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  kb_id TEXT NOT NULL, chunk_index INTEGER NOT NULL, content TEXT NOT NULL,
  location TEXT NOT NULL DEFAULT '{}', embedding BLOB NOT NULL, embedding_model TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_chunks_kb ON chunks(kb_id);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
CREATE TABLE IF NOT EXISTS conversations(
  id TEXT PRIMARY KEY, specialist_id TEXT NOT NULL REFERENCES specialists(id) ON DELETE CASCADE,
  title TEXT NOT NULL DEFAULT 'New conversation', created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS messages(
  id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  role TEXT NOT NULL CHECK(role IN ('user','assistant')), content TEXT NOT NULL,
  sources TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL, seq INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS idx_msgs ON messages(conversation_id, seq);
CREATE TABLE IF NOT EXISTS app_settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

_JSON_COLS = {"settings", "capabilities", "location", "sources"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id() -> str:
    return uuid.uuid4().hex


def _row(r: sqlite3.Row | None) -> dict | None:
    if r is None:
        return None
    d = dict(r)
    for k in _JSON_COLS & d.keys():
        d[k] = json.loads(d[k])
    return d


class Repository:
    def __init__(self, path: str | Path):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._c = sqlite3.connect(str(path), check_same_thread=False)
        self._c.row_factory = sqlite3.Row
        with self._lock:
            self._c.execute("PRAGMA journal_mode=WAL")
            self._c.executescript(SCHEMA)
            self._migrate()

    def _migrate(self) -> None:
        """Upgrade databases created by earlier versions in place (never loses data)."""
        cols = {r["name"] for r in self._c.execute("PRAGMA table_info(documents)")}
        if "role" not in cols:
            self._c.execute("ALTER TABLE documents ADD COLUMN role TEXT NOT NULL DEFAULT 'reference'")
        self._c.commit()

    def _run(self, sql, args=()):
        with self._lock:
            cur = self._c.execute(sql, args)
            self._c.commit()
            return cur

    def _one(self, sql, args=()):
        with self._lock:
            return _row(self._c.execute(sql, args).fetchone())

    def _all(self, sql, args=()):
        with self._lock:
            return [_row(r) for r in self._c.execute(sql, args).fetchall()]

    # ── specialists ──
    def create_specialist(self, **f) -> dict:
        sid, t = new_id(), now()
        self._run("INSERT INTO specialists(id,name,description,purpose,system_instructions,provider,model,settings,capabilities,created_at,updated_at)"
                  " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                  (sid, f["name"], f.get("description", ""), f.get("purpose", ""), f.get("system_instructions", ""),
                   f.get("provider", "groq"), f.get("model"), json.dumps(f.get("settings", {})),
                   json.dumps(f.get("capabilities", {})), t, t))
        self.set_specialist_kbs(sid, f.get("kb_ids", []))
        return self.get_specialist(sid)

    def get_specialist(self, sid: str) -> dict | None:
        s = self._one("SELECT * FROM specialists WHERE id=?", (sid,))
        if s:
            s["kb_ids"] = self.specialist_kb_ids(sid)
        return s

    def list_specialists(self) -> list[dict]:
        rows = self._all("SELECT * FROM specialists ORDER BY updated_at DESC")
        for s in rows:
            s["kb_ids"] = self.specialist_kb_ids(s["id"])
        return rows

    def update_specialist(self, sid: str, **f) -> dict | None:
        cur = self.get_specialist(sid)
        if not cur:
            return None
        cols = ["name", "description", "purpose", "system_instructions", "provider", "model"]
        sets, args, changed = [], [], False
        for c in cols:
            if c in f:
                sets.append(f"{c}=?"); args.append(f[c]); changed |= f[c] != cur[c]
        for c in ("settings", "capabilities"):
            if c in f:
                sets.append(f"{c}=?"); args.append(json.dumps(f[c])); changed |= f[c] != cur[c]
        if "kb_ids" in f:
            changed |= set(f["kb_ids"]) != set(cur["kb_ids"])
            self.set_specialist_kbs(sid, f["kb_ids"])
        if changed:
            sets.append("config_version=config_version+1")
        sets.append("updated_at=?"); args.append(now())
        self._run(f"UPDATE specialists SET {','.join(sets)} WHERE id=?", (*args, sid))
        return self.get_specialist(sid)

    def delete_specialist(self, sid: str) -> bool:
        return self._run("DELETE FROM specialists WHERE id=?", (sid,)).rowcount > 0

    def set_specialist_kbs(self, sid: str, kb_ids: list[str]) -> None:
        with self._lock:
            self._c.execute("DELETE FROM specialist_kbs WHERE specialist_id=?", (sid,))
            for k in dict.fromkeys(kb_ids):
                if self._c.execute("SELECT 1 FROM knowledge_bases WHERE id=?", (k,)).fetchone():
                    self._c.execute("INSERT INTO specialist_kbs VALUES(?,?)", (sid, k))
            self._c.commit()

    def specialist_kb_ids(self, sid: str) -> list[str]:
        return [r["kb_id"] for r in self._all("SELECT kb_id FROM specialist_kbs WHERE specialist_id=? ORDER BY kb_id", (sid,))]

    # ── knowledge bases ──
    def create_kb(self, name: str, description: str = "") -> dict:
        kid, t = new_id(), now()
        self._run("INSERT INTO knowledge_bases VALUES(?,?,?,?,?)", (kid, name, description, t, t))
        return self.get_kb(kid)

    _KB_Q = ("SELECT k.*, (SELECT COUNT(*) FROM documents d WHERE d.kb_id=k.id) AS document_count,"
             " (SELECT COUNT(*) FROM documents d WHERE d.kb_id=k.id AND d.status='ready') AS ready_count,"
             " (SELECT COALESCE(SUM(chunk_count),0) FROM documents d WHERE d.kb_id=k.id) AS chunk_count"
             " FROM knowledge_bases k")

    def get_kb(self, kid: str) -> dict | None:
        return self._one(self._KB_Q + " WHERE k.id=?", (kid,))

    def list_kbs(self) -> list[dict]:
        return self._all(self._KB_Q + " ORDER BY k.updated_at DESC")

    def update_kb(self, kid: str, **f) -> dict | None:
        if not self.get_kb(kid):
            return None
        sets = [f"{c}=?" for c in ("name", "description") if c in f]
        args = [f[c] for c in ("name", "description") if c in f]
        self._run(f"UPDATE knowledge_bases SET {','.join(sets + ['updated_at=?'])} WHERE id=?", (*args, now(), kid))
        return self.get_kb(kid)

    def delete_kb(self, kid: str) -> list[str]:
        """Returns ids of documents removed so callers can delete the original files."""
        ids = [d["id"] for d in self.list_documents(kid)]
        self._run("DELETE FROM knowledge_bases WHERE id=?", (kid,))
        return ids

    # ── documents ──
    def create_document(self, kb_id, filename, size_bytes, content_hash, **f) -> dict:
        did, t = new_id(), now()
        self._run("INSERT INTO documents(id,kb_id,filename,detected_type,size_bytes,content_hash,status,extraction_status,embedding_status,error,role,created_at,updated_at)"
                  " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                  (did, kb_id, filename, f.get("detected_type"), size_bytes, content_hash, f.get("status", "queued"),
                   f.get("extraction_status", "pending"), f.get("embedding_status", "pending"), f.get("error"), f.get("role", "reference"), t, t))
        return self.get_document(did)

    def get_document(self, did: str) -> dict | None:
        return self._one("SELECT * FROM documents WHERE id=?", (did,))

    def find_document_by_hash(self, kb_id: str, content_hash: str) -> dict | None:
        return self._one("SELECT * FROM documents WHERE kb_id=? AND content_hash=?", (kb_id, content_hash))

    def list_documents(self, kb_id: str) -> list[dict]:
        return self._all("SELECT * FROM documents WHERE kb_id=? ORDER BY created_at DESC, rowid DESC", (kb_id,))

    def update_document(self, did: str, **f) -> None:
        allowed = {"detected_type", "status", "extraction_status", "embedding_status", "chunk_count", "error", "role"}
        keys = [k for k in f if k in allowed]
        self._run(f"UPDATE documents SET {','.join(f'{k}=?' for k in keys + ['updated_at'])} WHERE id=?",
                  (*[f[k] for k in keys], now(), did))

    def delete_document(self, did: str) -> bool:
        return self._run("DELETE FROM documents WHERE id=?", (did,)).rowcount > 0

    def instruction_documents(self, kb_ids: list[str]) -> list[dict]:
        if not kb_ids:
            return []
        q = ",".join("?" * len(kb_ids))
        return self._all(f"SELECT * FROM documents WHERE kb_id IN ({q}) AND role='instructions' AND status='ready' "
                         "ORDER BY created_at, rowid", tuple(kb_ids))

    def unfinished_documents(self) -> list[dict]:
        return self._all("SELECT * FROM documents WHERE status IN ('queued','processing')")

    # ── chunks / vectors ──
    def replace_chunks(self, doc_id: str, kb_id: str, model_id: str, rows: list[tuple[int, str, dict, list[float]]]) -> None:
        with self._lock:
            self._c.execute("DELETE FROM chunks WHERE document_id=?", (doc_id,))
            self._c.executemany(
                "INSERT INTO chunks(document_id,kb_id,chunk_index,content,location,embedding,embedding_model) VALUES(?,?,?,?,?,?,?)",
                [(doc_id, kb_id, i, text, json.dumps(loc), np.asarray(vec, dtype="float32").tobytes(), model_id)
                 for i, text, loc, vec in rows])
            self._c.commit()

    def load_chunks(self, kb_ids: list[str], model_id: str):
        """Return (metadata rows, float32 matrix) for ready documents in the given KBs."""
        if not kb_ids:
            return [], np.zeros((0, 0), dtype="float32")
        q = ",".join("?" * len(kb_ids))
        rows = self._all(
            f"SELECT c.id AS chunk_id, c.document_id, c.kb_id, d.filename, c.chunk_index, c.content, c.location, c.embedding "
            f"FROM chunks c JOIN documents d ON d.id=c.document_id "
            f"WHERE c.kb_id IN ({q}) AND c.embedding_model=? AND d.status='ready' AND d.role='reference'", (*kb_ids, model_id))
        if not rows:
            return [], np.zeros((0, 0), dtype="float32")
        mat = np.vstack([np.frombuffer(r.pop("embedding"), dtype="float32") for r in rows])
        return rows, mat

    def count_chunks(self, document_id: str | None = None) -> int:
        if document_id:
            return self._one("SELECT COUNT(*) AS n FROM chunks WHERE document_id=?", (document_id,))["n"]
        return self._one("SELECT COUNT(*) AS n FROM chunks")["n"]

    # ── conversations ──
    def create_conversation(self, specialist_id: str, title: str) -> dict:
        cid, t = new_id(), now()
        self._run("INSERT INTO conversations VALUES(?,?,?,?,?)", (cid, specialist_id, title[:80] or "New conversation", t, t))
        return self.get_conversation(cid)

    def get_conversation(self, cid: str) -> dict | None:
        return self._one("SELECT * FROM conversations WHERE id=?", (cid,))

    def list_conversations(self, specialist_id: str) -> list[dict]:
        return self._all("SELECT * FROM conversations WHERE specialist_id=? ORDER BY updated_at DESC, rowid DESC", (specialist_id,))

    def delete_conversation(self, cid: str) -> bool:
        return self._run("DELETE FROM conversations WHERE id=?", (cid,)).rowcount > 0

    def add_message(self, cid: str, role: str, content: str, sources: list | None = None) -> dict:
        mid = new_id()
        with self._lock:
            seq = (self._c.execute("SELECT COALESCE(MAX(seq),0)+1 FROM messages WHERE conversation_id=?", (cid,)).fetchone()[0])
            self._c.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
                            (mid, cid, role, content, json.dumps(sources or []), now(), seq))
            self._c.execute("UPDATE conversations SET updated_at=? WHERE id=?", (now(), cid))
            self._c.commit()
        return self._one("SELECT * FROM messages WHERE id=?", (mid,))

    def list_messages(self, cid: str) -> list[dict]:
        return self._all("SELECT * FROM messages WHERE conversation_id=? ORDER BY seq", (cid,))

    def delete_message(self, mid: str) -> None:
        self._run("DELETE FROM messages WHERE id=?", (mid,))

    # ── chunks (streaming ingestion) ──
    def delete_chunks(self, doc_id: str) -> None:
        self._run("DELETE FROM chunks WHERE document_id=?", (doc_id,))

    def append_chunks(self, doc_id: str, kb_id: str, model_id: str, rows: list) -> None:
        with self._lock:
            self._c.executemany(
                "INSERT INTO chunks(document_id,kb_id,chunk_index,content,location,embedding,embedding_model) VALUES(?,?,?,?,?,?,?)",
                [(doc_id, kb_id, i, text, json.dumps(loc), np.asarray(vec, dtype="float32").tobytes(), model_id) for i, text, loc, vec in rows])
            self._c.commit()

    # ── preferences ──
    def get_pref(self, key: str, default=None):
        r = self._one("SELECT value FROM app_settings WHERE key=?", (key,))
        return json.loads(r["value"]) if r else default

    def set_pref(self, key: str, value) -> None:
        self._run("INSERT INTO app_settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, json.dumps(value)))

    def delete_pref(self, key: str) -> None:
        self._run("DELETE FROM app_settings WHERE key=?", (key,))

    # ── overview ──
    def stats(self) -> dict:
        n = lambda sql: self._one(sql)["n"]
        return {"specialists": n("SELECT COUNT(*) AS n FROM specialists"), "knowledge_bases": n("SELECT COUNT(*) AS n FROM knowledge_bases"),
                "documents": n("SELECT COUNT(*) AS n FROM documents"),
                "documents_ready": n("SELECT COUNT(*) AS n FROM documents WHERE status='ready'"),
                "documents_failed": n("SELECT COUNT(*) AS n FROM documents WHERE status='failed'"),
                "documents_active": n("SELECT COUNT(*) AS n FROM documents WHERE status IN ('queued','processing')"),
                "chunks": n("SELECT COUNT(*) AS n FROM chunks"), "conversations": n("SELECT COUNT(*) AS n FROM conversations"),
                "messages": n("SELECT COUNT(*) AS n FROM messages")}

    def recent_conversations(self, limit: int = 6) -> list[dict]:
        return self._all("SELECT c.*, s.name AS specialist_name FROM conversations c JOIN specialists s ON s.id=c.specialist_id "
                         "ORDER BY c.updated_at DESC, c.rowid DESC LIMIT ?", (limit,))

    def recent_documents(self, limit: int = 6) -> list[dict]:
        return self._all("SELECT d.*, k.name AS kb_name FROM documents d JOIN knowledge_bases k ON k.id=d.kb_id "
                         "ORDER BY d.created_at DESC, d.rowid DESC LIMIT ?", (limit,))
