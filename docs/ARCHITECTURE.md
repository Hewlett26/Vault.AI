# Vault.AI architecture (v2)

```
Browser (GitHub Pages, static Next.js export)
   │  Supabase JS (anon key + user session)  ──►  Supabase: Auth + Postgres/pgvector + RLS
   │  fetch(API_URL, Authorization: Bearer <supabase JWT>)
   ▼
FastAPI backend (Hugging Face Space / container / localhost)
   ├─ auth.py        verifies the JWT (HS256 locally, else asks Supabase)
   ├─ providers/     LLMProvider interface → groq.py (only Groq today)
   ├─ embeddings/    EmbeddingProvider interface → local MiniLM
   ├─ ingestion/     detect → parse → chunk   (embed + store: Phase 4)
   └─ calls Supabase REST with the USER's JWT, so RLS applies to every query
```
