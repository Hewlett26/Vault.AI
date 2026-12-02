"""Dev/test server: real app + real API, but FAKE embedder/LLM (no network, no quota). For UI smoke tests only."""
import asyncio
import os
import sys
import tempfile

import uvicorn

from app.config import Settings
from app.main import create_app
from app.providers.base import ProviderAuthError
from tests.fakes import FakeEmbedder, FakeProvider

FLAG = sys.argv[2] if len(sys.argv) > 2 else ""   # if this file exists, the fake Groq rejects the key


class P(FakeProvider):
    async def list_models(self):
        if FLAG and os.path.exists(FLAG):
            raise ProviderAuthError("The AI provider rejected the configured API key.")
        return await super().list_models()

    async def stream(self, model, messages, **k):
        if "SLOW" in messages[-1].content:
            await asyncio.sleep(1.2)
        self.reply = ('Hi <img src=x onerror="window.__pwned=1"> <script>window.__pwned=2</script> '
                      '[click](javascript:alert(1)) `a[9]` end [1] [7]') if "XSS" in messages[-1].content else None
        async for t in super().stream(model, messages, **k):
            yield t


if __name__ == "__main__":
    s = Settings(data_dir=tempfile.mkdtemp(), groq_api_key="gsk_fake_key", min_similarity=0.2, chunk_size=400, chunk_overlap=50)
    uvicorn.run(create_app(s, embedder=FakeEmbedder(), provider_factory=lambda n, st: P()), host="127.0.0.1",
                port=int(sys.argv[1]), log_level="warning")
