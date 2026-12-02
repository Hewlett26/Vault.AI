import re
import zlib

import numpy as np

from app.embeddings.base import EmbeddingError, EmbeddingProvider
from app.providers.base import LLMProvider, ModelCapabilities, ModelInfo

STOP = {"the", "a", "an", "of", "is", "to", "in", "and", "what", "how", "do", "does", "are", "for", "on", "it", "with", "can"}


class FakeEmbedder(EmbeddingProvider):
    """Deterministic bag-of-words hashing embedder: proves the pipeline, NOT real semantic quality."""
    model_id, dimension = "fake-hash-384", 384

    def __init__(self):
        self.fail = False
        self.calls = 0

    def _vec(self, text):
        v = np.zeros(self.dimension, dtype="float32")
        for w in re.findall(r"\w+", text.lower()):
            if w not in STOP:
                v[zlib.crc32(w.encode()) % self.dimension] += 1.0
        n = np.linalg.norm(v)
        return (v / n if n else v).tolist()

    def embed_documents(self, texts):
        self.calls += 1
        if self.fail:
            raise EmbeddingError("The embedding model is unavailable (test).")
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class FakeProvider(LLMProvider):
    id = "fake"

    def __init__(self, reply=None, error=None, models_error=None):
        self.reply, self.error, self.models_error, self.calls = reply, error, models_error, []

    async def list_models(self):
        if self.models_error:
            raise self.models_error
        return [ModelInfo("fake-model", 8192), ModelInfo("whisper-large-v3", None, kind="audio"),
                ModelInfo("llama-guard-4", None, kind="safety")]

    def capabilities(self, m):
        return ModelCapabilities(streaming=True, context_window=m.context_window if m else None)

    async def generate(self, *a, **k):
        raise NotImplementedError

    async def stream(self, model, messages, *, temperature=0.2, max_tokens=None):
        self.calls.append({"model": model, "messages": list(messages), "temperature": temperature})
        if self.error:
            raise self.error
        if self.reply is not None:
            text = self.reply
        else:
            user, system = messages[-1].content, messages[0].content
            m = re.search(r'<source id="1"[^>]*>\n(.*?)\n</source>', user, re.S)
            if m:
                text = f"Based on your documents: {m.group(1)[:60]} [1]"
            elif "NO passage matched" in system:
                text = "I couldn't find that in your documents."
            else:
                text = "Hello from the fake model."
        for i in range(0, len(text), 12):
            yield text[i:i + 12]
