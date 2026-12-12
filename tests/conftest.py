import hashlib
import math
import os
import re
from pathlib import Path

import pytest

from shared_memory_mcp.store import MemoryStore

REAL_MODEL_DIR = Path(os.environ.get("MEMORY_MODEL_DIR", "~/.shared-memory-mcp/models")).expanduser()


class FakeEmbedder:
    """Deterministic bag-of-words embedder: texts that share words are close. Fast, no model."""

    dimension = 64

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            idx = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def store(tmp_path, embedder):
    s = MemoryStore(embedder, path=tmp_path / "qdrant")
    yield s
    s.close()
