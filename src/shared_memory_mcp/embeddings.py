"""Local text embeddings with fastembed (ONNX, CPU, no API key)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Protocol


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    """Loads the model on first use, so the MCP handshake is not held up by a model load."""

    def __init__(self, model_name: str, cache_dir: Path | None = None) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding

                if self.cache_dir is not None:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                self._model = TextEmbedding(
                    self.model_name,
                    cache_dir=str(self.cache_dir) if self.cache_dir else None,
                )
            return self._model

    def warm_up(self) -> None:
        """Download (if needed) and load the model."""
        self._load()

    @property
    def dimension(self) -> int:
        from fastembed import TextEmbedding

        for info in TextEmbedding.list_supported_models():
            if info["model"].lower() == self.model_name.lower():
                return int(info["dim"])
        # Not in fastembed's table (e.g. a custom model): measure it.
        return len(self.embed_query("dimension probe"))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._load().embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        # query_embed adds the model's query prefix where it has one (bge does).
        return next(iter(self._load().query_embed(text))).tolist()
