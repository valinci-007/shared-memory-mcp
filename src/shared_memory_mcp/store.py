"""Memory storage on Qdrant: embedded (a folder on disk) or a Qdrant server such as the Docker one."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from qdrant_client import QdrantClient, models

from .embeddings import Embedder

MAX_TEXT_CHARS = 20_000


class StoreLockedError(RuntimeError):
    """The embedded store folder is already open in another process."""


@dataclass
class Memory:
    id: str
    text: str
    tags: list[str] = field(default_factory=list)
    source: str | None = None
    created_at: str = ""
    score: float | None = None

    def to_dict(self) -> dict:
        data = {
            "id": self.id,
            "text": self.text,
            "tags": self.tags,
            "source": self.source,
            "created_at": self.created_at,
        }
        if self.score is not None:
            data["score"] = round(self.score, 4)
        return data


def _clean_tags(tags: list[str] | None) -> list[str]:
    seen: list[str] = []
    for tag in tags or []:
        tag = tag.strip().lower()
        if tag and tag not in seen:
            seen.append(tag)
    return seen


def _clean_source(source: str | None) -> str | None:
    source = (source or "").strip().lower()
    return source or None


def _filter(tags: list[str] | None, source: str | None) -> models.Filter | None:
    conditions: list[models.Condition] = []
    tags = _clean_tags(tags)
    source = _clean_source(source)
    if tags:
        conditions.append(models.FieldCondition(key="tags", match=models.MatchAny(any=tags)))
    if source:
        conditions.append(models.FieldCondition(key="source", match=models.MatchValue(value=source)))
    return models.Filter(must=conditions) if conditions else None


def _to_memory(point_id, payload: dict | None, score: float | None = None) -> Memory:
    payload = payload or {}
    return Memory(
        id=str(point_id),
        text=payload.get("text", ""),
        tags=list(payload.get("tags") or []),
        source=payload.get("source"),
        created_at=payload.get("created_at", ""),
        score=score,
    )


class MemoryStore:
    def __init__(
        self,
        embedder: Embedder,
        *,
        collection: str = "memories",
        path: Path | str | None = None,
        url: str | None = None,
        api_key: str | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        """Open the store. Give exactly one of `client`, `url` (Qdrant server) or `path` (embedded)."""
        self.embedder = embedder
        self.collection = collection
        # Embedded Qdrant is not safe for concurrent use; the HTTP transport can run tools in
        # parallel threads, so every operation takes this lock.
        self._lock = threading.Lock()

        if client is not None:
            self.client = client
            self.is_local = url is None
        elif url:
            self.client = QdrantClient(url=url, api_key=api_key)
            self.is_local = False
        else:
            if path is None:
                raise ValueError("MemoryStore needs a path (embedded Qdrant) or a url (Qdrant server)")
            Path(path).mkdir(parents=True, exist_ok=True)
            try:
                self.client = QdrantClient(path=str(path))
            except RuntimeError as exc:
                if "already accessed" in str(exc):
                    raise StoreLockedError(
                        f"The memory store at {path} is already open in another process "
                        "(embedded Qdrant allows one process at a time). Either connect this client "
                        "to the running HTTP server instead of starting another stdio server, or run "
                        "Qdrant in Docker and set MEMORY_QDRANT_URL. See the README."
                    ) from exc
                raise
            self.is_local = True

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        dim = self.embedder.dimension
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )
            if not self.is_local:
                # A Qdrant server needs these indexes for filtering and for ordering by date;
                # embedded Qdrant ignores payload indexes.
                for key, schema in (
                    ("created_at_ts", models.PayloadSchemaType.FLOAT),
                    ("tags", models.PayloadSchemaType.KEYWORD),
                    ("source", models.PayloadSchemaType.KEYWORD),
                ):
                    self.client.create_payload_index(self.collection, key, schema)
            return

        existing = self.client.get_collection(self.collection).config.params.vectors
        size = existing.size if isinstance(existing, models.VectorParams) else None
        if size is not None and size != dim:
            raise RuntimeError(
                f"Collection '{self.collection}' stores {size}-dimension vectors but the embedding "
                f"model makes {dim}-dimension ones. Use the model the memories were saved with, or "
                "set MEMORY_COLLECTION to a new name."
            )

    def save(
        self, text: str, tags: list[str] | None = None, source: str | None = None
    ) -> Memory:
        text = (text or "").strip()
        if not text:
            raise ValueError("text must not be empty")
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError(f"text is {len(text)} characters; the limit is {MAX_TEXT_CHARS}")

        now = datetime.now(timezone.utc)
        memory = Memory(
            id=str(uuid.uuid4()),
            text=text,
            tags=_clean_tags(tags),
            source=_clean_source(source),
            created_at=now.isoformat(timespec="seconds"),
        )
        vector = self.embedder.embed_documents([text])[0]
        payload = memory.to_dict() | {"created_at_ts": now.timestamp()}
        payload.pop("id")
        with self._lock:
            self.client.upsert(
                self.collection,
                points=[models.PointStruct(id=memory.id, vector=vector, payload=payload)],
                wait=True,
            )
        return memory

    def search(
        self,
        query: str,
        top_k: int = 5,
        tags: list[str] | None = None,
        source: str | None = None,
    ) -> list[Memory]:
        query = (query or "").strip()
        if not query:
            raise ValueError("query must not be empty")
        top_k = max(1, min(int(top_k), 50))
        vector = self.embedder.embed_query(query)
        with self._lock:
            result = self.client.query_points(
                self.collection,
                query=vector,
                limit=top_k,
                query_filter=_filter(tags, source),
                with_payload=True,
            )
        return [_to_memory(p.id, p.payload, p.score) for p in result.points]

    def list_recent(
        self, limit: int = 10, tags: list[str] | None = None, source: str | None = None
    ) -> list[Memory]:
        limit = max(1, min(int(limit), 100))
        with self._lock:
            points, _ = self.client.scroll(
                self.collection,
                limit=limit,
                scroll_filter=_filter(tags, source),
                order_by=models.OrderBy(key="created_at_ts", direction=models.Direction.DESC),
                with_payload=True,
                with_vectors=False,
            )
        return [_to_memory(p.id, p.payload) for p in points]

    def get(self, memory_id: str) -> Memory | None:
        try:
            uuid.UUID(memory_id)
        except (ValueError, TypeError, AttributeError):
            return None
        with self._lock:
            found = self.client.retrieve(self.collection, [memory_id], with_payload=True)
        return _to_memory(found[0].id, found[0].payload) if found else None

    def delete(self, memory_id: str) -> Memory | None:
        """Delete one memory. Returns what was deleted, or None if there was no such memory."""
        memory = self.get(memory_id)
        if memory is None:
            return None
        with self._lock:
            self.client.delete(
                self.collection,
                points_selector=models.PointIdsList(points=[memory_id]),
                wait=True,
            )
        return memory

    def count(self) -> int:
        with self._lock:
            return self.client.count(self.collection, exact=True).count

    def close(self) -> None:
        self.client.close()
