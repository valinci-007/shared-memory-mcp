"""Settings, read from environment variables so every MCP client can set them in its config."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_list(name: str) -> list[str]:
    raw = os.environ.get(name, "")
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    # Where the embedded Qdrant store and the embedding model cache live. A fixed path in the
    # home folder, so Cursor, Claude and the HTTP server all find the same memories no matter
    # which working directory they start the server from.
    data_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("MEMORY_DATA_DIR", "~/.shared-memory-mcp")
        ).expanduser()
    )
    # Set to use a Qdrant server (e.g. the Docker one) instead of the embedded store.
    qdrant_url: str | None = field(default_factory=lambda: os.environ.get("MEMORY_QDRANT_URL") or None)
    qdrant_api_key: str | None = field(
        default_factory=lambda: os.environ.get("MEMORY_QDRANT_API_KEY") or None
    )
    collection: str = field(default_factory=lambda: os.environ.get("MEMORY_COLLECTION", "memories"))
    embedding_model: str = field(
        default_factory=lambda: os.environ.get("MEMORY_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )
    # HTTP transport only.
    http_token: str | None = field(default_factory=lambda: os.environ.get("MEMORY_HTTP_TOKEN") or None)
    allowed_hosts: list[str] = field(default_factory=lambda: _env_list("MEMORY_ALLOWED_HOSTS"))

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"

    model_dir: str | None = field(default_factory=lambda: os.environ.get("MEMORY_MODEL_DIR") or None)

    @property
    def model_cache_dir(self) -> Path:
        return Path(self.model_dir).expanduser() if self.model_dir else self.data_dir / "models"
