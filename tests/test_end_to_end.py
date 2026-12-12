"""End to end with the real fastembed model. Marked slow: the first run downloads ~64 MB.

Skip with:  pytest -m "not slow"
"""

import os
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

from shared_memory_mcp.embeddings import FastEmbedEmbedder
from shared_memory_mcp.store import MemoryStore

from conftest import REAL_MODEL_DIR

pytestmark = pytest.mark.slow

CLI = str(Path(sys.executable).with_name("shared-memory-mcp"))


@pytest.fixture(scope="module")
def real_embedder():
    e = FastEmbedEmbedder("BAAI/bge-small-en-v1.5", cache_dir=REAL_MODEL_DIR)
    e.warm_up()
    return e


def test_real_embeddings_find_memories_by_meaning(tmp_path, real_embedder):
    store = MemoryStore(real_embedder, path=tmp_path / "qdrant")
    try:
        assert real_embedder.dimension == 384
        store.save("I always use pnpm instead of npm for JavaScript projects", source="cursor")
        store.save("My sister's birthday is on March 3rd", source="chatgpt")
        store.save("Production database is Postgres 16 on RDS", source="claude")

        # No shared keywords with the stored text: this only works by meaning.
        top = store.search("which node package manager do I like?", top_k=3)
        assert top[0].text.startswith("I always use pnpm")
        assert top[0].score > top[1].score

        top = store.search("when should I send a family member a gift?", top_k=1)
        assert "birthday" in top[0].text
    finally:
        store.close()


def _stdio_params(data_dir: Path) -> StdioServerParameters:
    return StdioServerParameters(
        command=CLI,
        args=["--transport", "stdio"],
        env={
            "PATH": os.environ.get("PATH", ""),
            "HOME": os.environ.get("HOME", ""),
            "MEMORY_DATA_DIR": str(data_dir),
            "MEMORY_MODEL_DIR": str(REAL_MODEL_DIR),
        },
    )


async def test_stdio_server_subprocess_round_trip(tmp_path, real_embedder):
    # The same way Cursor / Claude launch it: a subprocess speaking MCP over stdin/stdout.
    async with Client(_stdio_params(tmp_path), read_timeout_seconds=120) as c:
        saved = await c.call_tool(
            "save_memory",
            {"text": "The office wifi password rotates every Monday", "tags": ["office"], "source": "claude"},
        )
        assert not saved.is_error, saved.content
        found = await c.call_tool("search_memory", {"query": "when does the wifi password change?"})
        assert found.structured_content["results"][0]["text"].startswith("The office wifi")

    # A new process (a different client starting later) sees the same memory.
    async with Client(_stdio_params(tmp_path), read_timeout_seconds=120) as c:
        recent = await c.call_tool("list_recent", {})
        assert recent.structured_content["total_memories"] == 1


async def test_second_stdio_server_on_same_embedded_store_explains_itself(tmp_path, real_embedder):
    async with Client(_stdio_params(tmp_path), read_timeout_seconds=120) as first:
        await first.call_tool("save_memory", {"text": "first process holds the store"})
        async with Client(_stdio_params(tmp_path), read_timeout_seconds=120) as second:
            res = await second.call_tool("list_recent", {})
            assert res.is_error
            assert "already open in another process" in res.content[0].text
