"""The MCP server: four memory tools over stdio (Cursor, Claude) or streamable HTTP (ChatGPT)."""

from __future__ import annotations

import argparse
import hmac
import logging
import sys
import threading
from collections.abc import Callable
from typing import Annotated, Any

import anyio
from pydantic import BaseModel, Field
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations

from . import __version__
from .config import Settings
from .embeddings import FastEmbedEmbedder
from .store import MemoryStore

log = logging.getLogger("shared_memory_mcp")

INSTRUCTIONS = """\
A long-term memory shared by all of the user's AI assistants (Cursor, Claude, ChatGPT and others).
What one assistant saves, the others can find later.

- Search it (search_memory) when earlier context could help: the user's preferences, projects,
  decisions, people, or anything they say they told you before.
- Save to it (save_memory) when the user asks you to remember something, or states a lasting fact
  or preference worth knowing in a later conversation. Save one self-contained fact per memory,
  written so it makes sense without this conversation. Set `source` to the app you are running in.
- Do not save secrets such as passwords, API keys or tokens.
"""


class MemoryOut(BaseModel):
    id: str
    text: str
    tags: list[str]
    source: str | None
    created_at: str
    score: float | None = Field(default=None, description="Similarity to the query, 0-1 (search only)")


class SaveResult(BaseModel):
    saved: MemoryOut


class SearchResult(BaseModel):
    query: str
    results: list[MemoryOut]


class ListResult(BaseModel):
    total_memories: int
    results: list[MemoryOut]


class DeleteResult(BaseModel):
    deleted: MemoryOut


def _out(memory) -> MemoryOut:
    return MemoryOut(**memory.to_dict())


class StoreHolder:
    """Opens the store on first use. If opening fails (for example because another process holds
    the embedded store), each tool call reports why and tries again, instead of the server dying."""

    def __init__(self, factory: Callable[[], MemoryStore]) -> None:
        self._factory = factory
        self._store: MemoryStore | None = None
        self._lock = threading.Lock()

    def get(self) -> MemoryStore:
        with self._lock:
            if self._store is None:
                self._store = self._factory()
            return self._store

    def close(self) -> None:
        with self._lock:
            if self._store is not None:
                self._store.close()
                self._store = None


def build_server(store: MemoryStore | StoreHolder) -> MCPServer:
    holder = store if isinstance(store, StoreHolder) else StoreHolder(lambda: store)

    async def run(fn: Callable[[MemoryStore], Any]) -> Any:
        def call() -> Any:
            try:
                store = holder.get()
            except Exception as exc:
                # Locked store, model/collection mismatch, Qdrant server down: tell the model why.
                raise ToolError(f"Could not open the memory store: {exc}") from exc
            try:
                return fn(store)
            except ValueError as exc:
                raise ToolError(str(exc)) from exc

        # Embedding and Qdrant calls are blocking; keep them off the event loop.
        return await anyio.to_thread.run_sync(call)

    mcp = MCPServer(
        name="shared-memory",
        title="Shared Memory",
        version=__version__,
        instructions=INSTRUCTIONS,
    )

    @mcp.tool(
        annotations=ToolAnnotations(title="Save memory", read_only_hint=False, destructive_hint=False),
    )
    async def save_memory(
        text: Annotated[str, Field(description="The memory: one self-contained fact, preference or note.")],
        tags: Annotated[
            list[str] | None,
            Field(description="Optional short labels, e.g. ['work', 'python']. Stored lowercase."),
        ] = None,
        source: Annotated[
            str | None,
            Field(description="Which app is saving this, e.g. 'cursor', 'claude', 'chatgpt'."),
        ] = None,
    ) -> SaveResult:
        """Save a memory to the long-term memory shared by all of the user's AI assistants."""
        memory = await run(lambda s: s.save(text, tags=tags, source=source))
        return SaveResult(saved=_out(memory))

    @mcp.tool(annotations=ToolAnnotations(title="Search memory", read_only_hint=True))
    async def search_memory(
        query: Annotated[str, Field(description="What to look for, in plain words. Matched by meaning, not keywords.")],
        top_k: Annotated[int, Field(description="How many memories to return (1-50).", ge=1, le=50)] = 5,
        tags: Annotated[
            list[str] | None,
            Field(description="Optional: only memories with at least one of these tags."),
        ] = None,
        source: Annotated[
            str | None,
            Field(description="Optional: only memories saved by this app, e.g. 'cursor'."),
        ] = None,
    ) -> SearchResult:
        """Search the shared memory by meaning. Returns the closest memories, best first, each with a
        similarity score. Scores are only meaningful relative to each other: the top results are not
        always relevant, so read them and ignore any that do not fit the question."""
        memories = await run(lambda s: s.search(query, top_k=top_k, tags=tags, source=source))
        return SearchResult(query=query, results=[_out(m) for m in memories])

    @mcp.tool(annotations=ToolAnnotations(title="List recent memories", read_only_hint=True))
    async def list_recent(
        limit: Annotated[int, Field(description="How many memories to return (1-100).", ge=1, le=100)] = 10,
        tags: Annotated[
            list[str] | None,
            Field(description="Optional: only memories with at least one of these tags."),
        ] = None,
        source: Annotated[
            str | None,
            Field(description="Optional: only memories saved by this app, e.g. 'chatgpt'."),
        ] = None,
    ) -> ListResult:
        """List the most recently saved memories, newest first."""
        memories = await run(lambda s: s.list_recent(limit=limit, tags=tags, source=source))
        total = await run(lambda s: s.count())
        return ListResult(total_memories=total, results=[_out(m) for m in memories])

    @mcp.tool(
        annotations=ToolAnnotations(title="Delete memory", destructive_hint=True, idempotent_hint=True),
    )
    async def delete_memory(
        memory_id: Annotated[str, Field(description="The id of the memory, as returned by the other tools.")],
    ) -> DeleteResult:
        """Delete one memory by its id. Only do this when the user asks, or a memory is clearly wrong."""
        memory = await run(lambda s: s.delete(memory_id))
        if memory is None:
            raise ToolError(f"No memory with id {memory_id!r}")
        return DeleteResult(deleted=_out(memory))

    @mcp.custom_route("/health", methods=["GET"])
    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "version": __version__})

    return mcp


def make_store(settings: Settings) -> MemoryStore:
    embedder = FastEmbedEmbedder(settings.embedding_model, cache_dir=settings.model_cache_dir)
    if settings.qdrant_url:
        return MemoryStore(
            embedder, collection=settings.collection, url=settings.qdrant_url, api_key=settings.qdrant_api_key
        )
    return MemoryStore(embedder, collection=settings.collection, path=settings.qdrant_path)


class TokenAuthMiddleware:
    """Optional shared-secret check for the HTTP transport.

    A request passes with `Authorization: Bearer <token>`, or when its path starts with
    `/<token>/` (that prefix is removed), for clients like ChatGPT that can only be given a URL.
    /health stays open.
    """

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self.token = token
        self.prefix = f"/{token}"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] == "/health":
            await self.app(scope, receive, send)
            return

        auth = ""
        for name, value in scope.get("headers", []):
            if name == b"authorization":
                auth = value.decode("latin-1")
        if auth.lower().startswith("bearer ") and hmac.compare_digest(auth[7:].strip(), self.token):
            await self.app(scope, receive, send)
            return

        path: str = scope["path"]
        if path.startswith(self.prefix + "/") and hmac.compare_digest(path[: len(self.prefix)], self.prefix):
            new_path = path[len(self.prefix):]
            scope = dict(scope, path=new_path, raw_path=new_path.encode())
            await self.app(scope, receive, send)
            return

        await PlainTextResponse("Unauthorized", status_code=401)(scope, receive, send)


def build_http_app(mcp: MCPServer, settings: Settings, host: str) -> ASGIApp:
    if settings.allowed_hosts == ["*"]:
        security = TransportSecuritySettings(enable_dns_rebinding_protection=False)
    else:
        allowed = ["127.0.0.1:*", "localhost:*", "[::1]:*", "127.0.0.1", "localhost"]
        for h in settings.allowed_hosts:
            allowed += [h, f"{h}:*"]
        security = TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=allowed)

    app: ASGIApp = mcp.streamable_http_app(
        streamable_http_path="/mcp", transport_security=security, host=host
    )
    if settings.http_token:
        app = TokenAuthMiddleware(app, settings.http_token)
    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="shared-memory-mcp",
        description="Shared long-term memory MCP server (Qdrant + local fastembed embeddings).",
    )
    parser.add_argument(
        "--transport", choices=["stdio", "http"], default="stdio",
        help="stdio for Cursor/Claude launching the server; http for streamable HTTP at /mcp (default: stdio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765)")
    parser.add_argument(
        "--download-model", action="store_true",
        help="Download the embedding model and exit (run this once before connecting clients)",
    )
    args = parser.parse_args(argv)

    # stdout belongs to the MCP protocol in stdio mode: log to stderr only.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(levelname)s %(name)s: %(message)s")
    settings = Settings()

    if args.download_model:
        FastEmbedEmbedder(settings.embedding_model, cache_dir=settings.model_cache_dir).warm_up()
        print(f"Model {settings.embedding_model} is ready in {settings.model_cache_dir}", file=sys.stderr)
        return

    where = settings.qdrant_url or str(settings.qdrant_path)
    holder = StoreHolder(lambda: make_store(settings))
    mcp = build_server(holder)

    if args.transport == "stdio":
        log.info("shared-memory-mcp %s on stdio, store: %s", __version__, where)

        # Open the store and load the model in the background so the first tool call is fast,
        # without holding up the MCP handshake.
        def warm() -> None:
            try:
                holder.get().embedder.embed_query("warm up")  # type: ignore[attr-defined]
            except Exception as exc:  # reported to the model on the next tool call
                log.warning("Store not ready yet: %s", exc)

        threading.Thread(target=warm, daemon=True).start()
        try:
            anyio.run(mcp.run_stdio_async)
        finally:
            holder.close()
        return

    # HTTP: one long-running process owns the store; open it now so problems show at startup.
    try:
        store = holder.get()
        store.embedder.embed_query("warm up")  # type: ignore[attr-defined]
    except Exception as exc:
        sys.exit(f"Could not open the memory store: {exc}")

    if args.host not in ("127.0.0.1", "localhost", "::1") and not settings.http_token:
        log.warning("Listening on %s with no MEMORY_HTTP_TOKEN: anyone who can reach it can read "
                    "and change your memories.", args.host)

    import uvicorn

    app = build_http_app(mcp, settings, args.host)
    log.info("shared-memory-mcp %s on http://%s:%d/mcp, store: %s (%d memories)",
             __version__, args.host, args.port, where, store.count())
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        holder.close()


if __name__ == "__main__":
    main()
