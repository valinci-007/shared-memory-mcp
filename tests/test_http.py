"""Streamable HTTP transport (what ChatGPT uses): a real uvicorn server on a free port."""

import socket
import threading
import time
from contextlib import contextmanager
from dataclasses import replace

import httpx
import httpx2
import pytest
import uvicorn
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from shared_memory_mcp.config import Settings
from shared_memory_mcp.server import build_http_app, build_server

INIT = {
    "jsonrpc": "2.0", "id": 1, "method": "initialize",
    "params": {"protocolVersion": "2025-06-18", "capabilities": {},
               "clientInfo": {"name": "test", "version": "0"}},
}
MCP_HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json"}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def serve(store, **overrides):
    settings = replace(Settings(), **overrides)
    app = build_http_app(build_server(store), settings, "127.0.0.1")
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("server did not start")
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


async def test_tools_work_over_streamable_http(store):
    with serve(store, http_token=None, allowed_hosts=[]) as base:
        async with Client(f"{base}/mcp") as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert names == {"save_memory", "search_memory", "list_recent", "delete_memory"}
            saved = await c.call_tool("save_memory", {"text": "chatgpt saw this over http", "source": "chatgpt"})
            assert not saved.is_error
            found = await c.call_tool("search_memory", {"query": "over http"})
            assert found.structured_content["results"][0]["source"] == "chatgpt"


def test_health_endpoint(store):
    with serve(store, http_token="s3cret", allowed_hosts=[]) as base:
        r = httpx.get(f"{base}/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"


def test_token_is_required_when_set(store):
    with serve(store, http_token="s3cret", allowed_hosts=[]) as base:
        assert httpx.post(f"{base}/mcp", json=INIT, headers=MCP_HEADERS).status_code == 401
        wrong = MCP_HEADERS | {"authorization": "Bearer nope"}
        assert httpx.post(f"{base}/mcp", json=INIT, headers=wrong).status_code == 401
        assert httpx.post(f"{base}/nope/mcp", json=INIT, headers=MCP_HEADERS).status_code == 401
        right = MCP_HEADERS | {"authorization": "Bearer s3cret"}
        assert httpx.post(f"{base}/mcp", json=INIT, headers=right).status_code == 200


async def test_token_in_url_path_works_end_to_end(store):
    with serve(store, http_token="s3cret", allowed_hosts=[]) as base:
        async with Client(f"{base}/s3cret/mcp") as c:
            res = await c.call_tool("save_memory", {"text": "saved via secret url"})
            assert not res.is_error


async def test_bearer_token_works_end_to_end(store):
    with serve(store, http_token="s3cret", allowed_hosts=[]) as base:
        http = httpx2.AsyncClient(headers={"Authorization": "Bearer s3cret"}, timeout=30)
        async with Client(streamable_http_client(f"{base}/mcp", http_client=http)) as c:
            res = await c.call_tool("list_recent", {})
            assert not res.is_error


@pytest.mark.parametrize(
    "allowed,host,status",
    [
        ([], "evil.example.com", 421),
        (["abc.ngrok-free.app"], "abc.ngrok-free.app", 200),
        (["*"], "anything.example.com", 200),
    ],
)
def test_host_header_allow_list(store, allowed, host, status):
    with serve(store, http_token=None, allowed_hosts=allowed) as base:
        r = httpx.post(f"{base}/mcp", json=INIT, headers=MCP_HEADERS | {"host": host})
        assert r.status_code == status
