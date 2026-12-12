"""The MCP tools, called through a real MCP client connected in-process."""

import pytest
from mcp import Client

from shared_memory_mcp.server import StoreHolder, build_server
from shared_memory_mcp.store import StoreLockedError

TOOLS = {"save_memory", "search_memory", "list_recent", "delete_memory"}


def connect(store) -> Client:
    # An `async with` per test, not an async yield fixture: the client's task group must be
    # entered and exited in the same task.
    return Client(build_server(store))


async def test_exposes_the_four_tools_with_schemas(store):
    async with connect(store) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert set(tools) == TOOLS
        assert tools["save_memory"].input_schema["required"] == ["text"]
        assert set(tools["save_memory"].input_schema["properties"]) == {"text", "tags", "source"}
        assert set(tools["search_memory"].input_schema["properties"]) >= {"query", "top_k"}
        assert tools["search_memory"].annotations.read_only_hint is True
        assert tools["delete_memory"].annotations.destructive_hint is True
        for t in tools.values():
            assert t.description and t.output_schema


async def test_save_then_search_then_list_then_delete(store):
    async with connect(store) as client:
        saved = await client.call_tool(
            "save_memory", {"text": "My cat is named Miso", "tags": ["Pets"], "source": "chatgpt"}
        )
        assert not saved.is_error
        memory = saved.structured_content["saved"]
        assert memory["tags"] == ["pets"] and memory["source"] == "chatgpt"

        await client.call_tool("save_memory", {"text": "Use tabs in Go files", "source": "cursor"})

        found = await client.call_tool("search_memory", {"query": "what is my cat named", "top_k": 1})
        assert not found.is_error
        results = found.structured_content["results"]
        assert len(results) == 1
        assert results[0]["id"] == memory["id"]
        assert 0 < results[0]["score"] <= 1

        recent = await client.call_tool("list_recent", {"limit": 10})
        body = recent.structured_content
        assert body["total_memories"] == 2
        assert body["results"][0]["text"] == "Use tabs in Go files"

        from_cursor = await client.call_tool("list_recent", {"source": "cursor"})
        assert [m["source"] for m in from_cursor.structured_content["results"]] == ["cursor"]

        deleted = await client.call_tool("delete_memory", {"memory_id": memory["id"]})
        assert not deleted.is_error
        assert deleted.structured_content["deleted"]["text"] == "My cat is named Miso"
        after = await client.call_tool("list_recent", {})
        assert after.structured_content["total_memories"] == 1


async def test_results_are_also_readable_as_text(store):
    async with connect(store) as client:
        res = await client.call_tool("save_memory", {"text": "text fallback check"})
        assert "text fallback check" in res.content[0].text


async def test_search_filters_pass_through(store):
    async with connect(store) as client:
        await client.call_tool("save_memory", {"text": "rust notes", "tags": ["rust"], "source": "claude"})
        await client.call_tool("save_memory", {"text": "rust job", "tags": ["career"], "source": "chatgpt"})
        res = await client.call_tool("search_memory", {"query": "rust", "tags": ["career"]})
        assert [m["text"] for m in res.structured_content["results"]] == ["rust job"]
        res = await client.call_tool("search_memory", {"query": "rust", "source": "claude"})
        assert [m["text"] for m in res.structured_content["results"]] == ["rust notes"]


@pytest.mark.parametrize(
    "tool,args,message",
    [
        ("save_memory", {"text": "   "}, "empty"),
        ("search_memory", {"query": ""}, "empty"),
        ("search_memory", {"query": "x", "top_k": 0}, "top_k"),
        ("list_recent", {"limit": 1000}, "limit"),
        ("delete_memory", {"memory_id": "no-such-id"}, "No memory"),
    ],
)
async def test_bad_calls_return_tool_errors_not_crashes(store, tool, args, message):
    async with connect(store) as client:
        res = await client.call_tool(tool, args)
        assert res.is_error
        assert message in res.content[0].text


async def test_locked_store_is_reported_to_the_model_and_retried():
    attempts = []

    def factory():
        attempts.append(1)
        raise StoreLockedError("store is busy: use the HTTP server or Docker")

    async with Client(build_server(StoreHolder(factory))) as c:
        for _ in range(2):
            res = await c.call_tool("list_recent", {})
            assert res.is_error and "use the HTTP server or Docker" in res.content[0].text
    assert len(attempts) == 2


async def test_any_store_open_failure_reaches_the_model():
    def factory():
        raise RuntimeError("Collection 'memories' stores 384-dimension vectors but the model makes 768")

    async with Client(build_server(StoreHolder(factory))) as c:
        res = await c.call_tool("search_memory", {"query": "anything"})
        assert res.is_error
        assert "384-dimension" in res.content[0].text
