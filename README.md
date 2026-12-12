# shared-memory-mcp

**One long-term memory for all your AI assistants.** Cursor, Claude (Code and Desktop) and ChatGPT
read and write the same memories through the [Model Context Protocol](https://modelcontextprotocol.io).
Tell one assistant something, and the others can find it later.
It uses local embeddings, so there are no API keys and nothing leaves your machine.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-server-111827)
![Qdrant](https://img.shields.io/badge/vector%20store-Qdrant-DC244C)
![fastembed](https://img.shields.io/badge/embeddings-fastembed%20(local)-0284C7)
![tests](https://img.shields.io/badge/tests-42-16A34A)

## Why

Every assistant keeps its own memory, and they don't share it. ChatGPT doesn't know what you told
Cursor, and Claude Code's notes stay inside one project folder. This server gives them **one shared
memory over an open protocol**. A preference saved while coding in Cursor shapes answers in
ChatGPT, and a decision made in one project is found when you start the next.

```text
Example. Session 1 (Claude Code, project A)     Session 2 (Claude Code, project B)
> "I always use the standard library and        > "New script: total sales per region.
>  unittest. Please remember that."                 Follow my usual preferences."
  → save_memory(... source="claude-code")          → search_memory("coding preferences")
                                                   ← "standard library only", "unittest, not pytest"
                                                   writes stdlib-only code with unittest tests
```

## Architecture

![Architecture: MCP clients connect over stdio or streamable HTTP to the shared-memory server, which embeds text locally with fastembed and stores vectors in Qdrant](docs/architecture.svg)

- **Clients:** any MCP client. Desktop apps start the server themselves over **stdio**. ChatGPT reaches it over **streamable HTTP** through an HTTPS tunnel.
- **Server:** four tools (`save_memory`, `search_memory`, `list_recent`, `delete_memory`). Their results are typed Pydantic models, so clients get both an output schema and readable JSON.
- **Embeddings:** [fastembed](https://github.com/qdrant/fastembed) runs `BAAI/bge-small-en-v1.5` (384 dimensions) on the CPU with ONNX.
- **Storage:** [Qdrant](https://qdrant.tech). By default it's embedded, as a folder on disk with no Docker. A Qdrant server can replace it with one setting.

![Request flow for save_memory and search_memory](docs/request-flow.svg)

## Design decisions and trade-offs

| Decision | Why | Trade-off and how it's handled |
|---|---|---|
| **Local embeddings** (fastembed, bge-small) instead of an embeddings API | No API key, no cost per call, works offline, and private notes never leave the machine. | A small model gives compressed similarity scores. In testing, correct matches scored 0.52 to 0.73, but some unrelated memories also reached 0.52. So there's **no fixed score cut-off**: the tool returns the top matches with scores and tells the model to judge which are relevant. |
| **Embedded Qdrant** by default | Nothing to install or run: `pip install` and go. | Embedded Qdrant allows **one process per folder**. Testing showed that two apps each starting their own server would clash. The server turns this into a clear message the model can relay, and retries on the next call instead of crashing. For several apps at once, run one HTTP server, or switch to Qdrant in Docker with one setting (`MEMORY_QDRANT_URL`). |
| **Two transports**: stdio and streamable HTTP | Desktop apps start local servers over stdio. ChatGPT connects from OpenAI's cloud, so it needs a public HTTPS URL. | A public URL needs protection. There's an optional shared-secret token, sent as a bearer header or as a secret URL path segment (ChatGPT connectors can only be given a URL). A `Host` allow-list blocks DNS-rebinding attacks. |
| **Errors the model can read** | A model can only recover from errors it can read. | Expected failures (store busy, model/collection mismatch, unknown id, bad arguments) come back as tool errors with a plain-English fix, not as a crash or a generic failure. |
| **Async server, blocking work in threads** | Embedding and Qdrant calls block. Running them on the event loop would stall every connected client. | Each call runs in a worker thread, behind one lock, because embedded Qdrant isn't safe for concurrent use. The model loads lazily, so the MCP handshake stays fast. |
| **Tool annotations** (read-only, destructive) | They let clients decide when to ask the user before a call. | `delete_memory` is marked destructive, and the search and list tools are marked read-only. |

## Tested with real agent sessions, not just unit tests

Unit tests show the tools work. They don't show whether an AI agent will actually **use** them.
So I ran real, separate Claude Code sessions against the server and checked their tool calls:

| Run | What happened |
|---|---|
| **Baseline:** "…please remember my preferences" | ❌ Claude Code saved them to its **built-in, per-project** notes and never called the server. Its system prompt points it at its built-in memory, and MCP tools stay hidden behind a tool search until the model loads them by name. |
| **Fix:** a short user-level `CLAUDE.md` instruction (see [Connect Claude Code](#connect-claude-code)) | ✅ The same prompt now checks for duplicates, then saves 4 well-formed memories. One memory had recorded the agent's own guess as if it were the user's preference; the agent replaced it and deleted the wrong one. |
| **Separate session, different project:** "follow my usual preferences" | ✅ It found all three preferences by search (top scores 0.73 and 0.69) and applied them. It also pointed out that one rule came from the other project and asked whether it should apply here. |
| **Preference changed** in another session | ✅ It saved the new version and deleted the old one. A later session noticed its built-in notes were out of date and followed the newer shared memory. |

The main lesson: for agent memory, **being found and used by the agent matters as much as the
storage**. The fix here was client configuration, not more server code, which is why the setup below includes it.

## Quick start

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/) (or `pip`).

```bash
git clone https://github.com/valinci-007/shared-memory-mcp.git
cd shared-memory-mcp
uv venv .venv
uv pip install -e ".[dev]"
.venv/bin/shared-memory-mcp --download-model   # once: fetches the ~64 MB embedding model
```

Clients run `/path/to/shared-memory-mcp/.venv/bin/shared-memory-mcp`. In the examples below,
replace `/path/to/shared-memory-mcp` with the absolute path to your clone.
Memories live in `~/.shared-memory-mcp/`, so every client finds the same store wherever it starts.

### Pick a setup

| Setup | How | Good for |
|---|---|---|
| **A. One HTTP server** (recommended for several apps) | Run `shared-memory-mcp --transport http` once. Apps connect to `http://127.0.0.1:8765/mcp`. | Several apps at once, no Docker. ChatGPT needs this setup. |
| **B. Qdrant in Docker** | `docker compose up -d` and set `MEMORY_QDRANT_URL=http://localhost:6333`. Each app starts its own stdio server. | Several apps, each starting its own server. |
| **C. stdio + embedded** | Each app starts the server itself. | One app at a time. |

<details>
<summary>Run the setup A server automatically at login (macOS launchd)</summary>

Save as `~/Library/LaunchAgents/com.shared-memory-mcp.plist`, then run `launchctl load` on it.

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.shared-memory-mcp</string>
  <key>ProgramArguments</key>
  <array>
    <string>/path/to/shared-memory-mcp/.venv/bin/shared-memory-mcp</string>
    <string>--transport</string><string>http</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardErrorPath</key><string>/tmp/shared-memory-mcp.log</string>
</dict>
</plist>
```
</details>

## Connect Claude Code

```bash
# stdio (setups B and C). For B, add: -e MEMORY_QDRANT_URL=http://localhost:6333
claude mcp add --scope user shared-memory -- /path/to/shared-memory-mcp/.venv/bin/shared-memory-mcp

# HTTP (setup A)
claude mcp add --scope user --transport http shared-memory http://127.0.0.1:8765/mcp
```

**Recommended:** add this to `~/.claude/CLAUDE.md`. Without it, Claude Code saves to its built-in notes
instead (see the [real-session tests](#tested-with-real-agent-sessions-not-just-unit-tests)).

```markdown
# Shared memory
- When I ask you to remember something, or tell you a lasting preference, fact or decision, save it with
  the shared-memory `save_memory` tool (source "claude-code"), one self-contained fact per memory.
  You may also keep your built-in notes, but the shared memory must always get it.
- Before work where my preferences or earlier decisions could matter, check `search_memory` too.
- If I change my mind, save the new version and delete the old one. Never save secrets.
```

## Connect Claude Desktop

Edit `~/Library/Application Support/Claude/claude_desktop_config.json` (Settings → Developer → Edit Config), then restart the app.

```json
{
  "mcpServers": {
    "shared-memory": {
      "command": "/path/to/shared-memory-mcp/.venv/bin/shared-memory-mcp"
    }
  }
}
```

For setup B, add `"env": { "MEMORY_QDRANT_URL": "http://localhost:6333" }`. For setup A, this file
only starts local commands, so use the [`mcp-remote`](https://www.npmjs.com/package/mcp-remote) bridge (needs Node.js):
`"command": "npx", "args": ["-y", "mcp-remote", "http://127.0.0.1:8765/mcp"]`.

## Connect Cursor

In `~/.cursor/mcp.json` (all projects) or `.cursor/mcp.json` (one project):

```json
{ "mcpServers": { "shared-memory": { "url": "http://127.0.0.1:8765/mcp" } } }
```

That's for setup A. For setups B and C, use the same `command` block as Claude Desktop.

## Connect ChatGPT

ChatGPT connects from OpenAI's servers, so it needs a **public HTTPS URL** for the HTTP server (setup A),
which means a tunnel. Because the URL is public, **set a token**.

```bash
export MEMORY_HTTP_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
export MEMORY_ALLOWED_HOSTS="<your-tunnel-hostname>"     # e.g. abc123.ngrok-free.app
.venv/bin/shared-memory-mcp --transport http
cloudflared tunnel --url http://127.0.0.1:8765          # or: ngrok http 8765
```

Then in ChatGPT, turn on **Developer mode** (Settings → Apps & Connectors → Advanced settings) and
create a connector:
- **URL:** `https://<tunnel-hostname>/<MEMORY_HTTP_TOKEN>/mcp`
- **Authentication:** none, because the token in the path is the secret.

Menu names change between ChatGPT versions and plans. If yours differ, look for "connectors" or "developer mode".

**How the token works:** a request is accepted with `Authorization: Bearer <token>`, or when its path
starts with `/<token>/`. `/health` stays open. If the tunnel's hostname isn't in `MEMORY_ALLOWED_HOSTS`,
requests are rejected with `421 Invalid Host header`.

## Configuration

Set these environment variables in your shell, in a client's `env` block, or with `claude mcp add -e`.

| Variable | Default | Meaning |
|---|---|---|
| `MEMORY_DATA_DIR` | `~/.shared-memory-mcp` | Folder for the embedded store and the model cache |
| `MEMORY_MODEL_DIR` | `$MEMORY_DATA_DIR/models` | Model cache location |
| `MEMORY_QDRANT_URL` / `MEMORY_QDRANT_API_KEY` | not set | Use a Qdrant server instead of the embedded store |
| `MEMORY_COLLECTION` | `memories` | Qdrant collection name |
| `MEMORY_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Any [fastembed model](https://qdrant.github.io/fastembed/examples/Supported_Models/). A new model needs a new collection; a mismatch is detected and reported. |
| `MEMORY_HTTP_TOKEN` | not set | HTTP shared secret |
| `MEMORY_ALLOWED_HOSTS` | not set | Extra accepted `Host` headers, separated by commas. `*` turns the check off. |

Flags: `--transport stdio|http` (default `stdio`), `--host` (default `127.0.0.1`), `--port` (default `8765`), `--download-model`.

## Tests

```bash
.venv/bin/pytest                 # 42 tests, a few seconds once the model is downloaded
.venv/bin/pytest -m "not slow"   # skip the real-model and subprocess tests
```

| File | Covers |
|---|---|
| `test_store.py` | Search ranking, tag and source filters, newest-first listing, deleting, input checks, data surviving a reopen, the one-process lock, model/collection mismatch |
| `test_server.py` | All four tools through a real MCP client: schemas, structured results, errors returned to the model instead of crashes |
| `test_http.py` | A real uvicorn server over streamable HTTP: bearer token, token in the URL path, `Host` allow-list, `/health` |
| `test_end_to_end.py` | Search by meaning with the real model, stdio subprocess round trips, a second process finding the store busy |

## Project layout

```
src/shared_memory_mcp/
  config.py       settings from environment variables
  embeddings.py   fastembed wrapper (loads the model on first use)
  store.py        Qdrant storage: save / search / list_recent / delete
  server.py       MCP tools, stdio + HTTP transports, token check, CLI
tests/            unit, transport and end-to-end tests
docs/             architecture diagrams
docker-compose.yml   optional Qdrant server
```

## Limits and next steps

- **Limits:** a memory can be up to 20,000 characters. `top_k` goes up to 50 and `list_recent` up to 100. Deleting is permanent.
- **One process with the embedded store:** use setup A or B to share it between apps.
- **Next steps:**
  - hybrid keyword + vector search, for names and exact terms;
  - per-user namespaces;
  - memory merging: find near-duplicates and update them instead of adding new ones;
  - an evaluation set to measure how well memories are recalled.

## Author

Built by **Rajesh Tippana** ([@valinci-007](https://github.com/valinci-007)). Designed, built and
tested with [Claude Code](https://claude.com/claude-code) as an AI pair-programmer, including the real-agent tests above.
