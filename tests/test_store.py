import subprocess
import sys
import time
import uuid

import pytest

from shared_memory_mcp.store import MAX_TEXT_CHARS, MemoryStore, StoreLockedError


def test_save_returns_memory_with_cleaned_fields(store):
    m = store.save("  I prefer pnpm over npm  ", tags=["JS", " tools ", "js", ""], source=" Cursor ")
    uuid.UUID(m.id)
    assert m.text == "I prefer pnpm over npm"
    assert m.tags == ["js", "tools"]
    assert m.source == "cursor"
    assert m.created_at.endswith("+00:00")
    assert store.count() == 1


@pytest.mark.parametrize("text", ["", "   ", None])
def test_save_rejects_empty_text(store, text):
    with pytest.raises(ValueError, match="empty"):
        store.save(text)


def test_save_rejects_overlong_text(store):
    with pytest.raises(ValueError, match="limit"):
        store.save("x" * (MAX_TEXT_CHARS + 1))


def test_search_ranks_closest_first_with_scores(store):
    store.save("my favourite editor is neovim")
    store.save("the dog is called biscuit")
    store.save("deploy the api to railway on fridays")
    results = store.search("which editor do I use", top_k=2)
    assert len(results) == 2
    assert results[0].text == "my favourite editor is neovim"
    assert results[0].score >= results[1].score


def test_search_top_k_is_clamped(store):
    for i in range(3):
        store.save(f"memory number {i}")
    assert len(store.search("memory", top_k=0)) == 1
    assert len(store.search("memory", top_k=500)) == 3


def test_search_filters_by_tags_and_source(store):
    store.save("python style uses ruff", tags=["python"], source="cursor")
    store.save("python packaging uses uv", tags=["python", "tools"], source="chatgpt")
    store.save("python is my main language", tags=["about-me"], source="claude")

    by_source = store.search("python", source="ChatGPT")
    assert [m.text for m in by_source] == ["python packaging uses uv"]

    by_tag = store.search("python", tags=["tools", "about-me"])
    assert {m.text for m in by_tag} == {"python packaging uses uv", "python is my main language"}

    both = store.search("python", tags=["python"], source="cursor")
    assert [m.text for m in both] == ["python style uses ruff"]


def test_search_rejects_empty_query(store):
    with pytest.raises(ValueError):
        store.search("  ")


def test_search_on_empty_store_returns_nothing(store):
    assert store.search("anything") == []


def test_list_recent_is_newest_first_and_limited(store):
    for i in range(4):
        store.save(f"note {i}", source="cursor" if i % 2 else "claude")
        time.sleep(0.01)
    assert [m.text for m in store.list_recent(limit=3)] == ["note 3", "note 2", "note 1"]
    assert [m.text for m in store.list_recent(source="claude")] == ["note 2", "note 0"]


def test_get_and_delete(store):
    keep = store.save("keep me")
    gone = store.save("delete me")
    deleted = store.delete(gone.id)
    assert deleted is not None and deleted.text == "delete me"
    assert store.get(gone.id) is None
    assert store.get(keep.id).text == "keep me"
    assert store.count() == 1


@pytest.mark.parametrize("bad_id", [str(uuid.uuid4()), "not-a-uuid", ""])
def test_delete_unknown_id_returns_none(store, bad_id):
    assert store.delete(bad_id) is None


def test_memories_persist_after_reopen(tmp_path, embedder):
    path = tmp_path / "qdrant"
    s1 = MemoryStore(embedder, path=path)
    saved = s1.save("persist across restarts", tags=["x"], source="claude")
    s1.close()

    s2 = MemoryStore(embedder, path=path)
    try:
        found = s2.search("restarts")
        assert found[0].id == saved.id
        assert found[0].tags == ["x"] and found[0].source == "claude"
    finally:
        s2.close()


def test_second_process_gets_clear_lock_error(store, tmp_path):
    code = (
        "import sys; sys.path.insert(0, 'tests')\n"
        "from conftest import FakeEmbedder\n"
        "from shared_memory_mcp.store import MemoryStore, StoreLockedError\n"
        "try:\n"
        f"    MemoryStore(FakeEmbedder(), path={str(tmp_path / 'qdrant')!r})\n"
        "except StoreLockedError as e:\n"
        "    print('LOCKED:', e)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert "LOCKED:" in out.stdout, out.stderr
    assert "MEMORY_QDRANT_URL" in out.stdout


def test_dimension_mismatch_is_explained(tmp_path, embedder):
    path = tmp_path / "qdrant"
    MemoryStore(embedder, path=path).close()

    class Other(type(embedder)):
        dimension = 32

    with pytest.raises(RuntimeError, match="64-dimension"):
        MemoryStore(Other(), path=path)


def test_store_needs_path_or_url(embedder):
    with pytest.raises(ValueError):
        MemoryStore(embedder)


def test_lock_error_type_is_runtime_error():
    assert issubclass(StoreLockedError, RuntimeError)
