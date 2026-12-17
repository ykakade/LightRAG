"""``RedisKVStorage.delete_by_cache_types`` over the FakeRedis stand-in.

Durable on return (no commit needed), selected by ``parse_cache_key`` on the
namespace-stripped key, scoped to this workspace's namespace, and counted from
what ``DEL`` actually removed.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from lightrag.kg.shared_storage import finalize_share_data, initialize_share_data

from .fake_redis import FakeRedis

pytestmark = pytest.mark.offline


@pytest.fixture(autouse=True)
def _shared():
    initialize_share_data()
    yield
    finalize_share_data()


@pytest.fixture(autouse=True)
def _reset_eviction_cache():
    from lightrag.kg import redis_impl

    cache = getattr(redis_impl, "_eviction_checked", None)
    if cache is not None:
        cache.clear()
    yield
    if cache is not None:
        cache.clear()


@pytest.fixture
def fake(monkeypatch):
    instance = FakeRedis()
    monkeypatch.setattr(
        "lightrag.kg.redis_impl.RedisConnectionManager.get_pool",
        lambda redis_url: MagicMock(name="fake_pool"),
    )
    monkeypatch.setattr(
        "lightrag.kg.redis_impl.Redis", lambda connection_pool=None, **_: instance
    )
    return instance


async def _storage(workspace):
    from lightrag.kg.redis_impl import RedisKVStorage

    storage = RedisKVStorage(
        namespace="llm_response_cache",
        workspace=workspace,
        global_config={},
        embedding_func=None,
    )
    await storage.initialize()
    return storage


_ROWS = {
    "mix:query:q1": "query",
    "naive:query:q2": "query",
    "local:keywords:k1": "keywords",
    "default:extract:e1": "extract",
    "default:summary:s1": "summary",
    "not-a-cache-key": "query",
}


@pytest.mark.parametrize(
    ("workspace", "sibling"),
    [
        pytest.param("ws-a", "ws-b", id="distinct-names"),
        # A glob character in the workspace must not widen the SCAN pattern
        # onto a sibling whose name it would match.
        pytest.param("a*", "ab", id="glob-in-workspace"),
    ],
)
async def test_only_matching_rows_in_this_workspace_are_deleted(
    fake, workspace, sibling
):
    storage = await _storage(workspace)
    other = await _storage(sibling)
    rows = {k: {"return": "x", "cache_type": t} for k, t in _ROWS.items()}
    await storage.upsert(rows)
    await other.upsert(rows)

    expected_gone = {"mix:query:q1", "naive:query:q2"}
    deleted = await storage.delete_by_cache_types({"query"})

    assert deleted == len(expected_gone)
    remaining = {k for k in _ROWS if await storage.get_by_id(k) is not None}
    assert remaining == set(_ROWS) - expected_gone
    other_remaining = {k for k in _ROWS if await other.get_by_id(k) is not None}
    assert other_remaining == set(_ROWS), "a sibling workspace was touched"


@pytest.mark.parametrize("flattened", [True, False], ids=["mixed", "legacy"])
async def test_cache_startup_checks_key_format_before_reading_values(fake, flattened):
    prefix = "a*:_llm_response_cache:"
    legacy = prefix + "default"
    sibling = "ab:_llm_response_cache:mix:query:other"
    fake.store[legacy] = json.dumps({"abc": {"return": "entity"}})
    fake.store[sibling] = "{}"
    if flattened:
        fake.store[prefix + "mix:query:current"] = "{}"
    fake.store[prefix + "unrelated"] = "invalid JSON"
    before = fake.store.copy()

    # Force one match per page. A current key on page two must stop the
    # scan before page three, even when page one looked like a legacy mode.
    scan = fake.scan

    async def one_key(cursor, match, count):
        return await scan(cursor, match=match, count=1)

    fake.scan = AsyncMock(side_effect=one_key)
    await _storage("a*:")

    assert fake.scan.await_count == 2
    if flattened:
        assert fake.store == before
        assert fake.command_counts["get"] == 0
    else:
        del before[legacy]
        migrated = fake.store.pop(prefix + "default:extract:abc")
        assert json.loads(migrated) == {"return": "entity"}
        assert fake.store == before
