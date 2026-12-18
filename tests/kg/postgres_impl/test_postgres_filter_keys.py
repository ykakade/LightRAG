"""PostgreSQL duplicate filtering should scale with the number of IDs."""

from unittest.mock import AsyncMock

import pytest

pytest.importorskip("asyncpg")

from lightrag.kg.postgres_impl import PGDocStatusStorage, PGKVStorage  # noqa: E402
from lightrag.namespace import NameSpace  # noqa: E402

pytestmark = pytest.mark.offline


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cls", "namespace", "table"),
    [
        (PGKVStorage, NameSpace.KV_STORE_TEXT_CHUNKS, "LIGHTRAG_DOC_CHUNKS"),
        (PGDocStatusStorage, NameSpace.DOC_STATUS, "LIGHTRAG_DOC_STATUS"),
    ],
)
async def test_filter_keys_avoids_repeated_scans(cls, namespace, table):
    # Count comparisons against returned IDs instead of timing a busy CI host.
    class StoredID(str):
        comparisons = 0
        __hash__ = str.__hash__

        def __eq__(self, other):
            StoredID.comparisons += 1
            return super().__eq__(other)

    storage = object.__new__(cls)
    storage.namespace = namespace
    storage.workspace = "tenant-a"
    storage.db = AsyncMock()
    storage.db.query.return_value = [{"id": StoredID(str(i))} for i in range(63)]
    keys = {str(i) for i in range(64)}

    assert await storage.filter_keys(keys) == {"63"}
    assert StoredID.comparisons <= 2 * len(keys)
    assert keys == {str(i) for i in range(64)}
    storage.db.query.assert_awaited_once()
    sql, (workspace, requested) = storage.db.query.await_args.args
    assert table in sql and "workspace=$1" in sql
    assert workspace == "tenant-a" and set(requested) == keys
