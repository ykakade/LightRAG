"""Exercise the actual BSON filters without requiring a MongoDB server."""

import pytest
from bson import BSON
from pymongo.errors import DocumentTooLarge, AutoReconnect

from lightrag.kg import mongo_impl

pytestmark = pytest.mark.offline


class Collection:
    def __init__(self):
        self.calls = []
        self.rows = {}
        self.fail_after = None

    def find(self, query, projection=None):
        if len(BSON.encode(query)) > 16 * 1024**2:
            raise DocumentTooLarge("oversized ID filter")
        if len(self.calls) == self.fail_after:
            raise AutoReconnect("connection lost")
        ids = query["_id"]["$in"]
        self.calls.append((ids, projection))
        return Cursor([self.rows[k].copy() for k in reversed(ids) if k in self.rows])


class Cursor:
    def __init__(self, rows):
        self.rows = rows

    async def to_list(self, length):
        return self.rows

    async def __aiter__(self):
        for row in self.rows:
            yield row


@pytest.fixture(params=[mongo_impl.MongoKVStorage, mongo_impl.MongoDocStatusStorage])
def storage(request):
    store = request.param.__new__(request.param)
    store._data = Collection()
    return store


@pytest.mark.parametrize("method", ["get_by_ids", "filter_keys"])
async def test_multibyte_ids_fit_bson_filters(storage, method):
    # The character count alone fits easily, but UTF-8 exceeds 16 MiB.
    ids = [f"{i:04d}" + "界" * 1365 for i in range(4096)]
    storage._data.rows[ids[-1]] = {"_id": ids[-1]}
    if method == "filter_keys":
        missing = await storage.filter_keys(set(ids))
        assert len(missing.symmetric_difference(ids[:-1])) == 0
        assert all(p == {"_id": 1} for _, p in storage._data.calls)
    else:
        rows = await storage.get_by_ids(ids)
        assert len(rows) == len(ids)
        assert sum(row is not None for row in rows) == 1
        assert rows[-1]["_id"] == ids[-1]
    assert sum(len(batch) for batch, _ in storage._data.calls) == len(ids)
    assert len(storage._data.calls) == 2


async def test_read_order_duplicates_and_defaults(storage, monkeypatch):
    monkeypatch.setattr(mongo_impl, "_ID_QUERY_MAX_RECORDS", 2)
    storage._data.rows = {"a": {"_id": "a", "create_time": 7}, "b": {"_id": "b"}}
    rows = await storage.get_by_ids(["a", "b", "missing", "a"])
    assert [r["_id"] if r else None for r in rows] == ["a", "b", None, "a"]
    assert rows[0]["create_time"] == 7
    if isinstance(storage, mongo_impl.MongoKVStorage):
        assert rows[1] == {"_id": "b", "create_time": 0, "update_time": 0}
    else:
        assert rows[1] == {"_id": "b"}
    assert storage._data.calls == [(["a", "b"], None), (["missing"], None)]


@pytest.mark.parametrize("method", ["get_by_ids", "filter_keys"])
async def test_later_batch_failure_propagates(storage, method, monkeypatch):
    monkeypatch.setattr(mongo_impl, "_ID_QUERY_MAX_RECORDS", 1)
    storage._data.fail_after = 1
    with pytest.raises(AutoReconnect):
        await getattr(storage, method)(
            ["a", "b"] if method == "get_by_ids" else {"a", "b"}
        )


async def test_empty_inputs_skip_find(storage):
    assert await storage.get_by_ids([]) == []
    assert await storage.filter_keys(set()) == set()
    assert not storage._data.calls
