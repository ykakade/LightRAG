"""Backend query bounds and cursor binding for graph label pages."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from lightrag.kg.memgraph_impl import MemgraphStorage
from lightrag.kg.mongo_impl import MongoGraphStorage
from lightrag.kg.neo4j_impl import Neo4JStorage
from lightrag.kg.opensearch_impl import OpenSearchGraphStorage
from lightrag.kg.pgtable_impl import PGTableGraphStorage
from lightrag.kg.postgres_impl import PGGraphStorage

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]
AFTER = "A'`$1"
PAGE = (["B"], "B")


@pytest.mark.parametrize("cls", [Neo4JStorage, MemgraphStorage])
async def test_cypher_label_page(cls):
    store = cls.__new__(cls)
    store.workspace = "my`space"
    store._DATABASE = None
    store._driver = MagicMock()
    session = store._driver.session.return_value.__aenter__.return_value
    result = MagicMock()
    result.__aiter__.return_value = [{"label": "B"}, {"label": "C"}]
    result.consume = AsyncMock()
    session.run = AsyncMock(return_value=result)
    assert await store.get_labels_page(AFTER, 1) == PAGE
    query = " ".join(session.run.call_args.args[0].split())
    assert "MATCH (n:`my``space`)" in query
    assert "n.entity_id > $after" in query
    assert "ORDER BY label LIMIT $limit" in query
    assert session.run.call_args.kwargs == {"after": AFTER, "limit": 2}
    result.consume.assert_awaited_once()


async def test_mongo_label_page():
    store = MongoGraphStorage.__new__(MongoGraphStorage)
    store.collection = MagicMock()
    cursor = store.collection.find.return_value
    cursor.sort.return_value.limit.return_value.__aiter__.return_value = [
        {"_id": "B"},
        {"_id": "C"},
    ]
    assert await store.get_labels_page(AFTER, 1) == PAGE
    store.collection.find.assert_called_once_with(
        {"_id": {"$gt": AFTER}}, {"_id": 1}, collation={"locale": "simple"}
    )
    cursor.sort.assert_called_once_with("_id", 1)
    cursor.sort.return_value.limit.assert_called_once_with(2)


async def test_opensearch_label_page():
    store = OpenSearchGraphStorage.__new__(OpenSearchGraphStorage)
    store._indices_ready = True
    store._nodes_index = "ws_nodes"
    store._refresh_graph_indices_if_dirty = AsyncMock()
    store.client = AsyncMock()
    store.client.search.return_value = {"hits": {"hits": [{"_id": "B"}, {"_id": "C"}]}}
    assert await store.get_labels_page(AFTER, 1) == PAGE
    store._refresh_graph_indices_if_dirty.assert_awaited_once_with(refresh_nodes=True)
    request = store.client.search.call_args.kwargs
    assert request["index"] == "ws_nodes"
    assert request["body"]["search_after"] == [AFTER]
    assert request["body"]["sort"] == [{"entity_id": {"order": "asc"}}]
    assert request["body"]["size"] == 2


async def test_age_label_page():
    store = PGGraphStorage.__new__(PGGraphStorage)
    store.graph_name = "ws"
    store.db = AsyncMock()
    store.db.query.return_value = [{"label": "B::vertex"}, {"label": "C"}]
    assert await store.get_labels_page(AFTER, 1) == (["B::vertex"], "B::vertex")
    query, params = store.db.query.call_args.args
    assert 'COLLATE "C"' in query and "FROM ws.base" in query
    assert "WHERE label > $1 ORDER BY label LIMIT $2" in query
    assert params == [AFTER, 2]


async def test_pgtable_label_page():
    store = PGTableGraphStorage.__new__(PGTableGraphStorage)
    store.workspace, store.namespace = "ws", "kg"
    store._fetch = AsyncMock(return_value=[{"id": "B"}, {"id": "C"}])
    assert await store.get_labels_page(AFTER, 1) == PAGE
    query, *params = store._fetch.call_args.args
    assert 'id COLLATE "C" > $3' in query and "LIMIT $4" in query
    assert params == ["ws", "kg", AFTER, 2]
