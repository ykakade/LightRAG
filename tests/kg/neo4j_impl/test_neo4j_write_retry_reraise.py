"""Regression tests for Neo4j write retry exhaustion behavior."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from neo4j import exceptions as neo4jExceptions
from tenacity import wait_none

from lightrag.kg.neo4j_impl import Neo4JStorage


pytestmark = pytest.mark.offline


class _UnavailableDriver:
    """Driver whose every session fails to open, counting the attempts."""

    def __init__(self):
        self.attempts = 0

    def session(self, **kwargs):
        return self

    async def __aenter__(self):
        self.attempts += 1
        raise neo4jExceptions.ServiceUnavailable("Neo4j unavailable")

    async def __aexit__(self, exc_type, exc, tb):
        return False


def _make_storage():
    storage = Neo4JStorage(
        namespace="chunk_entity_relation",
        global_config={"max_graph_nodes": 1000},
        embedding_func=None,
        workspace="test",
    )
    driver = _UnavailableDriver()
    storage._driver = driver
    storage._DATABASE = "neo4j"
    return storage, driver


WRITE_CASES = [
    pytest.param("upsert_node", ("node", {"entity_id": "node"}), id="upsert_node"),
    pytest.param(
        "upsert_nodes_batch",
        ([("node", {"entity_id": "node"})],),
        id="upsert_nodes_batch",
    ),
    pytest.param(
        "upsert_edges_batch",
        ([("source", "target", {})],),
        id="upsert_edges_batch",
    ),
    pytest.param("upsert_edge", ("source", "target", {}), id="upsert_edge"),
    pytest.param("delete_node", ("node",), id="delete_node"),
    pytest.param("remove_nodes", (["node"],), id="remove_nodes"),
    pytest.param("remove_edges", ([("source", "target")],), id="remove_edges"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name,args", WRITE_CASES)
async def test_write_retry_exhaustion_reraises_original_exception(
    monkeypatch, method_name, args
):
    storage, driver = _make_storage()
    if method_name in {"delete_node", "remove_nodes", "remove_edges"}:
        method = Neo4JStorage._delete_batch
    else:
        method = getattr(Neo4JStorage, method_name)
    monkeypatch.setattr(method.retry, "wait", wait_none())

    with pytest.raises(neo4jExceptions.ServiceUnavailable):
        await getattr(storage, method_name)(*args)

    assert driver.attempts == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method_name,rows,operation",
    [
        ("remove_nodes", ["a", "b", "c"], "DETACH DELETE n"),
        ("remove_edges", [("a", "b"), ("c", "d"), ("b", "a")], "DELETE r"),
    ],
)
async def test_delete_retries_only_the_failed_batch(
    monkeypatch, method_name, rows, operation
):
    storage, _ = _make_storage()
    monkeypatch.setattr("lightrag.kg.neo4j_impl._DELETE_BATCH_SIZE", 2)
    monkeypatch.setattr(Neo4JStorage._delete_batch.retry, "wait", wait_none())
    storage._driver = MagicMock()
    session = storage._driver.session.return_value.__aenter__.return_value
    tx = AsyncMock()
    result = AsyncMock()
    tx.run.side_effect = [result, neo4jExceptions.ServiceUnavailable("offline"), result]

    async def execute_write(callback):
        await callback(tx)

    session.execute_write.side_effect = execute_write
    delete = getattr(storage, method_name)
    await delete([])
    storage._driver.session.assert_not_called()
    await delete(rows)

    calls = tx.run.await_args_list
    assert [call.kwargs["rows"] for call in calls] == [rows[:2], rows[2:], rows[2:]]
    assert result.consume.await_count == 2
    query = calls[0].args[0]
    assert "UNWIND $rows" in query
    assert operation in query
    assert query.count(":`test`") == (2 if method_name == "remove_edges" else 1)
