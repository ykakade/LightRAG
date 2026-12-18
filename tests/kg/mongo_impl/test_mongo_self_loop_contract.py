"""Self-loop LISTING contract for ``MongoGraphStorage``.

``BaseGraphStorage.get_node_edges``: a self-loop appears ONCE and is never
hidden. A match on
both endpoints must produce just one listing for the node.

Listing it at all is deliberate even though ``BaseGraphStorage.node_degree``
says a graph must not CONTAIN a self-loop: entity deletion, rename, merge and
document purge all resolve a node's relation rows through these methods, so an
edge hidden here becomes an orphan relation vector row. A self-loop the listing
hides also cannot be repaired.

Degree is NOT asserted here. The contract does not define a self-loop's degree
-- the store is not allowed to hold one -- and the backends answer from their
cheapest natural query, so pinning a number would pin an unreachable case.

Only the low-level collection is faked, asserting on the actual query issued --
same convention as ``test_mongo_edge_batch_methods.py``.
"""

import pytest
from unittest.mock import AsyncMock, Mock

pytest.importorskip(
    "pymongo",
    reason="pymongo is required for Mongo storage tests",
)

from lightrag.kg.mongo_impl import MongoGraphStorage

pytestmark = pytest.mark.offline


class _AsyncCursor:
    def __init__(self, docs):
        self._docs = list(docs)

    def __aiter__(self):
        self._iter = iter(self._docs)
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration


def _make_find_side_effect(edges: list[dict]):
    """Match each document once even if both branches of an $or match."""

    def _find(query, projection=None, **kwargs):
        def matches(edge, clause):
            field, value = next(iter(clause.items()))
            if isinstance(value, dict):
                return edge[field] in value["$in"]
            return edge[field] == value

        clauses = query.get("$or", [query])
        return _AsyncCursor(
            e for e in edges if any(matches(e, clause) for clause in clauses)
        )

    return _find


def _make_storage(edges: list[dict]):
    s = MongoGraphStorage.__new__(MongoGraphStorage)
    s.workspace = "test"
    s.namespace = "chunk_entity_relation"
    s.global_config = {}
    s._edge_collection_name = "test_edges"
    s.edge_collection = Mock()
    s.edge_collection.find = Mock(side_effect=_make_find_side_effect(edges))
    return s


_SELF_LOOP = [{"source_node_id": "Loop", "target_node_id": "Loop"}]
_PLAIN = [
    {"source_node_id": "A", "target_node_id": "B"},
    {"source_node_id": "C", "target_node_id": "A"},
]


class TestGetNodesEdgesBatchSelfLoop:
    @pytest.mark.asyncio
    async def test_self_loop_matches_get_node_edges(self):
        """``get_node_edges`` reads the same edge through a single ``$or`` and
        has always returned it once; the batch form must not disagree."""
        s = _make_storage(_SELF_LOOP)
        s.has_node = AsyncMock(return_value=True)

        single = await s.get_node_edges("Loop")
        batch = await s.get_nodes_edges_batch(["Loop"])

        assert single == batch["Loop"] == [("Loop", "Loop")]

    @pytest.mark.asyncio
    async def test_ordinary_edge_still_reaches_both_endpoints(self):
        """The skip must be scoped to ``src == tgt``: an ordinary edge is still
        listed for its source AND its target, which is what makes the batch
        represent an undirected graph."""
        s = _make_storage(_PLAIN)

        result = await s.get_nodes_edges_batch(["A", "B"])

        assert ("A", "B") in result["A"]
        assert ("A", "B") in result["B"]
        assert ("C", "A") in result["A"]

    @pytest.mark.asyncio
    async def test_self_loop_alongside_ordinary_edges(self):
        """A node carrying both kinds keeps every ordinary edge and exactly one
        copy of the loop."""
        s = _make_storage(_PLAIN + [{"source_node_id": "A", "target_node_id": "A"}])

        result = await s.get_nodes_edges_batch(["A"])

        assert result["A"].count(("A", "A")) == 1
        assert len(result["A"]) == 3


@pytest.mark.asyncio
async def test_batch_reads_shared_edges_once_and_projects_only_endpoints():
    s = _make_storage(list(reversed(_PLAIN)))
    result = await s.get_nodes_edges_batch(["A", "B", "A", "isolated"])
    assert result == {
        "A": [("A", "B"), ("C", "A")],
        "B": [("A", "B")],
        "isolated": [],
    }
    ids = ["A", "B", "isolated"]
    s.edge_collection.find.assert_called_once_with(
        {"$or": [{"source_node_id": {"$in": ids}}, {"target_node_id": {"$in": ids}}]},
        {"_id": 0, "source_node_id": 1, "target_node_id": 1},
    )


@pytest.mark.asyncio
async def test_empty_batch_skips_database():
    s = _make_storage(_PLAIN)
    assert await s.get_nodes_edges_batch([]) == {}
    s.edge_collection.find.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["count", "bytes"])
async def test_cross_batch_edges_are_listed_once_per_endpoint(monkeypatch, limit):
    from lightrag.kg import mongo_impl

    a, b = "甲" * 20, "乙" * 20
    if limit == "count":
        monkeypatch.setattr(mongo_impl, "_NODE_DEGREES_BATCH_CHUNK_SIZE", 1)
    else:
        # One UTF-8 id fits twice, but two ids in both branches do not.
        monkeypatch.setattr(mongo_impl, "_GRAPH_BATCH_QUERY_MAX_PAYLOAD_BYTES", 160)
    s = _make_storage([{"source_node_id": a, "target_node_id": b}])
    assert await s.get_nodes_edges_batch([a, b, a]) == {a: [(a, b)], b: [(a, b)]}
    assert s.edge_collection.find.call_count == 2
    for call, node in zip(s.edge_collection.find.call_args_list, [a, b]):
        assert call.args[0]["$or"] == [
            {"source_node_id": {"$in": [node]}},
            {"target_node_id": {"$in": [node]}},
        ]


@pytest.mark.asyncio
async def test_large_single_id_can_still_use_directional_reads(monkeypatch):
    from lightrag.kg import mongo_impl

    monkeypatch.setattr(mongo_impl, "_GRAPH_BATCH_QUERY_MAX_PAYLOAD_BYTES", 100)
    node = "x" * 80
    s = _make_storage(
        [
            {"source_node_id": src, "target_node_id": tgt}
            for src, tgt in [(node, node), ("B", node), (node, "C")]
        ]
    )
    assert await s.get_nodes_edges_batch([node]) == {
        node: [(node, node), (node, "C"), ("B", node)]
    }
    assert [call.args[0] for call in s.edge_collection.find.call_args_list] == [
        {"source_node_id": {"$in": [node]}},
        {"target_node_id": {"$in": [node]}},
    ]
