"""``get_knowledge_graph('*')`` must break degree ties on the entity label.

Same contract, and same reasoning, as the Neo4j test next to it: ``LIMIT
max_nodes`` cuts through a band of equal-degree entities, and without a second
sort key which of them survive is unconstrained.

The Cypher is asserted rather than the returned node set: exercising the real
ordering needs a live Memgraph, as does checking which edges survive the cut.
"""

import re

import pytest

from lightrag.kg.memgraph_impl import MemgraphStorage


pytestmark = pytest.mark.offline


def _normalize(query: str) -> str:
    """Collapse whitespace so multi-line Cypher can be matched as one string."""
    return re.sub(r"\s+", " ", query).strip()


class _FakeResult:
    def __init__(self, record):
        self._record = record
        self.consumed = False

    async def single(self):
        return self._record

    async def consume(self):
        self.consumed = True
        return None


class _FakeSession:
    def __init__(self, results, calls):
        self._results = results
        self._calls = calls

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def run(self, query, parameters=None, **kwargs):
        self._calls.append((_normalize(query), parameters))
        return self._results.pop(0)


class _FakeDriver:
    def __init__(self, results, calls):
        self._results = results
        self._calls = calls

    def session(self, **kwargs):
        return _FakeSession(self._results, self._calls)


def _make_storage(records):
    calls = []
    storage = MemgraphStorage(
        namespace="chunk_entity_relation",
        global_config={"max_graph_nodes": 1000},
        embedding_func=None,
        workspace="test",
    )
    storage._driver = _FakeDriver([_FakeResult(r) for r in records], calls)
    storage._DATABASE = "memgraph"
    return storage, calls


@pytest.mark.asyncio
@pytest.mark.parametrize(("limit", "truncated"), [(2, True), (2, False), (0, True)])
async def test_star_mode_ranks_by_degree_then_entity_id(limit, truncated):
    storage, calls = _make_storage(
        [{"node_info": [], "relationships": [], "is_truncated": truncated}]
    )

    result = await storage.get_knowledge_graph("*", max_depth=1, max_nodes=limit)

    [(query, params)] = calls
    assert params == {"max_nodes": limit, "probe_limit": limit + 1}
    assert "ORDER BY degree DESC, n.entity_id ASC LIMIT $probe_limit" in query
    assert "ranked[0..$max_nodes] AS kept_nodes" in query
    assert "size(ranked) > $max_nodes AS is_truncated" in query
    assert (
        "WHEN size(kept_nodes) = 0 THEN [null] ELSE kept_nodes END AS a OPTIONAL MATCH (a)-[r]->(b)"
        in query
    )
    assert "WHERE b IN kept_nodes" in query
    assert result.is_truncated is truncated
