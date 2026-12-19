"""``get_knowledge_graph('*')`` must break degree ties on the entity label.

The BaseGraphStorage contract ranks by degree descending, ties on the label
ascending, because ``LIMIT max_nodes`` almost always cuts through a band of
equal-degree entities: with no second sort key, which nodes survive is whatever
order the plan happened to produce, so the same graph can answer differently
run to run.

The Cypher is asserted rather than the returned node set: exercising the real
ordering needs a live Neo4j, and the ORDER BY clause is the whole fix.
"""

import re

import pytest

from lightrag.kg.neo4j_impl import Neo4JStorage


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
        self._calls.append(query)
        # Keep the last result once the scripted ones are used up, so an
        # unexpected extra query surfaces as a bad record rather than IndexError.
        return self._results.pop(0) if len(self._results) > 1 else self._results[0]


class _FakeDriver:
    def __init__(self, results, calls):
        self._results = results
        self._calls = calls

    def session(self, **kwargs):
        return _FakeSession(self._results, self._calls)


def _make_storage(records):
    calls = []
    storage = Neo4JStorage(
        namespace="chunk_entity_relation",
        global_config={"max_graph_nodes": 1000},
        embedding_func=None,
        workspace="test",
    )
    storage._driver = _FakeDriver([_FakeResult(r) for r in records], calls)
    storage._DATABASE = "neo4j"
    return storage, calls


class _FakeNode(dict):
    def __init__(self, node_id, entity_id):
        super().__init__(entity_id=entity_id)
        self.id = node_id


class _FakeRel(dict):
    type = "DIRECTED"

    def __init__(self, rel_id, start, end, weight):
        super().__init__(weight=weight)
        self.id = rel_id
        self.start_node = start
        self.end_node = end


@pytest.mark.asyncio
async def test_star_mode_ranks_by_degree_then_entity_id():
    a, b, c = _FakeNode(1, "A"), _FakeNode(2, "B"), _FakeNode(3, "C")
    storage, calls = _make_storage(
        [
            {"total": 5},
            {
                "node_info": [{"node": a}, {"node": b}, {"node": c}],
                # One group per kept node, holding that node's outgoing edges
                # to other kept nodes; an isolated node has an empty group.
                "relationship_groups": [
                    [_FakeRel(10, a, b, 1.0), _FakeRel(11, a, c, 2.0)],
                    [],
                    [_FakeRel(12, c, b, 3.0)],
                ],
            },
        ]
    )

    result = await storage.get_knowledge_graph("*", max_depth=1, max_nodes=3)

    assert len(calls) == 2, calls
    main_query = _normalize(calls[1])
    assert "ORDER BY degree DESC, n.entity_id ASC" in main_query, main_query
    # The tie-break is the point: a bare degree ordering is what allowed the
    # equal-degree band at the cutoff to come back in an arbitrary order.
    assert "ORDER BY degree DESC LIMIT" not in main_query, main_query
    # Degrees come from the degree store, and edges are read from the kept
    # nodes only: no unanchored relationship scan filtered afterwards.
    assert "COUNT { (n)--() } AS degree" in main_query, main_query
    assert "OPTIONAL MATCH" not in main_query, main_query
    assert "[(a)-[r]->(b) WHERE b IN kept_nodes | r]" in main_query, main_query
    assert result.is_truncated is True
    assert [node.labels for node in result.nodes] == [["A"], ["B"], ["C"]]
    assert [
        (edge.id, edge.source, edge.target, edge.properties) for edge in result.edges
    ] == [
        ("10", "1", "2", {"weight": 1.0}),
        ("11", "1", "3", {"weight": 2.0}),
        ("12", "3", "2", {"weight": 3.0}),
    ]
