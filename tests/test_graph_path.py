"""Bidirectional shortest-path search between entities (lightrag.graph_path)."""

import random
from types import SimpleNamespace

import networkx as nx
import pytest

from lightrag.graph_path import (
    EntityNotFoundError,
    find_entity_path,
)
from lightrag.lightrag import LightRAG

pytestmark = pytest.mark.offline


class _FakeGraph:
    """Undirected graph exposing the batch reads find_entity_path uses.

    Edges are listed in their STORED direction, never with the queried node
    first (the MongoDB / Memgraph / OpenSearch shape), and an edge record is
    readable only in the stored direction, so both the far-endpoint rule and
    the reversed edge lookup are exercised.
    """

    def __init__(self, edges, nodes=()):
        self.stored: dict[tuple[str, str], dict] = {}
        self.nodes: dict[str, dict] = {n: {"entity_type": "T"} for n in nodes}
        self.batch_sizes: list[int] = []
        for src, tgt in edges:
            self.stored[(src, tgt)] = {"description": f"{src}->{tgt}"}
            self.nodes.setdefault(src, {"entity_type": "T"})
            self.nodes.setdefault(tgt, {"entity_type": "T"})

    async def has_node(self, node_id):
        return node_id in self.nodes

    async def get_nodes_edges_batch(self, node_ids):
        self.batch_sizes.append(len(node_ids))
        return {
            n: [e for e in self.stored if n in e] if n in self.nodes else []
            for n in node_ids
        }

    async def get_nodes_batch(self, node_ids):
        return {n: dict(self.nodes[n]) for n in node_ids if n in self.nodes}

    async def get_edges_batch(self, pairs):
        return {
            (p["src"], p["tgt"]): dict(self.stored[(p["src"], p["tgt"])])
            for p in pairs
            if (p["src"], p["tgt"]) in self.stored
        }


@pytest.mark.parametrize("seed", [1, 7, 42])
async def test_hop_count_matches_networkx_on_random_graphs(seed):
    """Independent oracle: every pair's hop count equals nx's, and the path is
    a real walk over stored edges with its records attached in path order."""
    rng = random.Random(seed)
    g = nx.gnm_random_graph(60, 75, seed=seed)
    names = {i: f"E{i:02d}" for i in g.nodes}
    # Store each edge in a random direction.
    edges = [
        (names[a], names[b]) if rng.random() < 0.5 else (names[b], names[a])
        for a, b in g.edges
    ]
    fake = _FakeGraph(edges, nodes=names.values())
    undirected = {frozenset(e) for e in edges}
    mismatches = []
    for a, b in [tuple(rng.sample(sorted(g.nodes), 2)) for _ in range(40)]:
        res = await find_entity_path(fake, names[a], names[b], max_depth=10)
        if nx.has_path(g, a, b):
            want = nx.shortest_path_length(g, a, b)
            ok = (
                res.status == "found"
                and res.hops == want
                and res.path[0] == names[a]
                and res.path[-1] == names[b]
                and all(frozenset(p) in undirected for p in zip(res.path, res.path[1:]))
                and [n.id for n in res.nodes] == res.path
                and all(e.properties.get("description") for e in res.edges)
            )
        else:
            want = None
            ok = res.status in ("not_connected", "depth_limit") and res.path == []
        if not ok:
            mismatches.append((names[a], names[b], want, res.status, res.path))
    assert mismatches == []


async def test_path_and_records_in_order():
    # A-B-C-D chain, plus a longer A-X-Y-Z-D detour; edges stored backwards.
    fake = _FakeGraph(
        [
            ("B", "A"),
            ("C", "B"),
            ("D", "C"),
            ("X", "A"),
            ("Y", "X"),
            ("Z", "Y"),
            ("D", "Z"),
        ]
    )
    res = await find_entity_path(fake, "A", "D")
    out = res.to_dict()
    assert out["status"] == "found" and out["hops"] == 3
    assert out["path"] == ["A", "B", "C", "D"]
    assert [(e["source"], e["target"]) for e in out["edges"]] == [
        ("A", "B"),
        ("B", "C"),
        ("C", "D"),
    ]
    # id matches GET /graphs (sorted endpoints); props come from the stored row.
    assert out["edges"][0]["id"] == "A-B"
    assert out["edges"][2]["properties"] == {"description": "D->C"}
    assert out["nodes"][1] == {
        "id": "B",
        "labels": ["B"],
        "properties": {"entity_type": "T"},
    }


async def test_same_source_and_target_is_zero_hops():
    fake = _FakeGraph([("A", "B")])
    res = await find_entity_path(fake, "A", "A")
    assert (res.status, res.path, res.hops, res.edges) == ("found", ["A"], 0, [])
    assert fake.batch_sizes == []


async def test_self_loop_is_not_a_step():
    fake = _FakeGraph([("A", "A"), ("A", "B")])
    res = await find_entity_path(fake, "A", "B")
    assert res.path == ["A", "B"]


@pytest.mark.parametrize(
    "target,max_depth,max_visited,status",
    [
        # A path exists at 4 hops; asking for at most 3 must say depth_limit,
        # not not_connected.
        ("E", 3, 10_000, "depth_limit"),
        # The budget stops the search before the sides meet.
        ("E", 4, 3, "budget_exhausted"),
        # An isolated target: its side runs dry on its first expansion, a
        # definite answer even though the source side could go deeper.
        ("Z", 3, 10_000, "not_connected"),
    ],
)
async def test_unfound_statuses(target, max_depth, max_visited, status):
    fake = _FakeGraph(
        [("A", "B"), ("B", "C"), ("C", "D"), ("D", "E"), ("E", "F")], nodes=["Z"]
    )
    res = await find_entity_path(
        fake, "A", target, max_depth=max_depth, max_visited=max_visited
    )
    assert (res.status, res.path, res.hops) == (status, [], None)


async def test_expands_the_smaller_side_first():
    """After the source hub's first level, the target side (one node) is the
    smaller frontier and is expanded instead of the hub's 501 neighbours; a
    one-sided search would read every one of them."""
    edges = [("S", f"L{i:03d}") for i in range(500)] + [("S", "M"), ("M", "T")]
    fake = _FakeGraph(edges)
    res = await find_entity_path(fake, "S", "T")
    assert res.path == ["S", "M", "T"]
    assert res.expanded_nodes == 2
    assert fake.batch_sizes == [1, 1]


async def test_large_frontier_is_read_in_bounded_batches():
    edges = [("S", f"L{i:04d}") for i in range(1200)] + [
        (f"L{i:04d}", "T") for i in range(1200)
    ]
    fake = _FakeGraph(edges)
    res = await find_entity_path(fake, "S", "T", max_depth=4)
    assert res.hops == 2
    assert max(fake.batch_sizes) <= 500


@pytest.mark.parametrize(
    "kwargs",
    [{"max_depth": 0}, {"max_depth": 11}, {"max_visited": 1}, {"max_depth": True}],
)
async def test_rejects_out_of_range_limits(kwargs):
    with pytest.raises(ValueError):
        await find_entity_path(_FakeGraph([("A", "B")]), "A", "B", **kwargs)


async def test_aget_entity_path_resolves_names_and_rejects_missing():
    fake = _FakeGraph([("Alice", "Bob")])
    rag = SimpleNamespace(chunk_entity_relation_graph=fake)
    out = await LightRAG.aget_entity_path(rag, "  Alice ", "Bob")
    assert out["path"] == ["Alice", "Bob"]
    with pytest.raises(EntityNotFoundError, match="target entity 'Carol'"):
        await LightRAG.aget_entity_path(rag, "Alice", "Carol")
