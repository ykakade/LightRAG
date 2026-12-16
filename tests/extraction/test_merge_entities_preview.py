"""`apreview_merge_entities` reports exactly what `amerge_entities` then does,
and writes nothing.

The fixture graph has every relation shape a merge handles:

- A--D: incident to one source only, so it is *redirected* to the target.
- A--C, B--C, T--C: three edges onto the same neighbour, *collapsed* into
  one relation T--C (weights 1, 3 and 2; the merge keeps the max).
- A--B: between two sources, so it would become a self-loop and is *dropped*.
- T--E: the target's own relation, *kept*.

Entity types differ between the inputs (A is ORG, B is COMPANY), which the
report flags because ``keep_first`` silently picks A's.
"""

import copy

import pytest

from lightrag import utils_graph
from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.kg.shared_storage import initialize_share_data
from lightrag.utils import make_relation_chunk_key

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


@pytest.fixture(autouse=True)
def _shared_data():
    # Both public entry points take get_storage_keyed_lock.
    initialize_share_data()


def _edge(desc: str, keywords: str, chunks: list[str], weight: float) -> dict:
    return {
        "description": desc,
        "keywords": keywords,
        "source_id": GRAPH_FIELD_SEP.join(chunks),
        "weight": weight,
        "file_path": "doc.txt",
    }


class _Graph:
    def __init__(self):
        types = {"A": "ORG", "B": "COMPANY", "T": "ORG", "C": "PLACE"}
        self.nodes = {
            name: {
                "entity_id": name,
                "description": f"Entity {name}",
                "entity_type": types.get(name, "THING"),
                "source_id": f"chunk-{name.lower()}",
                "file_path": f"doc{name}.txt",
            }
            for name in ("A", "B", "T", "C", "D", "E")
        }
        self.edges = {
            ("A", "D"): _edge("A owns D", "owns", ["c-ad"], 1.0),
            ("A", "C"): _edge("A in C", "located", ["c-ac"], 1.0),
            ("C", "B"): _edge("B in C", "based", ["c-bc"], 3.0),
            ("T", "C"): _edge("T in C", "located", ["c-tc"], 2.0),
            ("A", "B"): _edge("A is B", "alias", ["c-ab"], 1.0),
            ("T", "E"): _edge("T makes E", "makes", ["c-te"], 1.0),
        }
        self.writes: list[str] = []

    async def has_node(self, node_id):
        return node_id in self.nodes

    async def get_node(self, node_id):
        return self.nodes.get(node_id)

    async def get_node_edges(self, node_id):
        return [pair for pair in self.edges if node_id in pair]

    async def get_edge(self, src, tgt):
        return self.edges.get((src, tgt)) or self.edges.get((tgt, src))

    async def upsert_node(self, node_id, node_data):
        self.writes.append(f"upsert_node:{node_id}")
        self.nodes[node_id] = dict(node_data)

    async def upsert_edge(self, src, tgt, edge_data):
        self.writes.append(f"upsert_edge:{src}~{tgt}")
        self.edges.pop((tgt, src), None)
        self.edges[(src, tgt)] = dict(edge_data)

    async def delete_node(self, node_id):
        self.writes.append(f"delete_node:{node_id}")
        self.nodes.pop(node_id, None)
        self.edges = {k: v for k, v in self.edges.items() if node_id not in k}

    async def index_done_callback(self):
        return True


class _VDB:
    def __init__(self):
        self.global_config = {"workspace": "preview-test"}
        self.writes: list[str] = []

    async def upsert(self, data):
        self.writes.append("upsert")

    async def delete(self, ids):
        self.writes.append("delete")

    async def index_done_callback(self):
        return True


class _KV:
    def __init__(self, data):
        self.data = dict(data)
        self.writes: list[str] = []

    async def get_by_id(self, key):
        return self.data.get(key)

    async def upsert(self, data):
        self.writes.append("upsert")
        self.data.update(data)

    async def delete(self, keys):
        self.writes.append("delete")
        for key in keys:
            self.data.pop(key, None)

    async def index_done_callback(self):
        return True


def _stores():
    graph = _Graph()
    entity_chunks = _KV(
        {
            "A": {"chunk_ids": ["c-a1", "c-a2"], "count": 2},
            "T": {"chunk_ids": ["c-t1"], "count": 1},
            # B has no row: the merge falls back to its graph source_id.
        }
    )
    relation_chunks = _KV(
        {
            make_relation_chunk_key("A", "C"): {"chunk_ids": ["c-ac"], "count": 1},
            make_relation_chunk_key("B", "C"): {"chunk_ids": ["c-bc"], "count": 1},
        }
    )
    return graph, _VDB(), _VDB(), entity_chunks, relation_chunks


def _undirected(edges: dict) -> dict:
    return {tuple(sorted(pair)): data for pair, data in edges.items()}


async def test_preview_writes_nothing_and_matches_the_merge():
    graph, entities_vdb, relationships_vdb, entity_chunks, relation_chunks = _stores()
    before = (
        copy.deepcopy(graph.nodes),
        copy.deepcopy(graph.edges),
        copy.deepcopy(entity_chunks.data),
        copy.deepcopy(relation_chunks.data),
    )

    report = await utils_graph.apreview_merge_entities(
        graph,
        entities_vdb,
        ["A", "B"],
        "T",
        entity_chunks_storage=entity_chunks,
        relation_chunks_storage=relation_chunks,
    )

    # Read-only: no store saw a write, and nothing changed.
    assert graph.writes == []
    assert entities_vdb.writes == relationships_vdb.writes == []
    assert entity_chunks.writes == relation_chunks.writes == []
    assert (
        graph.nodes,
        graph.edges,
        entity_chunks.data,
        relation_chunks.data,
    ) == before

    # The report classifies every input relation.
    by_pair = {(r["src_id"], r["tgt_id"]): r for r in report["relations"]}
    changes = {tuple(sorted(pair)): r["change"] for pair, r in by_pair.items()}
    assert changes == {
        ("D", "T"): "redirected",
        ("C", "T"): "collapsed",
        ("E", "T"): "kept",
    }
    collapsed = next(r for r in report["relations"] if r["change"] == "collapsed")
    assert sorted(collapsed["input_weights"]) == [1.0, 2.0, 3.0]
    assert collapsed["weight"] == 3.0
    assert report["dropped_self_loops"] == [
        {"src_id": "A", "tgt_id": "B", "description": "A is B"}
    ]
    assert report["entities_to_remove"] == ["A", "B"]
    assert report["target_exists"] is True
    assert report["input_entity_types"] == ["ORG", "COMPANY"]
    assert report["summary"] == {
        "entities_removed": 2,
        "relations_before": 6,
        "relations_after": 3,
        "redirected": 1,
        "collapsed": 1,
        "dropped_self_loops": 1,
        "entity_type_conflict": True,
    }
    # A's two rows, B's graph fallback and T's row: four distinct chunks.
    assert report["chunk_tracking"] == {
        "entity_row": "written",
        "entity_chunk_count": 4,
        "relation_rows_written": 3,
        "relation_rows_retired": 4,
    }

    # Now run the real merge on the same stores: it must do what was shown.
    await utils_graph.amerge_entities(
        graph,
        entities_vdb,
        relationships_vdb,
        ["A", "B"],
        "T",
        entity_chunks_storage=entity_chunks,
        relation_chunks_storage=relation_chunks,
    )

    merged = graph.nodes["T"]
    preview_entity = report["merged_entity"]
    assert merged["entity_type"] == preview_entity["entity_type"]
    assert merged["description"] == preview_entity["description"]
    assert merged["file_path"] == preview_entity["file_path"]
    assert "A" not in graph.nodes and "B" not in graph.nodes

    after = _undirected(graph.edges)
    assert set(after) == {tuple(sorted(pair)) for pair in by_pair}
    for pair, relation in by_pair.items():
        edge = after[tuple(sorted(pair))]
        assert edge["weight"] == relation["weight"]
        assert edge["keywords"] == relation["keywords"]
        assert edge["description"] == relation["description"]

    assert len(entity_chunks.data["T"]["chunk_ids"]) == 4
    assert len(relation_chunks.data) == 3


async def test_preview_reports_untracked_and_new_target():
    graph, entities_vdb, _, _, _ = _stores()

    report = await utils_graph.apreview_merge_entities(
        graph, entities_vdb, ["D", "E"], "Brand New"
    )

    assert report["target_exists"] is False
    assert report["target_entity"] == "Brand New"
    assert report["chunk_tracking"] == {
        "entity_row": "not_tracked",
        "entity_chunk_count": None,
        "relation_rows_written": None,
        "relation_rows_retired": None,
    }
    assert {r["change"] for r in report["relations"]} == {"redirected"}
    assert report["summary"]["entity_type_conflict"] is False
    assert graph.writes == []


async def test_preview_refuses_what_the_merge_refuses():
    graph, entities_vdb, _, _, _ = _stores()

    with pytest.raises(ValueError, match="Missing"):
        await utils_graph.apreview_merge_entities(
            graph, entities_vdb, ["A", "Missing"], "T"
        )
    with pytest.raises(ValueError, match="At least one source"):
        await utils_graph.apreview_merge_entities(graph, entities_vdb, [], "T")
    assert graph.writes == []
