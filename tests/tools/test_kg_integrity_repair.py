"""Tests for the KG integrity repair command construction."""

import pytest

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    ("embedding_dim", "expected_embedding_dim"), [("", 1024), ("1536", 1536)]
)
async def test_cli_opens_the_configured_backends(
    monkeypatch, capsys, embedding_dim, expected_embedding_dim
):
    """The constructor's defaults are file-backed: a CLI naming no backends
    audits an empty local directory against a server deployment and reports
    it clean."""
    import lightrag
    from lightrag.tools import kg_integrity_repair

    opened: dict[str, object] = {}

    class _Graph:
        pass

    class _KV:
        pass

    class _DocStatus:
        pass

    class _FakeRAG:
        def __init__(self, **kwargs):
            opened.update(kwargs)
            self.workspace = kwargs.get("workspace")
            self.chunk_entity_relation_graph = _Graph()
            self.text_chunks = _KV()
            self.doc_status = _DocStatus()

        async def initialize_storages(self):
            return None

        async def finalize_storages(self):
            return None

    async def _audit(_rag, *, apply):
        return object()

    monkeypatch.setenv("EMBEDDING_DIM", embedding_dim)
    # The server sanitizes this name to "off_line"; the tool must open the same.
    monkeypatch.setenv("WORKSPACE", "off-line")
    monkeypatch.setenv("LIGHTRAG_KV_STORAGE", "PGKVStorage")
    monkeypatch.setenv("LIGHTRAG_GRAPH_STORAGE", "Neo4JStorage")
    monkeypatch.setenv("LIGHTRAG_DOC_STATUS_STORAGE", "MongoDocStatusStorage")
    monkeypatch.setattr(lightrag, "LightRAG", _FakeRAG)
    monkeypatch.setattr(kg_integrity_repair, "audit_kg_integrity", _audit)
    monkeypatch.setattr(kg_integrity_repair, "_print_report", lambda *_args: None)

    assert await kg_integrity_repair._async_main(apply=False, verbose=False) is True
    assert opened["embedding_func"].embedding_dim == expected_embedding_dim
    assert opened["workspace"] == "off_line"
    assert opened["kv_storage"] == "PGKVStorage"
    assert opened["graph_storage"] == "Neo4JStorage"
    assert opened["doc_status_storage"] == "MongoDocStatusStorage"
    # The audit never touches vectors, so no real vector store is opened.
    assert opened["vector_storage"] == "NoopVectorDBStorage"
    out = capsys.readouterr().out
    assert "'off_line': graph _Graph, KV _KV, doc status _DocStatus" in out


class _FakeGraph:
    """Bounded-iteration graph; a node name may be stored as several rows.

    ``get_nodes_batch`` returns one row per name, as a real backend does, so a
    second row of the same name is visible only as a repeated label.
    """

    def __init__(self, nodes, edges):
        self._nodes = nodes
        self._edges = edges
        self.whole_graph_reads = []

    async def iter_labels(self, batch_size):
        labels = [n["entity_id"] for n in self._nodes]
        for i in range(0, len(labels), batch_size):
            yield labels[i : i + batch_size]

    async def get_nodes_batch(self, names):
        rows = {n["entity_id"]: n for n in self._nodes}
        return {name: rows[name] for name in names if name in rows}

    async def iter_edges(self, batch_size):
        for i in range(0, len(self._edges), batch_size):
            yield [dict(e) for e in self._edges[i : i + batch_size]]

    async def get_all_nodes(self):
        self.whole_graph_reads.append("get_all_nodes")
        raise AssertionError("the audit must not load the whole graph")

    async def get_all_edges(self):
        self.whole_graph_reads.append("get_all_edges")
        raise AssertionError("the audit must not load the whole graph")


class _FakeKV:
    def __init__(self, rows):
        self._rows = rows
        self.read_keys = []

    async def get_by_id(self, key):
        return self._rows.get(key)

    async def get_by_ids(self, keys):
        self.read_keys.extend(keys)
        return [self._rows.get(k) for k in keys]


class _FakeDocStatus:
    def __init__(self, rows):
        self._rows = rows

    async def get_docs_by_statuses(self, _statuses, strict=True):
        return self._rows


class _FakeRAG:
    def __init__(self, nodes, edges, chunks, doc_ids, entity_rows, relation_rows):
        self.chunk_entity_relation_graph = _FakeGraph(nodes, edges)
        self.text_chunks = _FakeKV(chunks)
        self.full_entities = _FakeKV(entity_rows)
        self.full_relations = _FakeKV(relation_rows)
        self.doc_status = _FakeDocStatus({d: {} for d in doc_ids})
        self.entity_chunks = None
        self.relation_chunks = None
        self.anchor_writes = []

    async def _union_doc_recovery_anchors(self, doc_id, names, pairs, **kwargs):
        self.anchor_writes.append(doc_id)


async def test_audit_streams_and_merges_source_ids_across_duplicate_edges():
    """One edge pair stored as two rows, read in different batches, is one
    relation whose chunks are the union of both rows."""
    from lightrag.tools.kg_integrity_repair import audit_kg_integrity

    rag = _FakeRAG(
        nodes=[
            {"entity_id": "A", "source_id": "chunk-1"},
            {"entity_id": "B", "source_id": "chunk-1<SEP>chunk-2"},
        ],
        edges=[
            {"source": "A", "target": "B", "source_id": "orphan-chunk"},
            {"source": "B", "target": "A", "source_id": "chunk-2"},
            # doc-3 owns this relation and no entity. Its relation row names
            # the pair, so only its entity row is checked, and that row is a
            # dict the purge still rejects (no ``entity_names`` list). Its
            # endpoints are not nodes, so it is also a dangling edge.
            {"source": "C", "target": "D", "source_id": "chunk-3"},
        ],
        chunks={
            "chunk-1": {"full_doc_id": "doc-1"},
            "chunk-2": {"full_doc_id": "doc-2"},
            "chunk-3": {"full_doc_id": "doc-3"},
        },
        doc_ids=["doc-1", "doc-2", "doc-3"],
        entity_rows={"doc-3": {"count": 0}, "doc-2": {"entity_names": ["B"]}},
        relation_rows={"doc-3": {"relation_pairs": [["C", "D"]], "count": 1}},
    )

    # batch_size=1 puts each label, node read and edge row in its own batch.
    report = await audit_kg_integrity(rag, apply=True, batch_size=1)

    assert report["entities_total"] == 2
    assert report["relations_total"] == 2
    assert report["orphan_relations"] == []
    assert report["anchorless_docs"] == []
    assert report["missing_entity_anchors"] == {"doc-1": ["A", "B"], "doc-3": []}
    assert report["missing_relation_anchors"] == {"doc-2": [["A", "B"]]}
    assert report["dangling_edge_count"] == 1
    assert report["dangling_edges"] == [["C", "D"]]
    assert report["self_loop_count"] == 0
    assert report["apply_withheld"] is None
    assert rag.anchor_writes == ["doc-1", "doc-2", "doc-3"]
    # Each chunk is read from text_chunks once, however many objects name it.
    assert sorted(rag.text_chunks.read_keys) == [
        "chunk-1",
        "chunk-2",
        "chunk-3",
        "orphan-chunk",
    ]
    assert rag.chunk_entity_relation_graph.whole_graph_reads == []


async def test_audit_reports_self_loops_and_withholds_apply_on_duplicate_node_rows():
    """A self-loop is reported, never repaired; a node name stored twice makes
    the node scan incomplete, so --apply writes no anchor at all."""
    from lightrag.tools.kg_integrity_repair import audit_kg_integrity

    rag = _FakeRAG(
        nodes=[
            {"entity_id": "A", "source_id": "chunk-1"},
            {"entity_id": "A", "source_id": "chunk-2"},
        ],
        edges=[{"source": "A", "target": "A", "source_id": "chunk-1"}],
        chunks={
            "chunk-1": {"full_doc_id": "doc-1"},
            "chunk-2": {"full_doc_id": "doc-2"},
        },
        # doc-2 would get its missing anchors; doc-9 would be certified empty.
        doc_ids=["doc-1", "doc-9"],
        entity_rows={},
        relation_rows={},
    )

    report = await audit_kg_integrity(rag, apply=True)

    assert report["duplicate_entity_rows"] == 1
    assert report["self_loop_count"] == 1
    assert report["self_loops"] == ["A"]
    assert report["dangling_edge_count"] == 0
    # get_nodes_batch returns the second row only: doc-1's claim to A is
    # invisible, which is exactly why no anchor may be written.
    assert report["missing_entity_anchors"] == {"doc-2": ["A"]}
    assert report["missing_relation_anchors"] == {"doc-1": [["A", "A"]]}
    assert report["anchorless_docs"] == ["doc-9"]
    assert "1 entity name(s) stored as several rows" in report["apply_withheld"]
    assert report["repaired_docs"] == []
    assert rag.anchor_writes == []


async def test_audit_refuses_a_graph_without_bounded_iteration():
    from lightrag.base import BaseGraphStorage
    from lightrag.tools.export_graph import ExportError
    from lightrag.tools.kg_integrity_repair import audit_kg_integrity

    rag = _FakeRAG([], [], {}, [], {}, {})
    graph = rag.chunk_entity_relation_graph
    # The base class's fail-closed iterator, as a backend without it inherits.
    graph.iter_labels = lambda batch_size: BaseGraphStorage.iter_labels(
        graph, batch_size
    )

    with pytest.raises(ExportError, match="does not support bounded label"):
        await audit_kg_integrity(rag)
    assert graph.whole_graph_reads == []
