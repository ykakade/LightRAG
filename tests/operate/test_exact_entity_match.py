"""``exact_entity_match``: keywords looked up as exact entity names.

``_get_node_data`` reads the exact-name candidates in the same graph batch as
the vector hits; the candidates that exist rank first, in keyword order, and
the merged list keeps ``top_k`` entities. With no candidates the vector hits
pass through as before.
"""

from unittest.mock import AsyncMock

import pytest

from lightrag import operate
from lightrag.base import QueryParam

pytestmark = pytest.mark.offline

# Unequal degrees, so a node read under the wrong id shows in "rank".
_NODES = {
    "Acme Corp": {"entity_type": "organization", "created_at": 11},
    "Bob": {"entity_type": "person", "created_at": 22},
    "Zed": {"entity_type": "person", "created_at": 33},
}
_DEGREES = {"Acme Corp": 3, "Bob": 5, "Zed": 7}


class _Graph:
    def __init__(self):
        self.read_ids: list[list[str]] = []

    async def get_nodes_batch(self, node_ids):
        self.read_ids.append(list(node_ids))
        return {nid: dict(_NODES[nid]) for nid in node_ids if nid in _NODES}

    async def node_degrees_batch(self, node_ids):
        return {nid: _DEGREES.get(nid, 0) for nid in node_ids}


@pytest.mark.parametrize(
    "vector_hits, exact_names, top_k, expected, expected_read",
    [
        pytest.param(
            ["Zed", "Bob"],
            (),
            2,
            ["Zed", "Bob"],
            ["Zed", "Bob"],
            id="off-vector-hits-only",
        ),
        pytest.param(
            ["Zed", "Bob"],
            ("Acme Corp", "Missing", "Bob"),
            2,
            # Exact names first in keyword order; Bob once; Zed cut by top_k.
            ["Acme Corp", "Bob"],
            ["Acme Corp", "Missing", "Bob", "Zed"],
            id="exact-first-dedup-capped",
        ),
        pytest.param(
            [],
            ("Acme Corp",),
            5,
            ["Acme Corp"],
            ["Acme Corp"],
            id="no-vector-hits",
        ),
    ],
)
async def test_exact_names_rank_first_within_top_k(
    monkeypatch,
    lightrag_log_records,
    vector_hits,
    exact_names,
    top_k,
    expected,
    expected_read,
):
    monkeypatch.setattr(
        operate,
        "_find_most_related_edges_from_entities",
        AsyncMock(return_value=[]),
    )
    graph = _Graph()
    entities_vdb = AsyncMock()
    entities_vdb.cosine_better_than_threshold = 0.2
    # The vector store's created_at wins for a vector hit, as before.
    entities_vdb.query = AsyncMock(
        return_value=[{"entity_name": n, "created_at": f"vdb-{n}"} for n in vector_hits]
    )

    node_datas, _ = await operate._get_node_data(
        "kw",
        graph,
        entities_vdb,
        QueryParam(mode="local", top_k=top_k),
        exact_names=exact_names,
    )

    assert [n["entity_name"] for n in node_datas] == expected
    assert [n["rank"] for n in node_datas] == [_DEGREES[n] for n in expected]
    assert [n["created_at"] for n in node_datas] == [
        f"vdb-{n}" if n in vector_hits else _NODES[n]["created_at"] for n in expected
    ]
    # One read for both sources.
    assert graph.read_ids == [expected_read]
    # A candidate that is not in the graph is not storage damage.
    assert not any("storage is damaged" in r.getMessage() for r in lightrag_log_records)


def test_exact_entity_names_normalize_dedupe_and_drop_blanks():
    assert operate._exact_entity_names(
        ["Acme   Corp", " ", "Acme Corp", "Bob", ""]
    ) == ["Acme Corp", "Bob"]


async def test_kg_search_reports_only_the_names_it_found(monkeypatch):
    """``exact_entity_matches`` lists found names, not every candidate."""
    node_data = AsyncMock(
        return_value=([{"entity_name": "Zed"}, {"entity_name": "Acme Corp"}], [])
    )
    monkeypatch.setattr(operate, "_get_node_data", node_data)
    text_chunks_db = AsyncMock()
    text_chunks_db.embedding_func = None
    text_chunks_db.global_config = {"kg_chunk_pick_method": "WEIGHT"}

    result = await operate._perform_kg_search(
        query="q",
        ll_keywords="Acme Corp, Missing",
        hl_keywords="",
        knowledge_graph_inst=AsyncMock(),
        entities_vdb=AsyncMock(),
        relationships_vdb=AsyncMock(),
        text_chunks_db=text_chunks_db,
        query_param=QueryParam(mode="local", top_k=5),
        exact_entity_names=["Acme Corp", "Missing"],
    )

    assert node_data.await_args.kwargs["exact_names"] == ["Acme Corp", "Missing"]
    assert result["exact_entity_matches"] == ["Acme Corp"]


async def test_aquery_data_forwards_the_option(monkeypatch):
    """``aquery_data`` copies ``QueryParam`` field by field; this one included."""
    from types import SimpleNamespace

    from lightrag import LightRAG

    kg_query = AsyncMock(return_value=None)
    monkeypatch.setattr("lightrag.lightrag.kg_query", kg_query)
    rag = SimpleNamespace(
        _build_global_config=lambda: {},
        _query_done=AsyncMock(),
        chunk_entity_relation_graph=None,
        entities_vdb=None,
        relationships_vdb=None,
        text_chunks=None,
        chunks_vdb=None,
        llm_response_cache=None,
    )

    await LightRAG.aquery_data(
        rag,
        "who is Acme Corp?",
        param=QueryParam(mode="local", exact_entity_match=True),
    )

    assert kg_query.await_args.args[5].exact_entity_match is True
