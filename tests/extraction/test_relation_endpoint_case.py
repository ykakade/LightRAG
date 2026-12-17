"""A relation endpoint that differs from a chunk's entity only in case is named
as that entity, at ingestion and in the deletion rebuild.

Without this, ``entity OpenAI`` plus ``relation openai -> Microsoft`` in one
chunk gave the graph an ``UNKNOWN`` placeholder node ``openai`` beside the
real ``OpenAI`` node, holding the relation.
"""

from unittest.mock import AsyncMock

import pytest

from lightrag.kg.shared_storage import initialize_share_data
from lightrag.operate import (
    _match_endpoint_case,
    extract_entities,
    rebuild_knowledge_from_chunks,
)
from lightrag.utils import Tokenizer

pytestmark = pytest.mark.offline


def _edge(src: str, tgt: str, description: str) -> list[dict]:
    return [{"src_id": src, "tgt_id": tgt, "description": description}]


@pytest.mark.parametrize(
    "entities, edges, expected, rewritten",
    [
        pytest.param(
            ["OpenAI", "Microsoft"],
            {("openai", "MICROSOFT"): _edge("openai", "MICROSOFT", "partner")},
            {("OpenAI", "Microsoft"): "partner"},
            2,
            id="both-endpoints-renamed",
        ),
        pytest.param(
            ["OpenAI"],
            {("openai", "Azure"): _edge("openai", "Azure", "hosted on")},
            {("OpenAI", "Azure"): "hosted on"},
            1,
            id="unknown-endpoint-kept",
        ),
        pytest.param(
            ["Apple", "APPLE", "Tim Cook"],
            {("apple", "Tim Cook"): _edge("apple", "Tim Cook", "CEO")},
            {("apple", "Tim Cook"): "CEO"},
            0,
            id="ambiguous-match-left-as-written",
        ),
        pytest.param(
            ["OpenAI"],
            {("openai", "OpenAI"): _edge("openai", "OpenAI", "same")},
            {},
            1,
            id="self-loop-dropped",
        ),
        pytest.param(
            ["OpenAI", "Microsoft"],
            {
                ("Microsoft", "OpenAI"): _edge("Microsoft", "OpenAI", "short"),
                ("openai", "Microsoft"): _edge("openai", "Microsoft", "much longer"),
            },
            {("Microsoft", "OpenAI"): "much longer"},
            1,
            id="reversed-duplicate-folded-longer-wins",
        ),
        pytest.param(
            ["OpenAI", "Microsoft"],
            {
                ("OpenAI", "Microsoft"): _edge("OpenAI", "Microsoft", "the longer"),
                ("openai", "Microsoft"): _edge("openai", "Microsoft", "short"),
            },
            {("OpenAI", "Microsoft"): "the longer"},
            1,
            id="duplicate-folded-held-wins",
        ),
    ],
)
def test_endpoints_named_as_chunk_entities(entities, edges, expected, rewritten):
    nodes = {name: [{"entity_name": name}] for name in entities}

    assert _match_endpoint_case(nodes, edges) == rewritten

    assert {key: records[0]["description"] for key, records in edges.items()} == (
        expected
    )
    for key, records in edges.items():
        assert (records[0]["src_id"], records[0]["tgt_id"]) == key
    assert list(nodes) == entities


@pytest.mark.asyncio
async def test_extract_entities_matches_an_endpoint_to_a_gleaned_entity(
    monkeypatch,
):
    """The match runs on the folded chunk: the entity may come from gleaning."""
    monkeypatch.setenv("MAX_EXTRACT_INPUT_TOKENS", "999999")

    class _Characters:
        def encode(self, content):
            return [ord(c) for c in content]

        def decode(self, tokens):
            return "".join(chr(c) for c in tokens)

    initial = (
        "entity<|#|>Microsoft<|#|>organization<|#|>A software company\n"
        "relation<|#|>openai<|#|>Microsoft<|#|>partnership<|#|>Microsoft "
        "invests in OpenAI\n<|COMPLETE|>"
    )
    gleaning = "entity<|#|>OpenAI<|#|>organization<|#|>An AI research lab\n<|COMPLETE|>"
    llm = AsyncMock(side_effect=[initial, gleaning])
    global_config = {
        "llm_model_func": llm,
        "role_llm_funcs": {"extract": llm},
        "entity_extract_max_gleaning": 1,
        "entity_extract_max_records": 100,
        "entity_extract_max_entities": 40,
        "addon_params": {},
        "tokenizer": Tokenizer("characters", _Characters()),
        "llm_model_max_async": 1,
    }

    [(nodes, edges)] = await extract_entities(
        chunks={
            "chunk-1": {
                "tokens": 10,
                "content": "Microsoft invests in OpenAI.",
                "full_doc_id": "doc-1",
                "chunk_order_index": 0,
            }
        },
        global_config=global_config,
    )

    assert llm.await_count == 2
    assert set(nodes) == {"Microsoft", "OpenAI"}
    assert list(edges) == [("OpenAI", "Microsoft")]
    assert edges[("OpenAI", "Microsoft")][0]["src_id"] == "OpenAI"


class _KV:
    def __init__(self, data=None):
        self.data = dict(data or {})

    async def get_by_id(self, key):
        return self.data.get(key)

    async def get_by_ids(self, keys):
        return [self.data.get(k) for k in keys]

    async def upsert(self, data):
        self.data.update(data)

    async def delete(self, keys):
        for key in keys:
            self.data.pop(key, None)


class _Graph:
    def __init__(self, nodes, edges):
        self.nodes = dict(nodes)
        self.edges = dict(edges)

    async def get_node(self, name):
        return self.nodes.get(name)

    async def has_node(self, name):
        return name in self.nodes

    async def upsert_node(self, name, node_data):
        self.nodes[name] = node_data

    async def get_edge(self, src, tgt):
        return self.edges.get((src, tgt)) or self.edges.get((tgt, src))

    async def upsert_edge(self, src, tgt, edge_data):
        self.edges[(src, tgt)] = edge_data

    async def get_node_edges(self, name):
        return [key for key in self.edges if name in key]


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["best_effort", "rollback"])
async def test_rebuild_reads_the_endpoint_as_extraction_named_it(policy):
    """The rebuild re-parses the cached row with the same match, so the stored
    ``OpenAI``~``Microsoft`` relation finds its record instead of falling back
    to its stale stored text."""
    initialize_share_data()

    class _Characters:
        def encode(self, content):
            return [ord(c) for c in content]

        def decode(self, tokens):
            return "".join(chr(c) for c in tokens)

    text_chunks = _KV(
        {
            "c1": {
                "content": "Microsoft invests in OpenAI.",
                "file_path": "news.txt",
                "full_doc_id": "doc-1",
                "llm_cache_list": ["default:extract:k1"],
            }
        }
    )
    llm_cache = _KV(
        {
            "default:extract:k1": {
                "cache_type": "extract",
                "return": "entity<|#|>OpenAI<|#|>organization<|#|>An AI lab\n"
                "relation<|#|>Microsoft<|#|>OPENAI<|#|>investment<|#|>"
                "Microsoft invests in OpenAI\n<|COMPLETE|>",
                "original_prompt": "user prompt\nsystem prompt",
            }
        }
    )
    stale = {"source_id": "c1<SEP>c-deleted", "file_path": "old.txt"}
    graph = _Graph(
        nodes={
            "OpenAI": {"description": "stale", "entity_type": "organization", **stale},
            "Microsoft": {"description": "stale", "entity_type": "UNKNOWN", **stale},
        },
        edges={
            ("Microsoft", "OpenAI"): {
                "description": "stale edge text",
                "keywords": "old",
                "weight": 2.0,
                **stale,
            }
        },
    )
    global_config = {
        "llm_model_max_async": 1,
        "max_source_ids_per_entity": 10,
        "max_source_ids_per_relation": 10,
        "max_file_paths": 10,
        "source_ids_limit_method": "KEEP",
        "tokenizer": Tokenizer("characters", _Characters()),
        "summary_context_size": 1_000_000,
        "summary_max_tokens": 1_000_000,
        "force_llm_summary_on_merge": 6,
    }

    report = await rebuild_knowledge_from_chunks(
        entities_to_rebuild={},
        relationships_to_rebuild={("Microsoft", "OpenAI"): ["c1"]},
        knowledge_graph_inst=graph,
        entities_vdb=_KV(),
        relationships_vdb=_KV(),
        text_chunks_storage=text_chunks,
        llm_response_cache=llm_cache,
        global_config=global_config,
        rebuild_policy=policy,
    )

    assert report.degraded_relationships == {}
    edge = graph.edges[("Microsoft", "OpenAI")]
    assert edge["description"] == "Microsoft invests in OpenAI"
    assert edge["source_id"] == "c1"
