"""Chunk-local name reconciliation (``RECONCILE_CHUNK_ENTITY_NAMES``).

Spelling variants of one name inside a single chunk's records (case,
whitespace, dashes, apostrophes, full stops) are folded into one canonical
name before the merge, so a relation endpoint does not become a separate
``UNKNOWN`` node next to the entity it names. The ingestion path and the
deletion rebuild's cache path must reach the same names.
"""

from uuid import uuid4

import numpy as np
import pytest

from lightrag import LightRAG
from lightrag.operate import extract_entities, reconcile_chunk_entity_names
from lightrag.utils import EmbeddingFunc, Tokenizer

pytestmark = pytest.mark.offline


def _entity(name: str, entity_type: str = "organization", desc: str = "") -> dict:
    return {
        "entity_name": name,
        "entity_type": entity_type,
        "description": desc or f"{name} description",
        "source_id": "chunk-1",
    }


def _edge(src: str, tgt: str, desc: str = "") -> dict:
    return {
        "src_id": src,
        "tgt_id": tgt,
        "description": desc or f"{src} with {tgt}",
        "keywords": "k",
        "weight": 1.0,
        "source_id": "chunk-1",
    }


def _records(entities, edges):
    nodes: dict[str, list[dict]] = {}
    for entity in entities:
        nodes.setdefault(entity["entity_name"], []).append(entity)
    links: dict[tuple[str, str], list[dict]] = {}
    for edge in edges:
        links.setdefault((edge["src_id"], edge["tgt_id"]), []).append(edge)
    return nodes, links


@pytest.mark.parametrize(
    ("entities", "edges", "text", "expected_nodes", "expected_edges"),
    [
        pytest.param(
            [_entity("OpenAI"), _entity("Microsoft")],
            [_edge("Openai", "Microsoft")],
            None,
            ["OpenAI", "Microsoft"],
            [("OpenAI", "Microsoft")],
            id="endpoint-takes-entity-spelling",
        ),
        pytest.param(
            # U+2011 non-breaking hyphen vs ASCII hyphen, plus case and space.
            [_entity("Sous‑lieutenant", "rank"), _entity("sous lieutenant", "rank")],
            [],
            None,
            ["Sous‑lieutenant"],
            [],
            id="entity-variants-merge-into-first",
        ),
        pytest.param(
            [_entity("U.S.", "location"), _entity("Texas", "location")],
            [_edge("US", "Texas")],
            None,
            ["U.S.", "Texas"],
            [("U.S.", "Texas")],
            id="full-stops-ignored",
        ),
        pytest.param(
            [_entity("C#", "language"), _entity("Python", "language")],
            [_edge("C", "Python")],
            None,
            ["C#", "Python"],
            [("C", "Python")],
            id="other-punctuation-counts",
        ),
        pytest.param(
            [_entity("GPT-1.5", "model"), _entity("Lab")],
            [_edge("GPT 15", "Lab")],
            None,
            ["GPT-1.5", "Lab"],
            [("GPT 15", "Lab")],
            id="decimal-point-counts",
        ),
        pytest.param(
            [_entity("Apple", "organization"), _entity("apple", "food")],
            [_edge("APPLE", "apple")],
            None,
            ["Apple", "apple"],
            [("APPLE", "apple")],
            id="type-conflict-left-alone",
        ),
        pytest.param(
            # The second spelling is the one the chunk text uses.
            [_entity("Acme")],
            [_edge("Acme", "ZETA corp"), _edge("Acme", "Zeta Corp")],
            "Acme signed with Zeta Corp.",
            ["Acme"],
            [("Acme", "Zeta Corp")],
            id="endpoint-only-group-prefers-verbatim-spelling",
        ),
        pytest.param(
            [_entity("OpenAI"), _entity("Microsoft")],
            [_edge("OpenAI", "openai"), _edge("Microsoft", "Openai")],
            None,
            ["OpenAI", "Microsoft"],
            [("Microsoft", "OpenAI")],
            id="self-loop-dropped-and-reverse-direction-joined",
        ),
    ],
)
def test_reconcile_chunk_entity_names(
    entities, edges, text, expected_nodes, expected_edges
):
    nodes, links = _records(entities, edges)
    snapshot = repr((nodes, links))

    new_nodes, new_edges, report = reconcile_chunk_entity_names(nodes, links, text)

    assert list(new_nodes) == expected_nodes
    assert list(new_edges) == expected_edges
    for name, records in new_nodes.items():
        assert {record["entity_name"] for record in records} == {name}
    for (src, tgt), records in new_edges.items():
        assert {(record["src_id"], record["tgt_id"]) for record in records} == {
            (src, tgt)
        }
    # Input records are copied, never mutated.
    assert repr((nodes, links)) == snapshot
    # Folded records are kept: nothing the model extracted is discarded except
    # a relation that became a self-loop.
    assert sum(map(len, new_nodes.values())) == len(entities)
    assert sum(map(len, new_edges.values())) == len(edges) - report.dropped_self_loops


def test_reconciliation_report_counts():
    nodes, links = _records(
        [_entity("OpenAI"), _entity("Openai"), _entity("Microsoft")],
        [_edge("OPENAI", "Microsoft"), _edge("openai", "OpenAI")],
    )
    _, _, report = reconcile_chunk_entity_names(nodes, links)
    assert report.renamed == {
        "Openai": "OpenAI",
        "OPENAI": "OpenAI",
        "openai": "OpenAI",
    }
    assert report.merged_entities == 1
    assert report.rewritten_endpoints == 1
    assert report.dropped_self_loops == 1


# --- ingestion ---------------------------------------------------------------

_CHUNK = "OpenAI partnered with Microsoft."
_ANSWER = (
    "entity<|#|>OpenAI<|#|>organization<|#|>An AI lab\n"
    "entity<|#|>Microsoft<|#|>organization<|#|>A software company\n"
    "relation<|#|>Openai<|#|>Microsoft<|#|>partnership<|#|>OpenAI partnered with Microsoft\n"
    "<|COMPLETE|>"
)


class _Characters:
    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(c) for c in tokens)


def _global_config(llm, reconcile: bool, validator=None) -> dict:
    return {
        "llm_model_func": llm,
        "role_llm_funcs": {"extract": llm, "keyword": llm, "query": llm, "vlm": llm},
        "entity_extract_max_gleaning": 0,
        "entity_extract_max_records": 100,
        "entity_extract_max_entities": 40,
        "addon_params": {},
        "tokenizer": Tokenizer("characters", _Characters()),
        "llm_model_max_async": 1,
        "kg_extraction_validator": validator,
        "reconcile_chunk_entity_names": reconcile,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reconcile", "expected_edges"),
    [(True, [("OpenAI", "Microsoft")]), (False, [("Openai", "Microsoft")])],
)
async def test_extract_entities_reconciles_before_the_validator(
    reconcile, expected_edges
):
    async def llm(prompt, *args, **kwargs):
        return _ANSWER

    seen: list[list[tuple[str, str]]] = []

    def validator(chunk_key, chunk_text, maybe_nodes, maybe_edges):
        seen.append(list(maybe_edges))
        return maybe_nodes, maybe_edges

    chunks = {
        "chunk-1": {
            "tokens": len(_CHUNK),
            "content": _CHUNK,
            "full_doc_id": "doc-1",
            "chunk_order_index": 0,
            "file_path": "doc-1.txt",
        }
    }
    ((nodes, edges),) = await extract_entities(
        chunks, _global_config(llm, reconcile, validator)
    )

    assert list(nodes) == ["OpenAI", "Microsoft"]
    assert list(edges) == expected_edges
    # The hook judges the names the merge will receive.
    assert seen == [expected_edges]


# --- deletion rebuild ---------------------------------------------------------

# Chunk marker -> extraction answer. Both name the relation endpoint "Openai"
# while the entity record says "OpenAI".
_ANSWERS = {
    "ALPHA": (
        "entity<|#|>OpenAI<|#|>organization<|#|>OpenAI fact from alpha\n"
        "entity<|#|>Microsoft<|#|>organization<|#|>Microsoft fact from alpha\n"
        "relation<|#|>Openai<|#|>Microsoft<|#|>deal<|#|>Deal told in alpha\n"
        "<|COMPLETE|>"
    ),
    "BETA": (
        "entity<|#|>OpenAI<|#|>organization<|#|>OpenAI fact from beta\n"
        "entity<|#|>Microsoft<|#|>organization<|#|>Microsoft fact from beta\n"
        "relation<|#|>Microsoft<|#|>OPENAI<|#|>deal<|#|>Deal told in beta\n"
        "<|COMPLETE|>"
    ),
}


class _StubLLM:
    def __init__(self):
        self.calls = 0

    async def __call__(self, prompt, system_prompt=None, history_messages=None, **kw):
        self.calls += 1
        for marker, answer in _ANSWERS.items():
            if f"{marker} paragraph" in prompt:
                return answer
        raise AssertionError(f"unexpected LLM prompt: {prompt[:200]!r}")


async def _embed(texts):
    return np.ones((len(texts), 8))


@pytest.mark.asyncio
async def test_deletion_rebuild_reaches_the_reconciled_names(tmp_path):
    """The rebuild re-parses the cached raw answer, which still says
    "Openai"; it must reconcile it again to find the stored relation's
    records, or the relation keeps the deleted document's description."""
    llm = _StubLLM()
    rag = LightRAG(
        working_dir=str(tmp_path),
        workspace=f"reconcile_{uuid4().hex}",
        llm_model_func=llm,
        embedding_func=EmbeddingFunc(embedding_dim=8, func=_embed),
        tokenizer=Tokenizer("characters", _Characters()),
        max_parallel_insert=1,
        entity_extract_max_gleaning=0,
        reconcile_chunk_entity_names=True,
    )
    await rag.initialize_storages()
    try:
        for doc_id, text in (
            ("doc-1", "ALPHA paragraph."),
            ("doc-2", "ALPHA paragraph.\n\nBETA paragraph."),
        ):
            await rag.ainsert(
                text,
                split_by_character="\n\n",
                split_by_character_only=True,
                ids=[doc_id],
                file_paths=[f"{doc_id}.txt"],
            )
        graph = rag.chunk_entity_relation_graph
        labels = sorted(await graph.get_all_labels())
        assert labels == ["Microsoft", "OpenAI"]
        edge = await graph.get_edge("OpenAI", "Microsoft")
        assert "beta" in edge["description"]

        llm.calls = 0
        result = await rag.adelete_by_doc_id("doc-2")
        assert result.status == "success", result.message

        assert llm.calls == 0  # rebuilt from the cache, not re-extracted
        assert sorted(await graph.get_all_labels()) == ["Microsoft", "OpenAI"]
        edge = await graph.get_edge("OpenAI", "Microsoft")
        assert edge["description"] == "Deal told in alpha"
        node = await graph.get_node("OpenAI")
        assert node["description"] == "OpenAI fact from alpha"
    finally:
        await rag.finalize_storages()
