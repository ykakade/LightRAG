"""``QueryParam.chunk_fusion``: how the graph modes merge their chunk sources.

``round_robin`` (the default) must keep the historical interleave, chunk for
chunk. ``rrf`` must only reorder the same chunks, ranking a chunk that several
retrievers return (vector search, entity citations, relation citations) ahead
of chunks that one retriever found. Relation picks skip chunks the entities
already picked, so an entity/relation agreement shows only in the citations;
that case is pinned on its own.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from lightrag.base import QueryParam
from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.lightrag import LightRAG
from lightrag.operate import (
    _merge_all_chunks,
    fuse_chunk_lists_rrf,
    merge_chunk_lists_round_robin,
)
from lightrag.query_validation import (
    QueryChunkFusionError,
    validate_query_chunk_fusion,
)
from tests.llm.test_query_cache_user_prompt_prefix import (
    _FakeKVStorage,
    _RecordingModel,
    _answer_cache_keys,
    _kg_param,
    _query_global_config,
    _run_kg,
    stub_query_context,  # noqa: F401 - pytest fixture
)

pytestmark = pytest.mark.offline


def _chunk(chunk_id: str) -> dict:
    return {"chunk_id": chunk_id, "content": f"text of {chunk_id}", "file_path": "f.md"}


def _ids(chunks: list[dict]) -> list[str]:
    return [chunk["chunk_id"] for chunk in chunks]


def _graph_record(*chunk_ids: str) -> dict:
    return {"source_id": GRAPH_FIELD_SEP.join(chunk_ids)}


async def _merge(param, *, vector, entity, relation, entities, relations):
    """Run ``_merge_all_chunks`` with fixed entity/relation picks."""
    db = AsyncMock()
    db.global_config = {}
    with (
        patch(
            "lightrag.operate._find_related_text_unit_from_entities",
            AsyncMock(return_value=entity),
        ),
        patch(
            "lightrag.operate._find_related_text_unit_from_relations",
            AsyncMock(return_value=relation),
        ),
    ):
        return await _merge_all_chunks(
            filtered_entities=entities,
            filtered_relations=relations,
            vector_chunks=vector,
            text_chunks_db=db,
            query_param=param,
        )


# ---------------------------------------------------------------------------
# The pure merge functions.
# ---------------------------------------------------------------------------


def test_round_robin_interleaves_and_keeps_the_first_occurrence():
    merged = merge_chunk_lists_round_robin(
        (
            [_chunk("v1"), _chunk("v2"), _chunk("shared")],
            [_chunk("shared"), _chunk("e2")],
            [{"content": "no id"}, _chunk("r2")],
        )
    )
    assert _ids(merged) == ["v1", "shared", "v2", "e2", "r2"]


def test_rrf_ranks_a_chunk_several_rankings_hold_first():
    candidates = [_chunk(cid) for cid in ("v1", "e1", "r1", "v2", "shared")]
    rankings = [["v1", "v2", "shared"], ["e1", "shared"], ["r1", "shared"]]

    fused = fuse_chunk_lists_rrf(candidates, rankings, k=60)

    # shared: 1/63 + 1/62 + 1/62 beats any single first place (1/61).
    assert _ids(fused) == ["shared", "v1", "e1", "r1", "v2"]


def test_rrf_without_agreement_keeps_the_input_order():
    candidates = merge_chunk_lists_round_robin(
        ([_chunk("v1"), _chunk("v2")], [_chunk("e1")], [_chunk("r1"), _chunk("r2")])
    )
    rankings = [["v1", "v2"], ["e1"], ["r1", "r2"]]

    assert fuse_chunk_lists_rrf(candidates, rankings, k=60) == candidates


def test_rrf_only_reorders_and_counts_a_repeat_once():
    candidates = [_chunk("a"), _chunk("b"), _chunk("unranked")]
    # "a" repeated in one ranking must not vote twice: b (1/2 + 1/3) wins.
    rankings = [["a", "a", "b"], ["b"]]

    fused = fuse_chunk_lists_rrf(candidates, rankings, k=1)

    assert _ids(fused) == ["b", "a", "unranked"]
    assert sorted(_ids(fused)) == sorted(_ids(candidates))


def test_a_small_k_lets_one_top_rank_beat_two_low_ranks():
    candidates = [_chunk("top"), _chunk("agreed")]
    rankings = [["top", "x", "y", "z", "agreed"], ["w1", "w2", "w3", "w4", "agreed"]]

    assert _ids(fuse_chunk_lists_rrf(candidates, rankings, k=60)) == ["agreed", "top"]
    assert _ids(fuse_chunk_lists_rrf(candidates, rankings, k=1)) == ["top", "agreed"]


# ---------------------------------------------------------------------------
# _merge_all_chunks, the call the graph modes make.
# ---------------------------------------------------------------------------


MIX_SOURCES = dict(
    vector=[_chunk("v1"), _chunk("v2"), _chunk("v3"), _chunk("agreed")],
    entity=[_chunk("e1"), _chunk("agreed"), _chunk("e3")],
    relation=[_chunk("r1"), _chunk("r2")],
    entities=[_graph_record("e1"), _graph_record("agreed", "e3")],
    relations=[_graph_record("r1", "agreed"), _graph_record("r2")],
)


@pytest.mark.asyncio
async def test_default_merge_is_the_round_robin_interleave():
    merged = await _merge(QueryParam(mode="mix"), **MIX_SOURCES)

    assert _ids(merged) == ["v1", "e1", "r1", "v2", "agreed", "r2", "v3", "e3"]


@pytest.mark.asyncio
async def test_rrf_moves_the_chunk_all_three_retrievers_return_to_the_front():
    merged = await _merge(QueryParam(mode="mix", chunk_fusion="rrf"), **MIX_SOURCES)

    assert _ids(merged) == ["agreed", "v1", "e1", "r1", "v2", "r2", "v3", "e3"]
    # With chunk_top_k=2 round-robin sends v1, e1; RRF sends the agreed chunk.
    assert "agreed" in _ids(merged)[:2]


@pytest.mark.asyncio
async def test_rrf_counts_a_relation_citing_a_chunk_the_entities_picked():
    """Hybrid mode, no vector source: the relation picker skipped ``e2``
    because the entities had it, but the relation still cites it."""
    sources = dict(
        vector=[],
        entity=[_chunk("e1"), _chunk("e2")],
        relation=[_chunk("r1")],
        entities=[_graph_record("e1"), _graph_record("e2")],
        relations=[_graph_record("e2", "r1")],
    )

    round_robin = await _merge(QueryParam(mode="hybrid"), **sources)
    fused = await _merge(QueryParam(mode="hybrid", chunk_fusion="rrf"), **sources)

    assert _ids(round_robin) == ["e1", "r1", "e2"]
    assert _ids(fused) == ["e2", "e1", "r1"]


# ---------------------------------------------------------------------------
# Validation and the answer cache.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fusion,k,message",
    [("bm25", 60, "chunk_fusion must be one of"), ("rrf", 0, "chunk_fusion_rrf_k")],
)
def test_unusable_fusion_settings_are_rejected(fusion, k, message):
    with pytest.raises(QueryChunkFusionError, match=message):
        validate_query_chunk_fusion(fusion, k)


def test_k_is_not_checked_for_round_robin():
    validate_query_chunk_fusion("round_robin", 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("method_name", ["aquery_llm", "aquery_data"])
async def test_core_entry_points_reject_an_unknown_fusion_before_storage_access(
    method_name,
):
    """The bare namespace has no storages: reaching one raises AttributeError."""
    with pytest.raises(QueryChunkFusionError):
        await getattr(LightRAG, method_name)(
            SimpleNamespace(),
            "a long enough query",
            param=QueryParam(mode="mix", chunk_fusion="weighted"),
        )


@pytest.mark.asyncio
async def test_rrf_partitions_the_answer_cache_and_the_default_keeps_its_key(
    stub_query_context,  # noqa: F811
):
    cache = _FakeKVStorage()
    model = _RecordingModel()
    cfg = _query_global_config(model)

    await _run_kg(_kg_param(), cfg, cache)
    await _run_kg(_kg_param(chunk_fusion="round_robin"), cfg, cache)
    assert model.calls == 1

    await _run_kg(_kg_param(chunk_fusion="rrf"), cfg, cache)
    await _run_kg(_kg_param(chunk_fusion="rrf", chunk_fusion_rrf_k=10), cfg, cache)
    await _run_kg(_kg_param(chunk_fusion="rrf"), cfg, cache)
    assert model.calls == 3
    assert len(_answer_cache_keys(cache)) == 3
