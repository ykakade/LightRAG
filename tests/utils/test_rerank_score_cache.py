"""Rerank score cache: reuse (reranker, query, chunk text) scores across queries.

``_call_reranker_with_cache`` sits between ``_rerank_documents`` and the
rerank function. These tests drive it through ``apply_rerank_if_enabled`` with
an in-memory KV, so they also pin that a cached result reads exactly like a
fresh one at the query boundary (order, ``top_n``, ``rerank_score``).
"""

from __future__ import annotations

import json
from functools import partial

import pytest

from lightrag.utils import apply_rerank_if_enabled, default_rerank_cache_identity

pytestmark = pytest.mark.offline


class _MemoryKV:
    def __init__(self, fail_reads: bool = False, fail_writes: bool = False):
        self.rows: dict[str, dict] = {}
        self.fail_reads = fail_reads
        self.fail_writes = fail_writes

    async def get_by_id(self, key):
        if self.fail_reads:
            raise RuntimeError("cache storage is down")
        return self.rows.get(key)

    async def upsert(self, data):
        if self.fail_writes:
            raise RuntimeError("cache storage is down")
        self.rows.update(data)


class _Reranker:
    """Pointwise scorer: the score is a fixed function of the text."""

    def __init__(self, scores: dict[str, float], legacy: bool = False):
        self.scores = scores
        self.legacy = legacy
        self.calls: list[tuple[str, list[str], int | None]] = []

    async def __call__(self, query, documents, top_n=None):
        self.calls.append((query, list(documents), top_n))
        if self.legacy:
            ranked = sorted(documents, key=lambda d: self.scores[d], reverse=True)
            return [{"content": text} for text in ranked[:top_n]]
        results = [
            {"index": i, "relevance_score": self.scores[text]}
            for i, text in enumerate(documents)
            if text in self.scores
        ]
        results.sort(key=lambda r: r["relevance_score"], reverse=True)
        return results[:top_n] if top_n is not None else results


_SCORES = {"alpha": 0.9, "beta": 0.2, "gamma": 0.6, "delta": 0.4}


def _docs(*texts):
    return [{"content": text, "chunk_id": f"chunk-{text}"} for text in texts]


def _config(reranker, kv, identity="test-reranker"):
    return {
        "rerank_model_func": reranker,
        "rerank_cache_storage": kv,
        "rerank_cache_identity": identity,
    }


async def _rerank(config, texts, query="what is alpha?", top_n=None):
    return await apply_rerank_if_enabled(
        query=query, retrieved_docs=_docs(*texts), global_config=config, top_n=top_n
    )


def _ranked(result):
    return [(doc["content"], doc["rerank_score"]) for doc in result]


@pytest.mark.asyncio
async def test_without_storage_the_reranker_is_called_as_before():
    reranker = _Reranker(_SCORES)
    config = {"rerank_model_func": reranker}

    result = await _rerank(config, ["alpha", "beta", "gamma"], top_n=2)

    assert reranker.calls == [("what is alpha?", ["alpha", "beta", "gamma"], 2)]
    assert _ranked(result) == [("alpha", 0.9), ("gamma", 0.6)]


@pytest.mark.asyncio
async def test_a_repeated_query_is_answered_from_the_cache():
    reranker = _Reranker(_SCORES)
    kv = _MemoryKV()
    config = _config(reranker, kv)

    first = await _rerank(config, ["alpha", "beta", "gamma"], top_n=2)
    second = await _rerank(config, ["gamma", "alpha", "beta"], top_n=2)

    # The miss scores every document (top_n=None) so each score can be kept.
    assert reranker.calls == [("what is alpha?", ["alpha", "beta", "gamma"], None)]
    assert _ranked(first) == _ranked(second) == [("alpha", 0.9), ("gamma", 0.6)]
    # Fields of the original chunk survive a cache hit.
    assert second[0]["chunk_id"] == "chunk-alpha"


@pytest.mark.asyncio
async def test_only_uncached_documents_reach_the_reranker():
    reranker = _Reranker(_SCORES)
    config = _config(reranker, _MemoryKV())

    await _rerank(config, ["alpha", "beta"])
    result = await _rerank(config, ["beta", "delta", "alpha", "gamma"])

    assert reranker.calls[1] == ("what is alpha?", ["delta", "gamma"], None)
    assert _ranked(result) == [
        ("alpha", 0.9),
        ("gamma", 0.6),
        ("delta", 0.4),
        ("beta", 0.2),
    ]


@pytest.mark.asyncio
async def test_a_repeated_text_is_sent_once_and_scored_for_every_copy():
    reranker = _Reranker(_SCORES)
    config = _config(reranker, _MemoryKV())

    result = await _rerank(config, ["beta", "alpha", "beta"])

    assert reranker.calls == [("what is alpha?", ["beta", "alpha"], None)]
    assert _ranked(result) == [("alpha", 0.9), ("beta", 0.2), ("beta", 0.2)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "identity"),
    [("another question", "test-reranker"), ("what is alpha?", "other-model")],
    ids=["other-query", "other-reranker"],
)
async def test_scores_are_scoped_to_the_query_and_the_reranker(query, identity):
    reranker = _Reranker(_SCORES)
    kv = _MemoryKV()

    await _rerank(_config(reranker, kv), ["alpha", "beta"])
    await _rerank(_config(reranker, kv, identity=identity), ["alpha", "beta"], query)

    assert len(reranker.calls) == 2
    assert len(kv.rows) == 2


@pytest.mark.asyncio
async def test_the_row_holds_hashes_and_scores_never_chunk_text():
    reranker = _Reranker(_SCORES)
    kv = _MemoryKV()

    await _rerank(_config(reranker, kv), ["alpha", "beta"])

    [(key, row)] = kv.rows.items()
    assert key.startswith("rerank:rerank:")
    assert row["cache_type"] == "rerank"
    assert row["chunk_id"] is None
    assert row["original_prompt"] == "what is alpha?"
    assert row["queryparam"] == {"rerank_cache_identity": "test-reranker"}
    assert sorted(json.loads(row["return"])["scores"].values()) == [0.2, 0.9]
    assert "alpha" not in row["return"] and "beta" not in row["return"]


@pytest.mark.asyncio
async def test_a_legacy_text_reranker_is_not_cached():
    reranker = _Reranker(_SCORES, legacy=True)
    kv = _MemoryKV()
    config = _config(reranker, kv)

    first = await _rerank(config, ["beta", "alpha", "gamma"], top_n=2)
    await _rerank(config, ["beta", "alpha", "gamma"], top_n=2)

    assert [doc["content"] for doc in first] == ["alpha", "gamma"]
    assert len(reranker.calls) == 2
    assert kv.rows == {}


@pytest.mark.asyncio
async def test_after_a_partial_hit_a_legacy_reply_reruns_the_full_list():
    """Cached scores exist, but the reranker now answers in the text format:
    the uncached half cannot be merged, so the whole list is reranked."""
    indexed = _Reranker(_SCORES)
    kv = _MemoryKV()
    await _rerank(_config(indexed, kv), ["alpha"])

    legacy = _Reranker(_SCORES, legacy=True)
    result = await _rerank(_config(legacy, kv), ["alpha", "gamma", "beta"], top_n=2)

    assert legacy.calls == [
        ("what is alpha?", ["gamma", "beta"], None),
        ("what is alpha?", ["alpha", "gamma", "beta"], 2),
    ]
    assert [doc["content"] for doc in result] == ["alpha", "gamma"]


@pytest.mark.asyncio
async def test_storage_failures_never_fail_the_rerank():
    reranker = _Reranker(_SCORES)

    unreadable = await _rerank(
        _config(reranker, _MemoryKV(fail_reads=True)), ["beta", "alpha"]
    )
    unwritable = await _rerank(
        _config(reranker, _MemoryKV(fail_writes=True)), ["beta", "alpha"]
    )

    assert _ranked(unreadable) == _ranked(unwritable) == [("alpha", 0.9), ("beta", 0.2)]
    assert len(reranker.calls) == 2


@pytest.mark.asyncio
async def test_an_unreadable_row_is_ignored_and_rewritten():
    reranker = _Reranker(_SCORES)
    kv = _MemoryKV()
    config = _config(reranker, kv)
    await _rerank(config, ["alpha"])
    [key] = kv.rows
    kv.rows[key] = {"return": "not json"}

    result = await _rerank(config, ["alpha"])

    assert len(reranker.calls) == 2
    assert _ranked(result) == [("alpha", 0.9)]
    assert json.loads(kv.rows[key]["return"])["scores"]


@pytest.mark.asyncio
async def test_non_finite_and_boolean_scores_in_a_row_are_not_reused():
    reranker = _Reranker(_SCORES)
    kv = _MemoryKV()
    config = _config(reranker, kv)
    await _rerank(config, ["alpha", "beta"])
    [key] = kv.rows
    scores = json.loads(kv.rows[key]["return"])["scores"]
    alpha_hash, beta_hash = list(scores)
    kv.rows[key]["return"] = json.dumps(
        {"scores": {alpha_hash: float("nan"), beta_hash: True}}
    )

    await _rerank(config, ["alpha", "beta"])

    assert reranker.calls[1] == ("what is alpha?", ["alpha", "beta"], None)


@pytest.mark.asyncio
async def test_a_row_keeps_at_most_the_newest_scores(monkeypatch):
    monkeypatch.setattr(
        "lightrag.utils.RERANK_CACHE_MAX_SCORES_PER_QUERY", 2, raising=True
    )
    reranker = _Reranker(_SCORES)
    kv = _MemoryKV()
    config = _config(reranker, kv)

    await _rerank(config, ["alpha", "beta"])
    await _rerank(config, ["gamma"])
    await _rerank(config, ["alpha"])

    # alpha was the oldest score and was dropped when gamma came in.
    assert reranker.calls[-1] == ("what is alpha?", ["alpha"], None)


async def _bound_rerank(
    query, documents, top_n=None, model=None, base_url=None, api_key=None
):
    return []


def test_the_default_identity_names_model_and_host_but_never_the_key():
    func = partial(
        partial(_bound_rerank, model="inner", api_key="secret"),
        model="rerank-v3.5",
        base_url="https://api.example.com/v2/rerank",
    )

    identity = default_rerank_cache_identity(func)

    assert identity == (
        f"{__name__}._bound_rerank|model=rerank-v3.5"
        "|base_url=https://api.example.com/v2/rerank"
    )
    assert "secret" not in identity
    assert default_rerank_cache_identity(_bound_rerank) == f"{__name__}._bound_rerank"
