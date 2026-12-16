"""Splitting a large rerank into several provider requests.

Providers cap the documents one rerank request may carry (Cohere and Voyage
AI: 1000). ``max_documents_per_request`` splits a larger input into
consecutive batches, maps each batch's indices back to the input, merges the
results by score and applies the result limit to the merged list.
"""

import asyncio
from unittest.mock import AsyncMock, Mock, patch

import aiohttp
import pytest
from tenacity import wait_none

from lightrag import rerank as module
from lightrag.rerank import (
    MAX_CONCURRENT_RERANK_BATCHES,
    cohere_rerank,
    generic_rerank_api,
    split_rerank_batches,
    voyage_rerank,
)

pytestmark = pytest.mark.offline

_URL = "http://rerank.test/v1/rerank"


def _score(document: str) -> float:
    """A deterministic score per document, independent of its batch."""
    return (hash(document) % 1000) / 1000


class _FakeProvider:
    """Score every document on its own and answer like the provider would.

    ``results_key`` is ``results`` (Cohere/Jina) or ``data`` (Voyage AI);
    ``limit_key`` is the field the provider reads its result limit from.
    ``fail_first`` lists batch starts whose first attempt answers 503.
    """

    def __init__(self, results_key="results", limit_key="top_n", fail_first=()):
        self.results_key = results_key
        self.limit_key = limit_key
        self.payloads: list[dict] = []
        self.fail_first = set(fail_first)
        self.in_flight = 0
        self.max_in_flight = 0

    def session(self, *args, **kwargs):
        provider = self
        session = Mock()

        def post(url, headers=None, json=None):
            provider.payloads.append(json)
            response = Mock()
            response.request_info = None
            response.history = ()
            response.headers = {}
            first_doc = json["documents"][0]
            if first_doc in provider.fail_first:
                provider.fail_first.discard(first_doc)
                response.status = 503
                response.text = AsyncMock(return_value="overloaded")
            else:
                response.status = 200
                ranked = sorted(
                    (
                        {"index": i, "relevance_score": _score(doc)}
                        for i, doc in enumerate(json["documents"])
                    ),
                    key=lambda r: r["relevance_score"],
                    reverse=True,
                )
                limit = json.get(provider.limit_key)
                if limit is not None:
                    ranked = ranked[:limit]
                response.json = AsyncMock(return_value={provider.results_key: ranked})

            async def enter():
                provider.in_flight += 1
                provider.max_in_flight = max(provider.max_in_flight, provider.in_flight)
                await asyncio.sleep(0.01)
                return response

            async def exit_(*exc):
                provider.in_flight -= 1

            response.__aenter__ = AsyncMock(side_effect=enter)
            response.__aexit__ = AsyncMock(side_effect=exit_)
            return response

        session.post = Mock(side_effect=post)
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=None)
        return session


def _docs(n: int) -> list[str]:
    return [f"document number {i}" for i in range(n)]


def _expected(documents: list[str], limit=None) -> list[dict]:
    ranked = sorted(
        (
            {"index": i, "relevance_score": _score(doc)}
            for i, doc in enumerate(documents)
        ),
        key=lambda r: r["relevance_score"],
        reverse=True,
    )
    return ranked if limit is None else ranked[:limit]


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch):
    monkeypatch.setattr(module._post_rerank_request.retry, "wait", wait_none())


# --------------------------------------------------------------------------
# split_rerank_batches
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("count", "size", "expected"),
    [
        (0, 10, []),
        (5, None, [(0, 5)]),
        (5, 0, [(0, 5)]),
        (5, -1, [(0, 5)]),
        (5, 5, [(0, 5)]),
        (5, 10, [(0, 5)]),
        (5, 2, [(0, 2), (2, 4), (4, 5)]),
        (2500, 1000, [(0, 1000), (1000, 2000), (2000, 2500)]),
    ],
)
def test_split_rerank_batches(count, size, expected):
    assert split_rerank_batches(count, size) == expected


# --------------------------------------------------------------------------
# generic_rerank_api batching
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_limit_sends_one_request():
    provider = _FakeProvider()
    documents = _docs(30)
    with patch("lightrag.rerank.aiohttp.ClientSession", provider.session):
        results = await generic_rerank_api(
            query="q", documents=documents, model="m", base_url=_URL, api_key="k"
        )
    assert len(provider.payloads) == 1
    assert results == _expected(documents)


@pytest.mark.asyncio
async def test_split_request_matches_one_large_request():
    provider = _FakeProvider()
    documents = _docs(25)
    with patch("lightrag.rerank.aiohttp.ClientSession", provider.session):
        results = await generic_rerank_api(
            query="q",
            documents=documents,
            model="m",
            base_url=_URL,
            api_key="k",
            max_documents_per_request=10,
        )

    assert [p["documents"] for p in provider.payloads] == [
        documents[0:10],
        documents[10:20],
        documents[20:25],
    ]
    # Indices refer to the input, not to a batch, and the merge is by score.
    assert results == _expected(documents)


@pytest.mark.asyncio
async def test_top_n_is_sent_per_batch_and_applied_to_the_merge():
    provider = _FakeProvider()
    documents = _docs(25)
    with patch("lightrag.rerank.aiohttp.ClientSession", provider.session):
        results = await generic_rerank_api(
            query="q",
            documents=documents,
            model="m",
            base_url=_URL,
            api_key="k",
            top_n=4,
            max_documents_per_request=10,
        )

    assert all(p["top_n"] == 4 for p in provider.payloads)
    assert results == _expected(documents, limit=4)


@pytest.mark.asyncio
async def test_extra_body_top_n_limits_the_merge():
    """extra_body wins over top_n in each request, so it limits the merge too."""
    provider = _FakeProvider()
    documents = _docs(25)
    with patch("lightrag.rerank.aiohttp.ClientSession", provider.session):
        results = await generic_rerank_api(
            query="q",
            documents=documents,
            model="m",
            base_url=_URL,
            api_key="k",
            top_n=10,
            extra_body={"top_n": 3},
            max_documents_per_request=10,
        )

    assert all(p["top_n"] == 3 for p in provider.payloads)
    assert results == _expected(documents, limit=3)


@pytest.mark.asyncio
async def test_batches_in_flight_are_bounded():
    provider = _FakeProvider()
    documents = _docs(40)
    with patch("lightrag.rerank.aiohttp.ClientSession", provider.session):
        await generic_rerank_api(
            query="q",
            documents=documents,
            model="m",
            base_url=_URL,
            api_key="k",
            max_documents_per_request=2,
        )

    assert len(provider.payloads) == 20
    assert 1 < provider.max_in_flight <= MAX_CONCURRENT_RERANK_BATCHES


@pytest.mark.asyncio
async def test_a_failed_batch_is_retried_alone():
    documents = _docs(30)
    provider = _FakeProvider(fail_first={documents[10]})
    with patch("lightrag.rerank.aiohttp.ClientSession", provider.session):
        results = await generic_rerank_api(
            query="q",
            documents=documents,
            model="m",
            base_url=_URL,
            api_key="k",
            max_documents_per_request=10,
        )

    first_docs = [p["documents"][0] for p in provider.payloads]
    # Three batches plus one retry of the batch that failed.
    assert len(first_docs) == 4
    assert first_docs.count(documents[10]) == 2
    assert first_docs.count(documents[0]) == 1
    assert first_docs.count(documents[20]) == 1
    assert results == _expected(documents)


@pytest.mark.asyncio
async def test_a_permanent_batch_error_is_raised():
    documents = _docs(20)

    def session(*args, **kwargs):
        s = _FakeProvider().session()
        original_post = s.post.side_effect

        def post(url, headers=None, json=None):
            response = original_post(url, headers=headers, json=json)
            if json["documents"][0] == documents[10]:
                response.status = 400
                response.text = AsyncMock(return_value="too many documents")
            return response

        s.post = Mock(side_effect=post)
        return s

    with patch("lightrag.rerank.aiohttp.ClientSession", session):
        with pytest.raises(aiohttp.ClientResponseError) as excinfo:
            await generic_rerank_api(
                query="q",
                documents=documents,
                model="m",
                base_url=_URL,
                api_key="k",
                max_documents_per_request=10,
            )
    assert excinfo.value.status == 400


@pytest.mark.asyncio
async def test_chunks_are_batched_then_aggregated_per_document():
    """Chunking can multiply the documents; batching applies to the chunks."""
    provider = _FakeProvider()
    long_doc = " ".join(f"word{i}" for i in range(400))
    documents = [long_doc, "short one", long_doc + " tail", "short two"]
    with patch("lightrag.rerank.aiohttp.ClientSession", provider.session):
        results = await cohere_rerank(
            query="q",
            documents=documents,
            api_key="k",
            base_url=_URL,
            top_n=3,
            enable_chunking=True,
            max_tokens_per_doc=100,
            max_documents_per_request=3,
        )

    chunk_count = sum(len(p["documents"]) for p in provider.payloads)
    assert chunk_count > len(documents)
    assert all(len(p["documents"]) <= 3 for p in provider.payloads)
    # top_n limits documents after aggregation, never chunks in a request.
    assert all("top_n" not in p for p in provider.payloads)
    assert len(results) == 3
    assert len({r["index"] for r in results}) == 3
    assert all(0 <= r["index"] < len(documents) for r in results)
    scores = [r["relevance_score"] for r in results]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.asyncio
async def test_voyage_splits_at_its_document_limit_by_default():
    provider = _FakeProvider(results_key="data", limit_key="top_k")
    documents = _docs(2500)
    with patch("lightrag.rerank.aiohttp.ClientSession", provider.session):
        results = await voyage_rerank(
            query="q", documents=documents, api_key="k", top_n=5
        )

    assert sorted(len(p["documents"]) for p in provider.payloads) == [500, 1000, 1000]
    assert all(p["top_k"] == 5 and "top_n" not in p for p in provider.payloads)
    assert results == _expected(documents, limit=5)


@pytest.mark.asyncio
async def test_unsupported_request_format_is_rejected():
    with pytest.raises(ValueError, match="request format"):
        await generic_rerank_api(
            query="q",
            documents=["a"],
            model="m",
            base_url=_URL,
            api_key="k",
            request_format="bogus",
        )
