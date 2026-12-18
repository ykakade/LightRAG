"""Tests for lightrag.rerank.tei_rerank (Hugging Face Text Embeddings Inference).

TEI's ``/rerank`` route differs from the Cohere shape ``generic_rerank_api``
speaks: the request carries ``texts`` (not ``documents``) and no ``top_n``, a
request with more texts than ``--max-client-batch-size`` is refused with HTTP
413, and the response is a bare JSON list of ``{"index", "score"}``. The
binding must split candidates into batches, offset each batch's indices back
to the caller's list, and merge the scores before applying ``top_n``.
"""

from unittest.mock import AsyncMock, Mock, patch

import aiohttp
import pytest

from lightrag.rerank import tei_rerank

pytestmark = pytest.mark.offline


def _response(status: int, body, text: str = ""):
    response = Mock()
    response.status = status
    response.json = AsyncMock(return_value=body)
    response.text = AsyncMock(return_value=text)
    response.request_info = None
    response.history = None
    response.headers = {"content-type": "application/json"}
    response.__aenter__ = AsyncMock(return_value=response)
    response.__aexit__ = AsyncMock(return_value=None)
    return response


def _tei_session(score_batch):
    """A session whose ``post`` answers each batch with ``score_batch(texts)``.

    ``score_batch`` returns ``(status, body)``. Every ``post`` call's
    ``(url, kwargs)`` is appended to the returned list.
    """
    posts: list[tuple[str, dict]] = []

    def post(url, **kwargs):
        posts.append((url, kwargs))
        status, body = score_batch(kwargs["json"]["texts"])
        return _response(status, body, text=str(body))

    session = Mock()
    session.post = Mock(side_effect=post)
    session.__aenter__ = AsyncMock(return_value=session)
    session.__aexit__ = AsyncMock(return_value=None)
    return session, posts


# Score each text by the number after "doc-", so the global order is known
# independently of how the documents are batched.
def _score_by_name(texts):
    scored = [
        {"index": i, "score": int(t.split("-")[1]) / 10} for i, t in enumerate(texts)
    ]
    # TEI answers sorted by score, not in input order.
    return 200, sorted(scored, key=lambda r: r["score"], reverse=True)


@pytest.mark.asyncio
async def test_batches_requests_and_merges_scores_across_batches():
    documents = ["doc-3", "doc-1", "doc-9", "doc-2", "doc-7"]
    session, posts = _tei_session(_score_by_name)

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        results = await tei_rerank(
            query="q",
            documents=documents,
            top_n=3,
            api_key="tei-key",
            base_url="http://tei:80/rerank",
            batch_size=2,
            extra_body={"truncation_direction": "Left", "texts": ["ignored"]},
        )

    # 5 documents in batches of 2 -> 3 requests covering every document once.
    assert [p[1]["json"]["texts"] for p in posts] == [
        ["doc-3", "doc-1"],
        ["doc-9", "doc-2"],
        ["doc-7"],
    ]
    url, kwargs = posts[0]
    assert url == "http://tei:80/rerank"
    assert kwargs["headers"]["Authorization"] == "Bearer tei-key"
    payload = kwargs["json"]
    assert payload["query"] == "q"
    assert payload["truncate"] is True
    assert payload["raw_scores"] is False
    assert payload["truncation_direction"] == "Left"
    # Cohere fields TEI does not take are never sent.
    assert not {"documents", "model", "top_n"} & payload.keys()

    # Indices refer to the caller's list, and top_n is applied after the merge:
    # the best document sits in the second batch, the third best in the last.
    assert results == [
        {"index": 2, "relevance_score": 0.9},
        {"index": 4, "relevance_score": 0.7},
        {"index": 0, "relevance_score": 0.3},
    ]


@pytest.mark.asyncio
async def test_malformed_entries_are_dropped_and_duplicates_keep_best_score():
    bodies = {
        "a": (
            # Batch 0 (indices 0-1): one index three times (neither first nor
            # last is best), an index valid only globally (2 is out of this batch),
            # a boolean score and a non-object.
            [
                {"index": 1, "score": 0.2},
                {"index": 1, "score": 0.6},
                {"index": 1, "score": 0.4},
                {"index": 2, "score": 0.99},
                {"index": 0, "score": True},
                "junk",
            ]
        ),
        # Batch 1 (index 2): not a list at all.
        "c": {"error": "unexpected"},
    }
    session, _ = _tei_session(lambda texts: (200, bodies[texts[0]]))

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        results = await tei_rerank(
            query="q", documents=["a", "b", "c"], api_key="k", batch_size=2
        )

    assert results == [{"index": 1, "relevance_score": 0.6}]


@pytest.mark.asyncio
async def test_payload_too_large_raises_with_tei_message_without_retry():
    error = '{"error":"batch size 40 > maximum allowed batch size 32","error_type":"Validation"}'
    session, posts = _tei_session(lambda texts: (413, error))

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        with pytest.raises(aiohttp.ClientResponseError) as excinfo:
            await tei_rerank(query="q", documents=["a"], api_key="k")

    assert excinfo.value.status == 413
    assert "maximum allowed batch size 32" in excinfo.value.message
    # 413 is not transient: one attempt only.
    assert len(posts) == 1


@pytest.mark.asyncio
async def test_defaults_target_local_tei_without_auth(monkeypatch):
    monkeypatch.delenv("TEI_API_KEY", raising=False)
    monkeypatch.delenv("RERANK_BINDING_API_KEY", raising=False)
    session, posts = _tei_session(_score_by_name)

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        await tei_rerank(query="q", documents=[f"doc-{i}" for i in range(33)])

    assert posts[0][0] == "http://localhost:8080/rerank"
    assert "Authorization" not in posts[0][1]["headers"]
    # The default batch size matches TEI's default --max-client-batch-size.
    assert [len(p[1]["json"]["texts"]) for p in posts] == [32, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"batch_size": 0}, "batch_size must be a positive integer"),
        ({"batch_size": 2.5}, "batch_size must be a positive integer"),
        ({"top_n": -1}, "top_n must be non-negative"),
        ({"base_url": ""}, "Base URL is required"),
    ],
)
async def test_invalid_arguments_fail_before_any_request(kwargs, message):
    session, posts = _tei_session(_score_by_name)

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        with pytest.raises(ValueError, match=message):
            await tei_rerank(query="q", documents=["doc-1"], api_key="k", **kwargs)

    assert posts == []
