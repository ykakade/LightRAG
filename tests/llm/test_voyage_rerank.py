"""Request and response format of lightrag.rerank.voyage_rerank.

Voyage AI's rerank API is flat like Cohere's, but it names the result limit
``top_k`` (not ``top_n``) and returns its results under ``data`` (not
``results``). Sending ``top_n`` is rejected by the API, and reading
``results`` would find nothing, so the query would silently fall back to the
unranked chunk order.
"""

from unittest.mock import patch

import pytest

from lightrag.rerank import VOYAGE_RERANK_MAX_DOCUMENTS, voyage_rerank
from tests._rerank_session import mock_rerank_session

pytestmark = pytest.mark.offline

_VOYAGE_RESPONSE = {
    "object": "list",
    "data": [
        {"relevance_score": 0.91, "index": 1},
        {"relevance_score": 0.12, "index": 0},
    ],
    "model": "rerank-2.5",
    "usage": {"total_tokens": 42},
}


@pytest.mark.asyncio
async def test_payload_is_flat_and_sends_top_k():
    session, captured = mock_rerank_session(_VOYAGE_RESPONSE)

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        await voyage_rerank(
            query="capital of France",
            documents=["Tokyo is a city.", "Paris is the capital."],
            top_n=1,
            api_key="voyage-key",
        )

    payload = captured["kwargs"]["json"]
    assert payload == {
        "model": "rerank-2.5",
        "query": "capital of France",
        "documents": ["Tokyo is a city.", "Paris is the capital."],
        "top_k": 1,
    }
    assert captured["args"][0] == "https://api.voyageai.com/v1/rerank"
    assert captured["kwargs"]["headers"]["Authorization"] == "Bearer voyage-key"


@pytest.mark.asyncio
async def test_no_limit_omits_top_k():
    session, captured = mock_rerank_session(_VOYAGE_RESPONSE)

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        await voyage_rerank(query="q", documents=["a", "b"], api_key="k")

    payload = captured["kwargs"]["json"]
    assert "top_k" not in payload
    assert "top_n" not in payload
    assert "return_documents" not in payload


@pytest.mark.asyncio
async def test_extra_body_fields_are_sent_at_top_level():
    session, captured = mock_rerank_session(_VOYAGE_RESPONSE)

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        await voyage_rerank(
            query="q",
            documents=["a", "b"],
            api_key="k",
            model="rerank-2.5-lite",
            extra_body={"truncation": False},
        )

    payload = captured["kwargs"]["json"]
    assert payload["model"] == "rerank-2.5-lite"
    assert payload["truncation"] is False


@pytest.mark.asyncio
async def test_results_are_read_from_data():
    session, _ = mock_rerank_session(_VOYAGE_RESPONSE)

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        results = await voyage_rerank(query="q", documents=["a", "b"], api_key="k")

    assert results == [
        {"index": 1, "relevance_score": 0.91},
        {"index": 0, "relevance_score": 0.12},
    ]


@pytest.mark.asyncio
async def test_malformed_data_returns_empty_list():
    session, _ = mock_rerank_session({"data": "not-a-list"})

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        results = await voyage_rerank(query="q", documents=["a"], api_key="k")

    assert results == []


@pytest.mark.asyncio
async def test_standard_results_key_is_not_read():
    """A Cohere-shaped body is not a Voyage AI response."""
    session, _ = mock_rerank_session({"results": [{"index": 0, "relevance_score": 1}]})

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        results = await voyage_rerank(query="q", documents=["a"], api_key="k")

    assert results == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("env", "expected"),
    [
        (
            {
                "VOYAGE_API_KEY": "v1",
                "VOYAGEAI_API_KEY": "v2",
                "RERANK_BINDING_API_KEY": "r",
            },
            "v1",
        ),
        ({"VOYAGEAI_API_KEY": "v2", "RERANK_BINDING_API_KEY": "r"}, "v2"),
        ({"RERANK_BINDING_API_KEY": "r"}, "r"),
    ],
)
async def test_api_key_falls_back_to_environment(monkeypatch, env, expected):
    for name in ("VOYAGE_API_KEY", "VOYAGEAI_API_KEY", "RERANK_BINDING_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    session, captured = mock_rerank_session(_VOYAGE_RESPONSE)

    with patch("lightrag.rerank.aiohttp.ClientSession", return_value=session):
        await voyage_rerank(query="q", documents=["a", "b"])

    assert captured["kwargs"]["headers"]["Authorization"] == f"Bearer {expected}"


def test_default_batch_size_is_the_voyage_document_limit():
    import inspect

    default = (
        inspect.signature(voyage_rerank).parameters["max_documents_per_request"].default
    )
    assert default == VOYAGE_RERANK_MAX_DOCUMENTS == 1000
