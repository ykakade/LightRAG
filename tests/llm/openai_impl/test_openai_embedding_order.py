"""OpenAI-compatible embedding indices identify input positions."""

import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from openai import APIStatusError
from tenacity import wait_none

from lightrag.embedding_usage import EmbeddingUsageMonitor
from lightrag.llm.openai import _embed_request, openai_embed

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


def _row(index, value):
    row = {"object": "embedding", "embedding": [value]}
    if index is not None:
        row["index"] = index
    return row


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param([_row(1, 1.0), _row(0, 0.0)], [[0.0], [1.0]], id="shuffled"),
        # Endpoints that send no index at all keep their response order.
        pytest.param(
            [_row(None, 1.0), _row(None, 0.0)], [[1.0], [0.0]], id="unindexed"
        ),
        pytest.param([_row(None, 1.0)], None, id="short-unindexed"),
        pytest.param([_row(0, 0.0), _row(0, 1.0)], None, id="duplicate"),
        pytest.param([_row(1, 1.0), _row(None, 0.0)], None, id="partial"),
        # True == 1, so only the type check rejects a boolean index.
        pytest.param([_row(True, 1.0), _row(0, 0.0)], None, id="non-int"),
    ],
)
async def test_openai_embedding_input_order(rows, expected):
    def respond(request):
        assert json.loads(request.content)["input"] == ["first", "second"]
        return httpx.Response(
            200,
            json={
                "object": "list",
                "model": "test-embedding",
                "data": rows,
                "usage": {"prompt_tokens": 7, "total_tokens": 9},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        call = openai_embed.func(
            ["first", "second"],
            api_key="test-key",
            base_url="https://example.invalid/v1",
            client_configs={"http_client": client},
        )
        with EmbeddingUsageMonitor(limit=100).collecting() as usage:
            if expected is None:
                with pytest.raises(
                    ValueError,
                    match="invalid embedding indices|invalid embedding count",
                ):
                    await call
            else:
                np.testing.assert_array_equal(await call, expected)
                # The provider's input-token count reaches the counter check.
                assert usage.prompt_tokens == 7


async def test_split_embedding_retries_only_the_failed_part(monkeypatch):
    """Each accepted part has its own indices, usage and retry scope."""
    monkeypatch.setattr(_embed_request.retry, "wait", wait_none())
    tracked = []
    calls = []

    def respond(request):
        batch = json.loads(request.content)["input"]
        calls.append(batch)
        if len(batch) > 2:
            return httpx.Response(413, text="payload too large")
        if batch == ["doc:3"] and calls.count(batch) == 1:
            return httpx.Response(503, text="try again")
        return httpx.Response(
            200,
            json={
                "object": "list",
                "model": "test-embedding",
                "data": [
                    _row(i, float(batch[i][-1])) for i in reversed(range(len(batch)))
                ],
                "usage": {
                    "prompt_tokens": len(batch) + 1,
                    "total_tokens": len(batch) + 2,
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with EmbeddingUsageMonitor(limit=100).collecting() as usage:
            result = await openai_embed.func(
                ["1", "2", "3", "4", "5"],
                document_prefix="doc:",
                token_tracker=SimpleNamespace(add_usage=tracked.append),
                api_key="test-key",
                client_configs={"http_client": client, "max_retries": 0},
            )
        assert not client.is_closed
    np.testing.assert_array_equal(result, [[1], [2], [3], [4], [5]])
    assert usage.prompt_tokens == 8
    assert [entry["total_tokens"] for entry in tracked] == [4, 3, 4]
    assert calls == [
        ["doc:1", "doc:2", "doc:3", "doc:4", "doc:5"],
        ["doc:1", "doc:2"],
        ["doc:3", "doc:4", "doc:5"],
        ["doc:3"],
        ["doc:3"],
        ["doc:4", "doc:5"],
    ]


async def test_split_embedding_stops_at_oversized_text():
    """Unlike the successful split, a singleton 413 must abort before its sibling."""
    calls = []

    def reject(request):
        calls.append(json.loads(request.content)["input"])
        return httpx.Response(413, text="payload too large")

    async with httpx.AsyncClient(transport=httpx.MockTransport(reject)) as client:
        with pytest.raises(APIStatusError) as error:
            await openai_embed.func(
                ["large", "small"],
                api_key="test-key",
                client_configs={"http_client": client},
            )
    assert error.value.status_code == 413
    assert calls == [["large", "small"], ["large"]]
