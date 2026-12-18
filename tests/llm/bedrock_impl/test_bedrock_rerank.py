"""Offline Bedrock Agent Runtime reranking through the real SDK serializer."""

from contextlib import asynccontextmanager
from functools import partial
from unittest.mock import AsyncMock, MagicMock

import pytest

from lightrag.llm import bedrock
from aiobotocore.stub import AioStubber
from lightrag.utils import apply_rerank_if_enabled, bind_rerank_timeout

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]
MODEL = "arn:aws:bedrock:us-west-2::foundation-model/amazon.rerank-v1:0"


async def test_rank_pages_with_sdk(monkeypatch):
    session = bedrock.aioboto3.Session()
    expected = {
        "queries": [{"type": "TEXT", "textQuery": {"text": "which?"}}],
        "sources": [
            {
                "type": "INLINE",
                "inlineDocumentSource": {
                    "type": "TEXT",
                    "textDocument": {"text": text},
                },
            }
            for text in ["same", "other", "same"]
        ],
        "rerankingConfiguration": {
            "type": "BEDROCK_RERANKING_MODEL",
            "bedrockRerankingConfiguration": {
                "modelConfiguration": {"modelArn": MODEL},
                "numberOfResults": 2,
            },
        },
    }

    @asynccontextmanager
    async def client(service, **kwargs):
        assert service == "bedrock-agent-runtime"
        assert kwargs["region_name"] == "us-west-2"
        assert kwargs["config"].read_timeout == 17
        async with session.client(service, **kwargs) as runtime:
            with AioStubber(runtime) as stub:
                stub.add_response(
                    "rerank",
                    {
                        "results": [{"index": 0, "relevanceScore": 0.22}],
                        "nextToken": "next",
                    },
                    expected,
                )
                stub.add_response(
                    "rerank",
                    {"results": [{"index": 2, "relevanceScore": 0.91}]},
                    {**expected, "nextToken": "next"},
                )
                yield runtime
                stub.assert_no_pending_responses()

    monkeypatch.setattr(bedrock.aioboto3, "Session", lambda: MagicMock(client=client))
    rank = bind_rerank_timeout(
        partial(
            bedrock.bedrock_rerank,
            model=MODEL,
            aws_access_key_id="test",
            aws_secret_access_key="test-secret",
        ),
        17,
    )
    docs = [
        {"content": "same", "chunk_id": "a"},
        {"content": "other"},
        {"content": "same", "chunk_id": "b"},
    ]
    ranked = await apply_rerank_if_enabled(
        "which?", docs, {"rerank_model_func": rank}, top_n=2
    )
    assert ranked == [
        {**docs[2], "rerank_score": 0.91},
        {**docs[0], "rerank_score": 0.22},
    ]


@pytest.fixture
def runtime(monkeypatch):
    session = MagicMock()
    monkeypatch.setattr(bedrock.aioboto3, "Session", session)
    return session.return_value.client.return_value


@pytest.mark.parametrize(
    "last_page,reason",
    [
        ({"results": []}, "Expected 3"),
        ({"results": [{"index": 2, "relevanceScore": 0.3}]}, "Duplicate"),
        ({"results": [{"index": 3, "relevanceScore": 0.3}]}, "out of range"),
        ({"results": [{"index": 1, "relevanceScore": float("nan")}]}, "non-finite"),
        (
            {"results": [{"index": 1, "relevanceScore": 0.3}], "nextToken": "again"},
            "no progress",
        ),
    ],
)
async def test_bad_page_rejects_whole_ranking(runtime, last_page, reason):
    rerank = AsyncMock(
        side_effect=[
            {"results": [{"index": 2, "relevanceScore": 0.9}], "nextToken": "again"},
            last_page,
        ]
    )
    runtime.__aenter__.return_value.rerank = rerank
    with pytest.raises(bedrock.BedrockError, match=reason):
        await bedrock.bedrock_rerank("q", ["a", "b", "c"], top_n=8, model=MODEL)
    assert (
        rerank.await_args.kwargs["rerankingConfiguration"][
            "bedrockRerankingConfiguration"
        ]["numberOfResults"]
        == 3
    )
    runtime.__aexit__.assert_awaited_once()


async def test_page_failure_preserves_unscored_candidates(runtime):
    rerank = AsyncMock(
        side_effect=[
            {"results": [{"index": 1, "relevanceScore": 0.7}], "nextToken": "next"},
            TimeoutError(),
        ]
    )
    runtime.__aenter__.return_value.rerank = rerank
    docs = [{"content": "a"}, {"content": "b"}]
    result = await apply_rerank_if_enabled(
        "q", docs, {"rerank_model_func": partial(bedrock.bedrock_rerank, model=MODEL)}
    )
    assert rerank.await_count == 2
    assert result == [{"content": "a"}, {"content": "b"}]
    runtime.__aexit__.assert_awaited_once()


@pytest.mark.parametrize(
    "count,limit,reason",
    [(0, None, None), (1, 0, None), (1, -1, "top_n"), (1001, 1, "1000")],
)
async def test_no_request(runtime, count, limit, reason):
    call = bedrock.bedrock_rerank("q", ["x"] * count, top_n=limit, model=MODEL)
    if reason:
        with pytest.raises(ValueError, match=reason):
            await call
    else:
        assert await call == []
    runtime.__aenter__.assert_not_awaited()
