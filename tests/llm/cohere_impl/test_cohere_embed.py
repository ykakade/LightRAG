"""Offline tests for lightrag.llm.cohere (Cohere v2 /embed over aiohttp).

Requests go to a loopback aiohttp stub that records each JSON body, so the
real request building, batching, retry and response parsing all run.
"""

from __future__ import annotations

import contextlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from tenacity import wait_none

from lightrag.embedding_usage import EmbeddingUsageMonitor
from lightrag.llm import cohere as cohere_mod
from lightrag.llm.cohere import cohere_embed, cohere_embed_url

pytestmark = pytest.mark.offline


@contextlib.asynccontextmanager
async def _cohere_stub(statuses: list[int] | None = None, drop_last: bool = False):
    """Answer /v2/embed; the Nth request gets ``statuses[N]`` (default 200).

    Each successful row is ``[global index of the text, len(batch)]``, read
    from the text itself (``"t<index>"``), so the caller can check order.
    """
    bodies: list[dict] = []
    statuses = list(statuses or [])

    async def answer(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        bodies.append(
            {"path": request.path, "auth": request.headers.get("Authorization"), **body}
        )
        status = statuses.pop(0) if statuses else 200
        if status != 200:
            return web.json_response({"message": f"stub error {status}"}, status=status)
        texts = body["texts"][:-1] if drop_last else body["texts"]
        rows = [[float(text[1:]), float(len(body["texts"]))] for text in texts]
        return web.json_response(
            {
                "id": "x",
                "embeddings": {"float": rows},
                "meta": {"billed_units": {"input_tokens": len(body["texts"])}},
            }
        )

    app = web.Application()
    app.router.add_post("/{tail:.*}", answer)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}", bodies
    finally:
        await runner.cleanup()


@pytest.fixture
def no_retry_wait(monkeypatch):
    monkeypatch.setattr(cohere_mod._post_embed.retry, "wait", wait_none())


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        (None, "https://api.cohere.com/v2/embed"),
        ("  ", "https://api.cohere.com/v2/embed"),
        ("https://gw.example/", "https://gw.example/v2/embed"),
        ("https://gw.example/v2", "https://gw.example/v2/embed"),
        ("https://gw.example/v2/embed/", "https://gw.example/v2/embed"),
    ],
    ids=["unset", "blank", "host", "v2-base", "full-url"],
)
def test_embed_url_resolution(base_url, expected):
    assert cohere_embed_url(base_url) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "input_type", "output_dimension"),
    [
        # Asymmetric mode: LightRAG's context picks the Cohere input_type.
        ({"context": "query", "embedding_dim": 512}, "search_query", 512),
        ({"context": "document"}, "search_document", None),
        # An explicit input_type beats the context.
        ({"context": "query", "input_type": "clustering"}, "clustering", None),
        # v3 models have a fixed dimension and reject output_dimension.
        (
            {"model": "embed-multilingual-light-v3.0", "embedding_dim": 384},
            "search_document",
            None,
        ),
    ],
    ids=["query-v4-dim", "document-default-dim", "explicit-input-type", "v3-no-dim"],
)
async def test_request_body(kwargs, input_type, output_dimension):
    async with _cohere_stub() as (url, bodies):
        out = await cohere_embed.func(["t0", "t1"], base_url=url, api_key="k", **kwargs)

    assert out.dtype == np.float32
    assert out[:, 0].tolist() == [0.0, 1.0]
    [body] = bodies
    assert body["path"] == "/v2/embed"
    assert body["auth"] == "Bearer k"
    assert body["model"] == kwargs.get("model", "embed-v4.0")
    assert body["input_type"] == input_type
    assert body["embedding_types"] == ["float"]
    # Over-long input must fail loudly, not be cut silently.
    assert body["truncate"] == "NONE"
    assert body.get("output_dimension") == output_dimension


@pytest.mark.asyncio
async def test_batches_of_96_keep_order_and_retry_only_the_failed_batch(no_retry_wait):
    texts = [f"t{i}" for i in range(200)]
    # Request 2 (the second batch) hits a 503 once; batch 1 must not be resent.
    async with _cohere_stub(statuses=[200, 503]) as (url, bodies):
        with EmbeddingUsageMonitor(limit=10_000).collecting() as reported:
            out = await cohere_embed.func(texts, base_url=url, api_key="k")

    assert [len(b["texts"]) for b in bodies] == [96, 96, 96, 8]
    assert bodies[1]["texts"] == bodies[2]["texts"] == texts[96:192]
    assert out.shape == (200, 2)
    assert out[:, 0].tolist() == list(range(200))
    # Billed units of every successful request are summed for the token check.
    assert reported.prompt_tokens == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("statuses", "raised"),
    [
        # A bad request or key cannot succeed later: one attempt.
        ([400], 400),
        ([401], 401),
        # Throttling and server errors are retried.
        ([429], None),
        ([503, 503, 503], 503),
    ],
    ids=["400-no-retry", "401-no-retry", "429-retried", "5xx-three-attempts"],
)
async def test_error_status_retry_policy(no_retry_wait, statuses, raised):
    async with _cohere_stub(statuses=statuses) as (url, bodies):
        if raised is None:
            out = await cohere_embed.func(["t0"], base_url=url, api_key="k")
            assert out.shape == (1, 2)
        else:
            with pytest.raises(
                aiohttp.ClientResponseError, match=f"stub error {raised}"
            ) as e:
                await cohere_embed.func(["t0"], base_url=url, api_key="k")
            assert e.value.status == raised

    expected_requests = len(statuses) + (1 if raised is None else 0)
    assert len(bodies) == expected_requests


@pytest.mark.asyncio
async def test_rejects_a_response_with_too_few_vectors():
    async with _cohere_stub(drop_last=True) as (url, _bodies):
        with pytest.raises(ValueError, match="returned 1 float embeddings for 2 texts"):
            await cohere_embed.func(["t0", "t1"], base_url=url, api_key="k")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("env", "expected_auth"),
    [
        ({"COHERE_API_KEY": "primary", "CO_API_KEY": "sdk"}, "Bearer primary"),
        ({"CO_API_KEY": "sdk"}, "Bearer sdk"),
        ({}, None),
    ],
    ids=["cohere-api-key", "co-api-key-fallback", "missing"],
)
async def test_api_key_resolution(monkeypatch, env, expected_auth):
    for name in ("COHERE_API_KEY", "CO_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    async with _cohere_stub() as (url, bodies):
        if expected_auth is None:
            with pytest.raises(ValueError, match="Cohere API key is required"):
                await cohere_embed.func(["t0"], base_url=url)
        else:
            await cohere_embed.func(["t0"], base_url=url)

    assert [b["auth"] for b in bodies] == ([expected_auth] if expected_auth else [])


@pytest.mark.asyncio
async def test_unknown_input_type_is_refused_before_any_request():
    async with _cohere_stub() as (url, bodies):
        with pytest.raises(ValueError, match="Unsupported Cohere input_type"):
            await cohere_embed.func(
                ["t0"], base_url=url, api_key="k", input_type="query"
            )
    assert bodies == []


@pytest.mark.asyncio
async def test_server_binding_forwards_host_key_model_dimension_and_context():
    """EMBEDDING_BINDING=cohere wiring in create_optimized_embedding_function."""
    with patch.object(sys, "argv", ["lightrag-server"]):
        from lightrag.api.lightrag_server import create_optimized_embedding_function

    args = SimpleNamespace(
        embedding_dim=2,
        embedding_token_limit=None,
        embedding_asymmetric=True,
        embedding_asymmetric_configured=True,
        embedding_query_prefix_configured=False,
        embedding_document_prefix_configured=False,
    )
    async with _cohere_stub() as (url, bodies):
        embedding_func = create_optimized_embedding_function(
            config_cache=MagicMock(),
            binding="cohere",
            model="embed-v4.0-gateway-alias",
            host=f"{url}/v2",
            api_key="server-key",
            args=args,
        )
        embedding_func.send_dimensions = True
        out = await embedding_func(["t7"], context="query")

    assert embedding_func.supports_asymmetric is True
    assert out.tolist() == [[7.0, 1.0]]
    [body] = bodies
    assert body["path"] == "/v2/embed"
    assert body["auth"] == "Bearer server-key"
    assert body["model"] == "embed-v4.0-gateway-alias"
    assert body["input_type"] == "search_query"
    assert body["output_dimension"] == 2
