"""``entity_types`` on /query, /query/stream and /query/data: refused with 422
before the core is called when the mode cannot apply it, and otherwise handed
to the core as given.

New file: the closest existing test, test_query_chunk_order.py, covers one
route's response shape. These cases cover request validation on all three
routes, which no route test parametrizes over."""

import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]

_ROUTES = ["/query", "/query/stream", "/query/data"]


def _app(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["lightrag-server"])
    from lightrag.api.routers.query_routes import create_query_routes

    monkeypatch.setattr("lightrag.api.utils_api.auth_configured", False)
    rag = SimpleNamespace(
        aquery_llm=AsyncMock(
            return_value={"llm_response": {"content": "answer"}, "data": {}}
        ),
        aquery_data=AsyncMock(
            return_value={
                "status": "success",
                "message": "ok",
                "data": {},
                "metadata": {},
            }
        ),
    )
    app = FastAPI()
    app.include_router(create_query_routes(rag))
    return app, rag


async def _post(app, route, body):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://lightrag.test"
    ) as client:
        return await client.post(route, json={"stream": False, **body})


@pytest.mark.parametrize("route", _ROUTES)
@pytest.mark.parametrize(
    "body, message",
    [
        pytest.param(
            {"mode": "naive", "entity_types": ["person"]}, "'naive'", id="naive"
        ),
        pytest.param(
            {"mode": "bypass", "entity_types": ["person"]}, "'bypass'", id="bypass"
        ),
        pytest.param(
            {"mode": "mix", "entity_types": [" "]}, "entity_types is empty", id="blank"
        ),
    ],
)
async def test_unusable_entity_types_are_refused_before_the_core(
    monkeypatch, route, body, message
):
    app, rag = _app(monkeypatch)

    response = await _post(app, route, {"query": "Who works where?", **body})

    assert response.status_code == 422
    assert message in response.text
    rag.aquery_llm.assert_not_awaited()
    rag.aquery_data.assert_not_awaited()


@pytest.mark.parametrize("route", _ROUTES)
async def test_entity_types_reach_the_core_as_given(monkeypatch, route):
    app, rag = _app(monkeypatch)

    response = await _post(
        app,
        route,
        {
            "query": "Who works where?",
            "mode": "hybrid",
            "entity_types": ["Person", "organization"],
        },
    )

    assert response.status_code == 200, response.text
    core = rag.aquery_data if route == "/query/data" else rag.aquery_llm
    core.assert_awaited_once()
    param = core.await_args.kwargs.get("param") or core.await_args.args[1]
    # The core folds them; the route does not, so the cache key is shared
    # with a direct QueryParam call.
    assert param.entity_types == ["Person", "organization"]
