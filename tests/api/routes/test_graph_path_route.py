"""GET /graph/path: parameter passing and error-to-status mapping."""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_graph_routes = importlib.import_module("lightrag.api.routers.graph_routes")
sys.argv = _original_argv

from lightrag.graph_path import EntityNotFoundError  # noqa: E402

pytestmark = pytest.mark.offline

_API_KEY = "test-key"
_HEADERS = {"X-API-Key": _API_KEY}


def _client(aget_entity_path: AsyncMock) -> TestClient:
    rag = SimpleNamespace(workspace="", aget_entity_path=aget_entity_path)
    app = FastAPI()
    app.include_router(_graph_routes.create_graph_routes(rag, api_key=_API_KEY))
    return TestClient(app, raise_server_exceptions=False)


def test_passes_limits_and_returns_result():
    payload = {"status": "found", "path": ["A", "B"], "hops": 1}
    mock = AsyncMock(return_value=payload)
    resp = _client(mock).get(
        "/graph/path",
        params={"source": "A", "target": "B", "max_depth": 6, "max_visited": 77},
        headers=_HEADERS,
    )
    assert resp.status_code == 200 and resp.json() == payload
    mock.assert_awaited_once_with("A", "B", max_depth=6, max_visited=77)


@pytest.mark.parametrize(
    "error,status",
    [
        (EntityNotFoundError("target entity 'C' does not exist"), 404),
        (ValueError("max_depth must be between 1 and 10"), 400),
        (RuntimeError("backend down"), 500),
    ],
)
def test_maps_errors_to_status(error, status):
    resp = _client(AsyncMock(side_effect=error)).get(
        "/graph/path", params={"source": "A", "target": "C"}, headers=_HEADERS
    )
    assert resp.status_code == status
    if status != 500:
        assert resp.json()["detail"] == str(error)


@pytest.mark.parametrize("params", [{"max_depth": 11}, {"max_visited": 1}])
def test_rejects_out_of_range_query_limits(params):
    mock = AsyncMock()
    resp = _client(mock).get(
        "/graph/path", params={"source": "A", "target": "B", **params}, headers=_HEADERS
    )
    assert resp.status_code == 422
    mock.assert_not_awaited()
