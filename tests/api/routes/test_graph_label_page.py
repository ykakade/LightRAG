"""Exercise the authenticated route against a real in-memory graph."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import networkx as nx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightrag.exceptions import StorageCapabilityError
from lightrag.kg.networkx_impl import NetworkXStorage

pytestmark = pytest.mark.offline


@pytest.fixture
def graph_client(monkeypatch):
    monkeypatch.setattr("sys.argv", ["pytest"])
    from lightrag.api.routers.graph_routes import create_graph_routes

    graph = nx.Graph()
    storage = NetworkXStorage.__new__(NetworkXStorage)
    storage._get_graph = AsyncMock(return_value=graph)
    rag = SimpleNamespace(chunk_entity_relation_graph=storage)
    app = FastAPI()
    app.include_router(create_graph_routes(rag, api_key="test-key"))
    with TestClient(app) as client:
        yield client, graph, storage


def test_page_resumes_after_deleted_label(graph_client):
    client, graph, _ = graph_client
    path = "/graph/label/page"
    assert client.get(path).status_code in (401, 403)
    client.headers["X-API-Key"] = "test-key"
    assert client.get(path).json() == {"labels": [], "next_after": None}
    graph.add_nodes_from(["東京", "a", "A & B+", "A"])
    first = client.get(path, params={"limit": 2}).json()
    assert first == {"labels": ["A", "A & B+"], "next_after": "A & B+"}

    graph.remove_node(first["next_after"])
    graph.add_node("0")
    second = client.get(path, params={"limit": 2, "after": first["next_after"]})
    assert second.json() == {"labels": ["a", "東京"], "next_after": None}


def test_page_rejects_invalid_input_before_storage(graph_client):
    client, _, storage = graph_client
    client.headers["X-API-Key"] = "test-key"
    for params in ({"limit": 0}, {"limit": 1001}, {"after": "a\x00b"}):
        assert client.get("/graph/label/page", params=params).status_code == 422
    storage._get_graph.assert_not_awaited()


@pytest.mark.parametrize(
    "error,status", [(StorageCapabilityError, 501), (RuntimeError, 500)]
)
def test_page_does_not_mask_storage_errors_as_empty_pages(graph_client, error, status):
    client, _, storage = graph_client
    client.headers["X-API-Key"] = "test-key"
    storage._get_graph.side_effect = error("private details")
    response = client.get("/graph/label/page")
    assert response.status_code == status
    assert "private details" not in response.text
