"""Offline tests for the Ollama-compatible ``POST /api/show`` route."""

import functools
import importlib
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightrag.base import OllamaServerInfos


pytestmark = pytest.mark.offline

# Distinct from DEFAULT_MAX_TOTAL_TOKENS so a hard-coded value goes red.
MAX_TOTAL_TOKENS = 12345


class _FakeRag:
    def __init__(self, name: str, tag: str):
        self.ollama_server_infos = OllamaServerInfos(name=name, tag=tag)


def _client(monkeypatch, name="kb", tag="latest") -> TestClient:
    monkeypatch.setattr(sys, "argv", [sys.argv[0]])
    for module_name in [
        "lightrag.api.config",
        "lightrag.api.auth",
        "lightrag.api.utils_api",
        "lightrag.api.routers",
        "lightrag.api.routers.ollama_api",
    ]:
        sys.modules.pop(module_name, None)
    ollama_api = importlib.import_module("lightrag.api.routers.ollama_api")
    # The chat route builds QueryParam() from env-derived defaults; /show must
    # report that same budget rather than a constant of its own.
    monkeypatch.setattr(
        ollama_api,
        "QueryParam",
        functools.partial(ollama_api.QueryParam, max_total_tokens=MAX_TOTAL_TOKENS),
    )
    api = ollama_api.OllamaAPI(_FakeRag(name, tag), top_k=20, api_key=None)
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    return TestClient(app)


@pytest.mark.parametrize(
    "body",
    [{"model": "kb:latest"}, {"name": "kb:latest"}, {"model": "kb", "verbose": True}],
    ids=["model", "legacy-name", "untagged-means-latest"],
)
def test_show_describes_the_model_tags_lists(monkeypatch, body):
    client = _client(monkeypatch)

    response = client.post("/api/show", json=body)

    assert response.status_code == 200
    shown = response.json()
    assert shown["capabilities"] == ["completion"]
    info = shown["model_info"]
    assert info[f"{info['general.architecture']}.context_length"] == MAX_TOTAL_TOKENS
    assert shown["parameters"] == f"num_ctx {MAX_TOTAL_TOKENS}"
    listed = client.get("/api/tags").json()["models"][0]
    assert listed["model"] == "kb:latest"
    assert shown["details"] == listed["details"]
    assert shown["details"]["family"] == "kb"
    assert shown["modified_at"] == listed["modified_at"]


@pytest.mark.parametrize(
    "tag,requested",
    [
        ("latest", "other:latest"),
        ("latest", "kb:v2"),
        ("v2", "kb"),  # a bare name means :latest, which is not served
    ],
)
def test_show_refuses_a_model_it_does_not_serve(monkeypatch, tag, requested):
    client = _client(monkeypatch, tag=tag)

    response = client.post("/api/show", json={"model": requested})

    assert response.status_code == 404
    assert requested in response.json()["detail"]


def test_show_serves_a_custom_tag_by_its_full_name(monkeypatch):
    client = _client(monkeypatch, tag="v2")

    assert client.post("/api/show", json={"model": "kb:v2"}).status_code == 200


@pytest.mark.parametrize(
    "body,status",
    [({}, 400), ({"model": "x" * 10_000}, 413)],
    ids=["missing-model", "oversized-model"],
)
def test_show_rejects_a_malformed_body(monkeypatch, body, status):
    client = _client(monkeypatch)

    assert client.post("/api/show", json=body).status_code == status
