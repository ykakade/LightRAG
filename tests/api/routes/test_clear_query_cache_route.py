"""``DELETE /documents/query_cache``: clear the query-answer cache only.

The route is the REST face of ``LightRAG.aclear_query_cache``, whose storage
contract (types, ordered commit, failure on a commit that did not land) is
pinned in ``tests/test_aclear_query_cache.py``. These tests pin only what is
the route's own, against a stub: where it is mounted, the selector, its
default and its validation, that it is accepted while the pipeline is busy -- it takes no
reservation, unlike ``DELETE /documents`` -- and that a failure reaches the
client as an HTTP error rather than as a success.

See HKUDS/LightRAG#4082.
"""

import importlib
import sys
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_document_routes = importlib.import_module("lightrag.api.routers.document_routes")
sys.argv = _original_argv

from lightrag.lightrag import QueryCachePruneResult  # noqa: E402

DocumentManager = _document_routes.DocumentManager
create_document_routes = _document_routes.create_document_routes

pytestmark = pytest.mark.offline


class _StubRag:
    def __init__(self, workspace: str, error: Exception | None = None):
        self.workspace = workspace
        self.error = error
        self.calls: list[list[str]] = []
        self.prune_calls: list[bool] = []

    async def aclear_query_cache(self, cache_types):
        self.calls.append(list(cache_types))
        if self.error is not None:
            raise self.error
        return 7

    async def aprune_query_cache(self, *, dry_run):
        self.prune_calls.append(dry_run)
        if self.error is not None:
            raise self.error
        return QueryCachePruneResult(
            scanned=9,
            kept=4,
            stale_corpus=3,
            stale_policy=2,
            deleted=0 if dry_run else 5,
            dry_run=dry_run,
            corpus_versions=("v-now",),
        )


def _route(rag, input_dir):
    router = create_document_routes(rag, DocumentManager(str(input_dir)))
    [route] = [
        r for r in router.routes if getattr(r, "name", "") == "clear_query_cache"
    ]
    return route


async def _busy_workspace() -> tuple[str, dict]:
    shared_storage = importlib.import_module("lightrag.kg.shared_storage")
    workspace = f"querycacheroute-{uuid4().hex[:8]}"
    shared_storage.initialize_share_data()
    await shared_storage.initialize_pipeline_status(workspace=workspace)
    status = await shared_storage.get_namespace_data(
        "pipeline_status", workspace=workspace
    )
    return workspace, status


@pytest.mark.parametrize(
    ("cache_type", "expected_types"),
    [(None, ["keywords", "query"]), (["query", "query"], ["query"])],
    ids=["default-both", "explicit"],
)
async def test_the_route_clears_the_selected_types_while_the_pipeline_is_busy(
    tmp_path, cache_type, expected_types
):
    workspace, status = await _busy_workspace()
    status.update(busy=True, destructive_busy=True)
    try:
        rag = _StubRag(workspace)
        route = _route(rag, tmp_path)

        response = await route.endpoint(cache_type=cache_type)

        assert (route.path, route.methods) == ("/documents/query_cache", {"DELETE"})
        assert rag.calls == [expected_types]
        assert (response.status, response.deleted, response.cache_types) == (
            "success",
            7,
            expected_types,
        )
    finally:
        status.update(busy=False, destructive_busy=False)


async def test_a_failure_is_an_http_error_not_a_success(tmp_path):
    rag = _StubRag("unused", error=RuntimeError("the commit did not land"))

    with pytest.raises(HTTPException) as exc_info:
        await _route(rag, tmp_path).endpoint(cache_type=None)

    assert exc_info.value.status_code == 500
    assert rag.calls == [["keywords", "query"]]


def test_the_selector_is_parsed_and_validated_over_http(tmp_path):
    """Calling the endpoint function skips FastAPI's own parsing, so the
    repeated parameter and the refusal of any other type are pinned here: a
    reference-carrying type must be a 422 that never reaches the core."""
    rag = _StubRag("unused")
    app = FastAPI()
    app.include_router(
        create_document_routes(rag, DocumentManager(str(tmp_path)), api_key="test-key")
    )
    client = TestClient(app)
    headers = {"X-API-Key": "test-key"}

    both = client.delete(
        "/documents/query_cache?cache_type=query&cache_type=keywords",
        headers=headers,
    )
    refused = client.delete(
        "/documents/query_cache?cache_type=query&cache_type=extract",
        headers=headers,
    )

    assert (both.status_code, both.json()["deleted"]) == (200, 7)
    assert refused.status_code == 422
    assert rag.calls == [["keywords", "query"]]


@pytest.mark.parametrize(
    ("query", "status", "body"),
    [
        (
            "stale_only=true&cache_type=query",
            200,
            {"deleted": 5, "stale": 5, "kept": 4, "dry_run": False},
        ),
        (
            "stale_only=true&dry_run=true",
            200,
            {"deleted": 0, "stale": 5, "kept": 4, "dry_run": True},
        ),
        ("stale_only=true&cache_type=keywords", 400, None),
        ("dry_run=true", 400, None),
    ],
    ids=["prune", "dry-run", "keywords-refused", "dry-run-needs-stale-only"],
)
def test_stale_only_prunes_answers_and_refuses_what_it_cannot_do(
    tmp_path, query, status, body
):
    """``stale_only`` routes to ``aprune_query_cache`` and never to the
    whole-type clear; keyword rows never go stale, and a dry run of a plain
    clear is not offered, so both are refused before the core is reached."""
    rag = _StubRag("unused")
    app = FastAPI()
    app.include_router(
        create_document_routes(rag, DocumentManager(str(tmp_path)), api_key="test-key")
    )
    client = TestClient(app)

    response = client.delete(
        f"/documents/query_cache?{query}", headers={"X-API-Key": "test-key"}
    )

    assert response.status_code == status, response.text
    assert rag.calls == []
    if body is None:
        assert rag.prune_calls == []
    else:
        payload = response.json()
        assert {k: payload[k] for k in body} == body
        assert (payload["stale_only"], payload["cache_types"]) == (True, ["query"])
        assert rag.prune_calls == [body["dry_run"]]
