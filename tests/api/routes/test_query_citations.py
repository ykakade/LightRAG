"""/query and /query/stream report which references the answer cites."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

pytestmark = pytest.mark.offline

REFERENCES = [
    {"reference_id": "1", "file_path": "original.md"},
    {"reference_id": "2", "file_path": "revised.md"},
]
ANSWER = "It weighs 35 kg [2] or [5].\n\n### References\n- [2] original.md\n"
EXPECTED = {
    "cited": ["2"],
    "uncited": ["1"],
    "unknown": ["5"],
    "title_mismatches": [
        {
            "reference_id": "2",
            "cited_title": "original.md",
            "file_path": "revised.md",
            "matching_reference_id": "1",
        }
    ],
    "has_references_section": True,
    "inline_citation_count": 2,
    "ok": False,
}


def _app(monkeypatch, llm_response):
    monkeypatch.setattr(sys, "argv", ["lightrag-server"])
    monkeypatch.setattr("lightrag.api.utils_api.auth_configured", False)
    from lightrag.api.routers.query_routes import create_query_routes

    query = AsyncMock(
        return_value={
            "llm_response": llm_response,
            "data": {"references": [dict(r) for r in REFERENCES], "chunks": []},
        }
    )
    app = FastAPI()
    app.include_router(create_query_routes(SimpleNamespace(aquery_llm=query)))
    return app, query


async def _post(app, path, body):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://lightrag.test"
    ) as client:
        return await client.post(path, json={"query": "How heavy?", **body})


@pytest.mark.parametrize(
    ("body", "references"),
    [
        pytest.param(
            {"citation_check": True},
            [
                {**REFERENCES[0], "cited": False},
                {**REFERENCES[1], "cited": True},
            ],
            id="check",
        ),
        pytest.param(
            {"only_cited_references": True},
            [{**REFERENCES[1], "cited": True}],
            id="only-cited",
        ),
    ],
)
async def test_query_returns_citation_report(monkeypatch, body, references):
    app, query = _app(monkeypatch, {"content": ANSWER})
    response = await _post(app, "/query", body)
    assert response.status_code == 200
    payload = response.json()
    assert payload["citations"] == EXPECTED
    assert [
        {k: v for k, v in r.items() if v is not None} for r in payload["references"]
    ] == references
    # API-only fields never reach QueryParam.
    param = query.await_args.kwargs["param"]
    assert not hasattr(param, "citation_check")


async def test_query_without_flag_is_unchanged(monkeypatch):
    app, _ = _app(monkeypatch, {"content": ANSWER})
    payload = (await _post(app, "/query", {})).json()
    assert payload["citations"] is None
    assert all(r["cited"] is None for r in payload["references"])


async def test_stream_defers_cited_references_until_answer_is_complete(monkeypatch):
    async def chunks():
        for part in ANSWER.partition("[2]"):
            yield part

    app, _ = _app(monkeypatch, {"is_streaming": True, "response_iterator": chunks()})
    response = await _post(
        app, "/query/stream", {"stream": True, "only_cited_references": True}
    )
    lines = [json.loads(line) for line in response.text.splitlines()]
    assert "".join(line.get("response", "") for line in lines) == ANSWER
    # References come after the response, then the report.
    assert "response" in lines[0]
    assert lines[-2] == {"references": [{**REFERENCES[1], "cited": True}]}
    assert lines[-1] == {"citations": EXPECTED}


async def test_stream_complete_line_carries_report(monkeypatch):
    app, _ = _app(monkeypatch, {"content": ANSWER})
    response = await _post(
        app, "/query/stream", {"stream": False, "citation_check": True}
    )
    (line,) = [json.loads(line) for line in response.text.splitlines()]
    assert line["citations"] == EXPECTED
    assert [r["cited"] for r in line["references"]] == [False, True]
