"""``response_schema``: a query answered as one JSON object that follows a schema.

The routes drive the real ``LightRAG.aquery_llm`` -> ``kg_query`` /
``naive_query`` / bypass path over a stand-in whose search is stubbed and whose
answering LLM is scripted, so each test sees exactly the prompt and call
arguments the provider would receive.
"""

from __future__ import annotations

import importlib
import json
import sys
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightrag import LightRAG
from lightrag.utils import Tokenizer

_original_argv = sys.argv[:]
sys.argv = [sys.argv[0]]
_query_routes = importlib.import_module("lightrag.api.routers.query_routes")
_utils_api = importlib.import_module("lightrag.api.utils_api")
sys.argv = _original_argv

pytestmark = pytest.mark.offline

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "year": {"type": "integer"},
    },
    "required": ["answer", "year"],
    "additionalProperties": False,
}
VALID = {"answer": "Founded by Ada", "year": 1843}
_KEYWORDS = json.dumps(
    {"high_level_keywords": ["founding"], "low_level_keywords": ["Ada"]}
)


class _CharacterTokenizer:
    def encode(self, content):
        return [ord(char) for char in content]

    def decode(self, tokens):
        return "".join(chr(token) for token in tokens)


@pytest.fixture(autouse=True)
def _open_auth(monkeypatch):
    monkeypatch.setattr(_utils_api, "auth_configured", False)


def _client(monkeypatch, replies):
    """A query client whose answering LLM returns ``replies`` in order.

    A reply that is an exception instance is raised instead.
    """
    chunk = {
        "id": "chunk-1",
        "chunk_id": "chunk-1",
        "content": "The society was founded by Ada in 1843.",
        "file_path": "history.md",
        "full_doc_id": "doc-1",
    }
    search = {
        "final_entities": [],
        "final_relations": [],
        "vector_chunks": [chunk],
        "chunk_tracking": {"chunk-1": {"source": "C", "frequency": 1, "order": 1}},
        "query_embedding": None,
    }
    monkeypatch.setattr(
        "lightrag.operate._perform_kg_search", AsyncMock(return_value=search)
    )
    answering_llm = AsyncMock(side_effect=list(replies))
    config = {
        "tokenizer": Tokenizer("character", _CharacterTokenizer()),
        "role_llm_funcs": {
            "query": answering_llm,
            "keyword": AsyncMock(return_value=_KEYWORDS),
        },
        "addon_params": {"language": "en"},
    }
    rag = SimpleNamespace(
        _build_global_config=lambda: config,
        _query_done=AsyncMock(),
        chunk_entity_relation_graph=None,
        entities_vdb=None,
        relationships_vdb=None,
        chunk_kg_refs=SimpleNamespace(),
        text_chunks=SimpleNamespace(global_config=config),
        chunks_vdb=SimpleNamespace(
            cosine_better_than_threshold=0.0,
            query=AsyncMock(return_value=[chunk]),
        ),
        llm_response_cache=SimpleNamespace(
            global_config={"enable_llm_cache": False},
            get_by_id=AsyncMock(return_value=None),
            upsert=AsyncMock(),
        ),
    )
    rag.aquery_llm = partial(LightRAG.aquery_llm, rag)
    app = FastAPI()
    app.include_router(_query_routes.create_query_routes(rag))
    return TestClient(app), answering_llm


@pytest.mark.parametrize("mode", ["mix", "naive", "bypass"])
def test_schema_answer_is_validated_json_with_a_structured_field(monkeypatch, mode):
    # A fenced reply with a reasoning block: both are stripped before parsing.
    reply = "<think>check the year</think>```json\n" + json.dumps(VALID) + "\n```"
    client, llm = _client(monkeypatch, [reply])

    response = client.post(
        "/query",
        json={
            "query": "Who founded the society?",
            "mode": mode,
            "response_schema": SCHEMA,
            "response_type": "Bullet Points",
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["structured"] == VALID
    assert json.loads(body["response"]) == VALID
    assert body["llm_generated"] is True
    call = llm.await_args.kwargs
    assert call["response_format"] == {"type": "json_object"}
    assert call["stream"] is False
    assert call["enable_cot"] is False
    # The schema reaches the model in canonical form; the schema replaces the
    # caller's prose shape.
    system_prompt = call["system_prompt"]
    assert json.dumps(SCHEMA, sort_keys=True) in system_prompt
    assert "Bullet Points" not in system_prompt


def test_invalid_reply_gets_one_repair_turn_naming_the_error(monkeypatch):
    bad = json.dumps({"answer": "Founded by Ada", "year": "1843"})
    client, llm = _client(monkeypatch, [bad, json.dumps(VALID)])

    response = client.post(
        "/query",
        json={"query": "Who founded the society?", "response_schema": SCHEMA},
    )

    assert response.status_code == 200, response.text
    assert response.json()["structured"] == VALID
    assert llm.await_count == 2
    repair = llm.await_args_list[1]
    assert "/year" in repair.args[0] and "integer" in repair.args[0]
    # The repair turn sees the question and the rejected reply.
    assert repair.kwargs["history_messages"][-2:] == [
        {"role": "user", "content": "Who founded the society?"},
        {"role": "assistant", "content": bad},
    ]
    assert (
        repair.kwargs["system_prompt"] == llm.await_args_list[0].kwargs["system_prompt"]
    )


@pytest.mark.parametrize("endpoint", ["/query", "/query/stream"])
def test_reply_still_invalid_after_repair_is_a_502(monkeypatch, endpoint):
    client, llm = _client(monkeypatch, ["not json", json.dumps(["a", "list"])])

    response = client.post(
        endpoint,
        json={"query": "Who founded the society?", "response_schema": SCHEMA},
    )

    assert response.status_code == 502
    detail = response.json()["detail"]
    assert "after 2 attempt(s)" in detail and "not an object" in detail
    assert llm.await_count == 2


def test_provider_that_rejects_json_mode_is_asked_again_without_it(monkeypatch):
    rejected = ValueError(
        "Error code: 400 - 'response_format.type' must be 'json_schema' or 'text'"
    )
    client, llm = _client(monkeypatch, [rejected, json.dumps(VALID)])

    response = client.post(
        "/query",
        json={"query": "Who founded the society?", "response_schema": SCHEMA},
    )

    assert response.status_code == 200, response.text
    assert response.json()["structured"] == VALID
    assert "response_format" in llm.await_args_list[0].kwargs
    assert "response_format" not in llm.await_args_list[1].kwargs


def test_stream_endpoint_sends_the_schema_answer_as_one_line(monkeypatch):
    client, llm = _client(monkeypatch, [json.dumps(VALID)])

    response = client.post(
        "/query/stream",
        json={
            "query": "Who founded the society?",
            "response_schema": SCHEMA,
            "include_references": False,
        },
    )

    assert response.status_code == 200, response.text
    lines = [json.loads(line) for line in response.text.splitlines() if line]
    assert [json.loads(line["response"]) for line in lines] == [VALID]
    assert llm.await_args.kwargs["stream"] is False


def test_prompt_preview_shows_the_schema_without_calling_the_llm(monkeypatch):
    client, llm = _client(monkeypatch, [])

    response = client.post(
        "/query",
        json={
            "query": "Who founded the society?",
            "mode": "naive",
            "response_schema": SCHEMA,
            "only_need_prompt": True,
        },
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert json.dumps(SCHEMA, sort_keys=True) in body["response"]
    assert body["structured"] is None
    llm.assert_not_awaited()


@pytest.mark.parametrize(
    "schema,message",
    [
        ({"type": "array", "items": {"type": "string"}}, "at its root"),
        ({"type": "object", "properties": {"a": {"type": "strng"}}}, "valid JSON"),
    ],
    ids=["root-not-object", "invalid-schema"],
)
def test_unusable_schema_is_refused_before_any_llm_call(monkeypatch, schema, message):
    client, llm = _client(monkeypatch, [])

    response = client.post(
        "/query",
        json={"query": "Who founded the society?", "response_schema": schema},
    )

    assert response.status_code == 422
    assert message in response.text
    llm.assert_not_awaited()


def test_query_without_schema_keeps_the_plain_answer_call(monkeypatch):
    client, llm = _client(monkeypatch, ["Plain *Markdown* answer."])

    response = client.post("/query", json={"query": "Who founded the society?"})

    assert response.status_code == 200, response.text
    assert response.json()["structured"] is None
    call = llm.await_args.kwargs
    assert "response_format" not in call
    assert call["enable_cot"] is True
    assert "JSON Schema" not in call["system_prompt"]
