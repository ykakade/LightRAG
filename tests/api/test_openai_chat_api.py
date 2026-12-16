"""Offline tests for the OpenAI-compatible ``/v1`` chat routes.

The router is mounted on a bare FastAPI app over a stub RAG, so each test
drives the real request parsing, mode selection and response framing without
an LLM. Auth for ``/v1`` is pinned in tests/api/auth/test_ollama_bearer_api_key.py.
"""

from __future__ import annotations

import importlib
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightrag.constants import MAX_MESSAGE_CHARS
from lightrag.utils import TruncatedResponse

pytestmark = pytest.mark.offline

MODEL = "lightrag:latest"


class _StubRag:
    """Records every aquery / direct LLM call and answers with ``answer``."""

    def __init__(self, answer):
        self.answer = answer
        self.aquery_calls: list[tuple[str, object]] = []
        self.llm_calls: list[tuple[str, dict]] = []
        self.llm_model_kwargs = {"route": "base"}
        self.ollama_server_infos = SimpleNamespace(LIGHTRAG_MODEL=MODEL)

        async def query_llm(prompt, **kwargs):
            self.llm_calls.append((prompt, kwargs))
            return self.answer() if callable(self.answer) else self.answer

        self.role_llm_funcs = {"query": query_llm}
        self.role_llm_kwargs = {"query": {"route": "query"}}

    async def aquery(self, query, param):
        self.aquery_calls.append((query, param))
        return self.answer() if callable(self.answer) else self.answer


def _client(monkeypatch, answer="The answer.") -> tuple[TestClient, _StubRag]:
    monkeypatch.setattr(sys, "argv", [sys.argv[0]])
    module = importlib.import_module("lightrag.api.routers.openai_api")
    # Distinct prompt and completion estimates, so a swap shows in usage.
    monkeypatch.setattr(
        module,
        "aestimate_tokens",
        AsyncMock(side_effect=lambda text: 7 if text.startswith("rules") else 3),
    )
    rag = _StubRag(answer)
    app = FastAPI()
    app.include_router(module.OpenAIAPI(rag, top_k=11).router, prefix="/v1")
    return TestClient(app), rag


def _sse_events(response) -> list:
    events = []
    for line in response.iter_lines():
        if line.startswith("data: "):
            payload = line[len("data: ") :]
            events.append(payload if payload == "[DONE]" else json.loads(payload))
    return events


def test_models_lists_and_retrieves_only_the_lightrag_model(monkeypatch):
    client, _ = _client(monkeypatch)

    listed = client.get("/v1/models").json()
    assert listed["object"] == "list"
    assert [m["id"] for m in listed["data"]] == [MODEL]
    assert client.get(f"/v1/models/{MODEL}").json()["id"] == MODEL
    assert client.get("/v1/models/gpt-4o").status_code == 404


def test_chat_completion_maps_messages_onto_the_query(monkeypatch):
    """System text becomes user_prompt, content parts are joined, the other
    turns are history, and ``mode`` picks the retrieval mode."""
    client, rag = _client(monkeypatch)

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "mode": "hybrid",
            "temperature": 0.2,  # accepted and ignored
            "messages": [
                {"role": "system", "content": "rules: answer in French"},
                {"role": "user", "content": "earlier question"},
                {"role": "assistant", "content": "earlier answer"},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Who founded "},
                        {"type": "text", "text": "the company?"},
                    ],
                },
            ],
        },
    )

    assert response.status_code == 200
    [(query, param)] = rag.aquery_calls
    assert query == "Who founded the company?"
    assert param.mode == "hybrid"
    assert param.stream is False
    assert param.top_k == 11
    assert param.user_prompt == "rules: answer in French"
    assert param.conversation_history == [
        {"role": "user", "content": "earlier question"},
        {"role": "assistant", "content": "earlier answer"},
    ]
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-")
    assert body["model"] == MODEL
    assert body["choices"] == [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "The answer."},
            "finish_reason": "stop",
        }
    ]
    assert body["usage"] == {
        "prompt_tokens": 7,
        "completion_tokens": 3,
        "total_tokens": 10,
    }


@pytest.mark.parametrize(
    "content, mode_field, expected_query, expected_mode, expected_prompt",
    [
        ("plain question", None, "plain question", "mix", None),
        ("plain question", "global", "plain question", "global", None),
        ("/local scoped question", "hybrid", "scoped question", "local", None),
        ("/naive[be brief] short one", None, "short one", "naive", "be brief"),
        ("/contextualize this", "naive", "/contextualize this", "naive", None),
    ],
    ids=["default", "field", "prefix-wins", "bracket-prompt", "not-a-prefix"],
)
def test_mode_comes_from_the_prefix_then_the_field(
    monkeypatch, content, mode_field, expected_query, expected_mode, expected_prompt
):
    client, rag = _client(monkeypatch)
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}]}
    if mode_field is not None:
        body["mode"] = mode_field

    assert client.post("/v1/chat/completions", json=body).status_code == 200
    [(query, param)] = rag.aquery_calls
    assert (query, param.mode, param.user_prompt) == (
        expected_query,
        expected_mode,
        expected_prompt,
    )


def test_bypass_stream_frames_and_reaches_the_query_llm(monkeypatch):
    """A streamed /bypass answer goes to the query-role LLM with the system
    prompt, and is framed as OpenAI SSE: role delta, content deltas, a
    finish chunk ("length" for a truncated chunk), usage, then [DONE]."""

    async def chunks():
        yield "Part one, "
        yield TruncatedResponse("part two")

    client, rag = _client(monkeypatch, answer=chunks)

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [
                {"role": "developer", "content": "rules: be terse"},
                {"role": "user", "content": "/bypass name this chat"},
            ],
        },
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = _sse_events(response)

    assert rag.aquery_calls == []
    [(prompt, kwargs)] = rag.llm_calls
    assert prompt == "name this chat"
    assert kwargs["stream"] is True
    assert kwargs["system_prompt"] == "rules: be terse"
    assert kwargs["route"] == "query"
    assert kwargs["history_messages"] == []
    assert rag.role_llm_kwargs["query"] == {"route": "query"}  # not mutated

    assert events[-1] == "[DONE]"
    chunks_ = events[:-1]
    assert {c["id"] for c in chunks_} == {chunks_[0]["id"]}
    assert [c["choices"][0]["delta"] for c in chunks_[:-1]] == [
        {"role": "assistant", "content": ""},
        {"content": "Part one, "},
        {"content": "part two"},
        {},
    ]
    assert [c["choices"][0]["finish_reason"] for c in chunks_[:-1]] == [
        None,
        None,
        None,
        "length",
    ]
    assert chunks_[-1]["choices"] == []
    assert chunks_[-1]["usage"] == {
        "prompt_tokens": 7,
        "completion_tokens": 3,
        "total_tokens": 10,
    }


def test_stream_without_include_usage_sends_no_usage_chunk(monkeypatch):
    client, rag = _client(monkeypatch, answer="whole answer")

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "stream": True,
            "messages": [{"role": "user", "content": "What changed in 2024?"}],
        },
    ) as response:
        assert response.status_code == 200
        events = _sse_events(response)

    assert rag.aquery_calls[0][1].stream is True
    assert [e["choices"][0]["delta"] for e in events[:-1]] == [
        {"role": "assistant", "content": ""},
        {"content": "whole answer"},
        {},
    ]
    assert events[-2]["choices"][0]["finish_reason"] == "stop"
    assert events[-1] == "[DONE]"


def test_stream_provider_error_ends_with_an_error_event(monkeypatch):
    async def chunks():
        yield "partial"
        raise RuntimeError("provider exploded")

    client, _ = _client(monkeypatch, answer=chunks)

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "stream": True,
            "messages": [{"role": "user", "content": "What changed in 2024?"}],
        },
    ) as response:
        assert response.status_code == 200
        events = _sse_events(response)

    assert events[1]["choices"][0]["delta"] == {"content": "partial"}
    assert events[-1]["error"]["type"] == "server_error"
    assert "[DONE]" not in events


@pytest.mark.parametrize(
    "messages, extra, status",
    [
        ([{"role": "assistant", "content": "hi"}], {}, 400),
        ([], {}, 400),
        (
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "x"}},
                    ],
                }
            ],
            {},
            400,
        ),
        ([{"role": "user", "content": "What changed?"}], {"mode": "bogus"}, 400),
        ([{"role": "user", "content": "/local"}], {}, 400),
        (
            [{"role": "user", "content": "x" * (MAX_MESSAGE_CHARS + 1)}],
            {},
            413,
        ),
        (
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "x" * MAX_MESSAGE_CHARS},
                        {"type": "text", "text": "x"},
                    ],
                }
            ],
            {},
            413,
        ),
    ],
    ids=[
        "last-not-user",
        "no-messages",
        "image-part",
        "unknown-mode",
        "empty-after-prefix",
        "message-too-long",
        "parts-too-long",
    ],
)
def test_invalid_requests_are_refused_before_any_query(
    monkeypatch, messages, extra, status
):
    client, rag = _client(monkeypatch)

    response = client.post(
        "/v1/chat/completions",
        json={"model": MODEL, "messages": messages, **extra},
    )

    assert response.status_code == status
    assert rag.aquery_calls == [] and rag.llm_calls == []


def test_open_webui_task_prompts_go_to_the_llm_directly(monkeypatch):
    """Open WebUI's title and tag generation requests skip retrieval, as on
    the Ollama chat route."""
    client, rag = _client(monkeypatch)
    task = "Generate a title.\n<chat_history>\nUSER: What changed in 2024?"

    response = client.post(
        "/v1/chat/completions",
        json={"model": MODEL, "messages": [{"role": "user", "content": task}]},
    )

    assert response.status_code == 200
    assert rag.aquery_calls == []
    assert [prompt for prompt, _ in rag.llm_calls] == [task]
