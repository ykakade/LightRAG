"""How the API server builds each role's LLM fallback from the environment."""

from __future__ import annotations

import asyncio

import pytest

pytestmark = pytest.mark.offline

_BASE_ENV = {
    "LLM_BINDING": "openai",
    "LLM_MODEL": "base-model",
    "LLM_BINDING_HOST": "https://base.example/v1",
    "LLM_BINDING_API_KEY": "base-key",
    "QUERY_LLM_BINDING": "gemini",
    "QUERY_LLM_MODEL": "query-model",
    "QUERY_LLM_BINDING_HOST": "https://query.example",
    "QUERY_LLM_BINDING_API_KEY": "query-key",
}


def _record_openai_calls(monkeypatch):
    """Make every OpenAI-binding call fail, recording who was called."""
    import lightrag.llm.openai as openai_binding

    calls: list[dict] = []

    async def fake_openai_complete_if_cache(model, prompt, **kwargs):
        calls.append(
            {"model": model, "host": kwargs["base_url"], "key": kwargs["api_key"]}
        )
        if model == "fallback-model":
            return "fallback answer"
        raise ConnectionError(f"{model} is down")

    monkeypatch.setattr(
        openai_binding, "openai_complete_if_cache", fake_openai_complete_if_cache
    )
    return calls


def test_fallback_on_the_base_binding_uses_base_endpoint_never_the_role_key(
    prepare_startup, monkeypatch
):
    calls = _record_openai_calls(monkeypatch)
    startup = prepare_startup(
        {
            **_BASE_ENV,
            "LLM_FALLBACK_BINDING": "openai",
            "LLM_FALLBACK_MODEL": "fallback-model",
            "VLM_LLM_FALLBACK_BINDING": None,
        }
    )
    role_configs = startup.constructor_kwargs()["role_llm_configs"]

    # extract: primary on the base binding fails, the fallback answers.
    answer = asyncio.run(role_configs["extract"].func("q"))
    assert answer == "fallback answer"
    assert calls == [
        {"model": "base-model", "host": "https://base.example/v1", "key": "base-key"},
        {
            "model": "fallback-model",
            "host": "https://base.example/v1",
            "key": "base-key",
        },
    ]

    # query has its own gemini binding and key; its openai fallback must
    # get the base key, not query-key.
    fallback_meta = role_configs["query"].metadata["fallback"]
    assert fallback_meta == {
        "binding": "openai",
        "model": "fallback-model",
        "host": "https://base.example/v1",
        "api_key": "base-key",
    }
    # vlm never inherits LLM_FALLBACK_*.
    assert role_configs["vlm"].metadata["fallback"] is None
    assert "with_llm_fallback" not in role_configs["vlm"].func.__qualname__
    assert "with_llm_fallback" in role_configs["query"].func.__qualname__


def test_role_fallback_replaces_the_base_fallback(prepare_startup, monkeypatch):
    _record_openai_calls(monkeypatch)
    startup = prepare_startup(
        {
            **_BASE_ENV,
            "LLM_FALLBACK_BINDING": "openai",
            "LLM_FALLBACK_MODEL": "fallback-model",
            "KEYWORD_LLM_FALLBACK_BINDING": "lollms",
            "KEYWORD_LLM_FALLBACK_MODEL": "local-model",
            "KEYWORD_LLM_FALLBACK_BINDING_API_KEY": "lollms-key",
            # query has its own API key; a Bedrock fallback must not inherit
            # it (Bedrock rejects an API key, so startup would fail).
            "QUERY_LLM_FALLBACK_BINDING": "bedrock",
            "QUERY_LLM_FALLBACK_MODEL": "nova",
        }
    )
    role_configs = startup.constructor_kwargs()["role_llm_configs"]

    assert role_configs["keyword"].metadata["fallback"] == {
        "binding": "lollms",
        "model": "local-model",
        # Not LLM_BINDING_HOST: a different binding gets its own default.
        "host": "http://localhost:9600",
        "api_key": "lollms-key",
    }
    assert role_configs["query"].metadata["fallback"] == {
        "binding": "bedrock",
        "model": "nova",
        "host": "DEFAULT_BEDROCK_ENDPOINT",
        "api_key": None,
    }
    assert role_configs["extract"].metadata["fallback"]["model"] == "fallback-model"


@pytest.mark.parametrize(
    ("env", "message"),
    [
        pytest.param(
            {"LLM_FALLBACK_BINDING": "openai"},
            "LLM_FALLBACK_MODEL",
            id="model-required",
        ),
        pytest.param(
            {"QUERY_LLM_FALLBACK_BINDING": "gemini", "QUERY_LLM_FALLBACK_MODEL": "m"},
            "QUERY_LLM_FALLBACK_BINDING_API_KEY",
            id="cross-binding-key-required",
        ),
        pytest.param(
            {"LLM_FALLBACK_BINDING": "jina", "LLM_FALLBACK_MODEL": "m"},
            "not a supported LLM binding",
            id="embedding-only-binding",
        ),
    ],
)
def test_incomplete_fallback_stops_startup(prepare_startup, env, message):
    with pytest.raises(SystemExit, match=message):
        prepare_startup({**_BASE_ENV, **env})
