"""How the API server reads ``RERANK_MAX_DOCUMENTS_PER_REQUEST`` and selects
the ``voyageai`` rerank binding."""

import asyncio

import pytest

pytestmark = pytest.mark.offline


@pytest.fixture
def rerank_calls(monkeypatch, prepare_startup):
    """Build the server with a stubbed rerank function; return its kwargs."""

    def run(binding: str, func_name: str, max_documents: str | None) -> dict:
        import lightrag.rerank as rerank

        calls: list[dict] = []

        async def fake_rerank(
            query, documents, top_n=None, api_key=None, model="m", base_url="u", **kw
        ):
            calls.append({"model": model, "base_url": base_url, **kw})
            return []

        monkeypatch.setattr(rerank, func_name, fake_rerank)
        startup = prepare_startup(
            {
                "RERANK_BINDING": binding,
                "RERANK_MODEL": None,
                "RERANK_BINDING_HOST": None,
                "RERANK_MAX_TOKENS_PER_DOC": None,
                "RERANK_ENABLE_CHUNKING": None,
                "RERANK_MAX_DOCUMENTS_PER_REQUEST": max_documents,
            }
        )
        rerank_func = startup.constructor_kwargs()["rerank_model_func"]
        asyncio.run(rerank_func(query="q", documents=["d"]))
        assert len(calls) == 1
        return calls[0]

    return run


@pytest.mark.parametrize(
    ("binding", "func_name"),
    [
        ("cohere", "cohere_rerank"),
        ("jina", "jina_rerank"),
        ("aliyun", "ali_rerank"),
        ("voyageai", "voyage_rerank"),
    ],
)
def test_set_value_reaches_every_binding(rerank_calls, binding, func_name):
    assert rerank_calls(binding, func_name, " 250 ")["max_documents_per_request"] == 250


@pytest.mark.parametrize("value", [None, ""])
def test_unset_keeps_the_binding_default(rerank_calls, value):
    assert "max_documents_per_request" not in rerank_calls(
        "voyageai", "voyage_rerank", value
    )


def test_voyageai_binding_uses_voyage_defaults(prepare_startup):
    startup = prepare_startup(
        {
            "RERANK_BINDING": "voyageai",
            "RERANK_MODEL": None,
            "RERANK_BINDING_HOST": None,
        }
    )
    assert startup.constructor_kwargs()["rerank_model_func"] is not None
    assert startup.args.rerank_model == "rerank-2.5"
    assert startup.args.rerank_binding_host == "https://api.voyageai.com/v1/rerank"


@pytest.mark.parametrize("value", ["abc", "0", "-5", "1.5"])
def test_invalid_value_fails_at_startup(prepare_startup, value):
    startup = prepare_startup(
        {"RERANK_BINDING": "cohere", "RERANK_MAX_DOCUMENTS_PER_REQUEST": value}
    )
    with pytest.raises(ValueError, match="RERANK_MAX_DOCUMENTS_PER_REQUEST"):
        startup.server.create_app(startup.args)
