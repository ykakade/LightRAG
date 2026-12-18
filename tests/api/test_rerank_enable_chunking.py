"""How the API server reads binding-specific rerank settings.

The Cohere binding's ``RERANK_ENABLE_CHUNKING`` must accept the same boolean
spellings as every other boolean setting (``get_env_value``), so
``RERANK_ENABLE_CHUNKING=1`` turns chunking on instead of being silently read
as ``False``. The TEI binding must receive ``RERANK_TEI_BATCH_SIZE`` and
``RERANK_TEI_TRUNCATE`` as validated at startup.
"""

import asyncio

import pytest

pytestmark = pytest.mark.offline


@pytest.fixture
def cohere_rerank_calls(monkeypatch, prepare_startup):
    """Build the server with a stubbed Cohere rerank and return its call kwargs."""

    def run(enable_chunking: str | None) -> dict:
        import lightrag.rerank as rerank

        rerank_calls: list[dict] = []

        async def fake_cohere_rerank(
            query, documents, top_n=None, api_key=None, model="m", base_url="u", **kw
        ):
            rerank_calls.append(kw)
            return []

        monkeypatch.setattr(rerank, "cohere_rerank", fake_cohere_rerank)
        startup = prepare_startup(
            {
                "RERANK_BINDING": "cohere",
                "RERANK_MAX_TOKENS_PER_DOC": None,
                "RERANK_ENABLE_CHUNKING": enable_chunking,
            }
        )

        rerank_func = startup.constructor_kwargs()["rerank_model_func"]
        asyncio.run(rerank_func(query="q", documents=["d"]))
        assert len(rerank_calls) == 1
        return rerank_calls[0]

    return run


@pytest.mark.parametrize("value", ["true", "1", " Yes "])
def test_true_spellings_enable_chunking(cohere_rerank_calls, value):
    assert cohere_rerank_calls(value)["enable_chunking"] is True


@pytest.mark.parametrize("value", [None, "0"])
def test_false_spellings_and_unset_disable_chunking(cohere_rerank_calls, value):
    assert cohere_rerank_calls(value)["enable_chunking"] is False


# --- TEI binding -----------------------------------------------------------
# The server must hand the TEI binding the batch size and truncate flag read
# once at startup, and refuse a batch size that could never send a request.


def _tei_startup(monkeypatch, prepare_startup, env: dict):
    import lightrag.rerank as rerank

    calls: list[dict] = []

    async def fake_tei_rerank(query, documents, **kw):
        calls.append(kw)
        return []

    monkeypatch.setattr(rerank, "tei_rerank", fake_tei_rerank)
    startup = prepare_startup(
        {
            "RERANK_BINDING": "tei",
            "RERANK_BINDING_HOST": None,
            "RERANK_MODEL": None,
            **env,
        }
    )
    return startup, calls


def test_tei_binding_receives_batch_size_and_truncate(monkeypatch, prepare_startup):
    startup, calls = _tei_startup(
        monkeypatch,
        prepare_startup,
        {"RERANK_TEI_BATCH_SIZE": "7", "RERANK_TEI_TRUNCATE": "false"},
    )
    rerank_func = startup.constructor_kwargs()["rerank_model_func"]
    asyncio.run(rerank_func(query="q", documents=["d"], top_n=3))

    assert len(calls) == 1
    assert calls[0]["batch_size"] == 7
    assert calls[0]["truncate"] is False
    assert calls[0]["top_n"] == 3
    # Cohere-only settings must not leak into the TEI call.
    assert "enable_chunking" not in calls[0]


@pytest.mark.parametrize("value", ["0", "-4"])
def test_tei_binding_refuses_non_positive_batch_size(
    monkeypatch, prepare_startup, value
):
    startup, calls = _tei_startup(
        monkeypatch, prepare_startup, {"RERANK_TEI_BATCH_SIZE": value}
    )
    with pytest.raises(ValueError, match="RERANK_TEI_BATCH_SIZE must be >= 1"):
        startup.server.create_app(startup.args)
    assert calls == []
