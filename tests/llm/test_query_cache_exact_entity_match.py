"""``exact_entity_match`` partitions the answer cache only when it is on.

The option can add entities to the context, so an answer written without it
must not be served to a request with it. Off, the key is the one the code
before the option wrote, so every existing entry keeps hitting.
"""

import pytest

from lightrag.base import QueryParam

from .test_query_cache_user_prompt_prefix import (
    _answer_cache_keys,
    _FakeKVStorage,
    _preprefix_answer_cache_key,
    _query_global_config,
    _RecordingModel,
    _run_kg,
    stub_query_context,  # noqa: F401  (pytest fixture)
)

pytestmark = pytest.mark.offline


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_option_partitions_the_cache_only_when_on(
    enabled,
    stub_query_context,  # noqa: F811
):
    param = QueryParam(
        mode="hybrid",
        enable_rerank=False,
        hl_keywords=["launch costs"],
        ll_keywords=["Tesla"],
        exact_entity_match=enabled,
    )
    cache = _FakeKVStorage()
    cfg = _query_global_config(_RecordingModel())

    await _run_kg(param, cfg, cache)

    (written,) = _answer_cache_keys(cache)
    old = _preprefix_answer_cache_key(param, cfg, keywords=("launch costs", "Tesla"))
    assert (written != old) is enabled
