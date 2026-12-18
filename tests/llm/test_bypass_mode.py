"""``LightRAG.aquery_llm(mode="bypass")``: how the direct LLM answer is queued
and how its result is classified as streaming or not."""

from types import SimpleNamespace

import pytest

from lightrag import LightRAG
from lightrag.base import QueryParam
from lightrag.constants import DEFAULT_QUERY_PRIORITY, DEFAULT_SUMMARY_PRIORITY
from lightrag.utils import TruncatedResponse

pytestmark = pytest.mark.offline


class _FakeRAG:
    """Minimal stand-in exposing only what the bypass branch touches."""

    def __init__(self, llm_func):
        self._llm = llm_func
        # One token per word; read only when a history budget is set.
        self.tokenizer = SimpleNamespace(encode=str.split)

    def _build_global_config(self):
        return {"role_llm_funcs": {"query": self._llm}}


@pytest.mark.asyncio
async def test_bypass_non_streaming_answer_at_query_priority():
    """A TruncatedResponse stays non-streaming, the call is queued at query
    priority, and a prompt below the RAG minimum still reaches the LLM.

    TruncatedResponse is a str subclass: an exact ``type(response) is str``
    check would push it into the streaming branch, handing callers a bare str
    as ``response_iterator``. A plain str takes the same branch, so this input
    covers it too.

    The bypass answer is interactive like the kg/naive answers and the Ollama
    ``/api/chat`` bypass; summary priority would queue it behind every pending
    RAG answer on the query role queue.

    ``"中"`` is below the RAG minimum, which bypass skips because it does no
    retrieval; the empty-prompt rejection is pinned in
    ``tests/test_lightrag_query_validation.py``.
    """
    seen: list[dict] = []

    async def llm(prompt, **kwargs):
        seen.append(kwargs)
        return TruncatedResponse("partial answer")

    result = await LightRAG.aquery_llm(
        _FakeRAG(llm), "中", param=QueryParam(mode="bypass", stream=False)
    )

    llm_response = result["llm_response"]
    assert llm_response["is_streaming"] is False
    assert llm_response["content"] == "partial answer"
    assert llm_response["response_iterator"] is None
    assert len(seen) == 1
    # Unequal constants, so the assertion tells query from summary priority.
    assert DEFAULT_QUERY_PRIORITY != DEFAULT_SUMMARY_PRIORITY
    assert seen[0]["_priority"] == DEFAULT_QUERY_PRIORITY


@pytest.mark.asyncio
async def test_bypass_iterator_stays_streaming():
    async def _chunks():
        yield "part"

    iterator = _chunks()

    async def llm(prompt, **_kwargs):
        return iterator

    result = await LightRAG.aquery_llm(
        _FakeRAG(llm), "question", param=QueryParam(mode="bypass", stream=True)
    )

    llm_response = result["llm_response"]
    assert llm_response["is_streaming"] is True
    assert llm_response["response_iterator"] is iterator


_HISTORY = [
    {"role": "user", "content": "first question asked"},
    {"role": "assistant", "content": "first long answer given"},
    {"role": "user", "content": "second question"},
    {"role": "assistant", "content": "second answer"},
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "budget, kept_from",
    [
        # 4 tokens fit the last two messages: nothing to realign.
        pytest.param(4, 2, id="trimmed"),
        # 8 tokens reach into the first answer, which is dropped with its
        # question so the history starts at a user turn.
        pytest.param(8, 2, id="trimmed-to-a-user-turn"),
        pytest.param(11, 0, id="fits"),
        pytest.param(0, 0, id="no-budget"),
    ],
)
async def test_history_budget_trims_what_the_llm_receives(budget, kept_from):
    seen: list[dict] = []

    async def llm(prompt, **kwargs):
        seen.append(kwargs)
        return "answer"

    param = QueryParam(
        mode="bypass",
        stream=False,
        conversation_history=list(_HISTORY),
        max_history_tokens=budget,
    )
    result = await LightRAG.aquery_llm(_FakeRAG(llm), "third question", param=param)

    assert seen[0]["history_messages"] == _HISTORY[kept_from:]
    # The key is reported only when something was dropped.
    assert result["metadata"].get("history_messages_dropped") == (kept_from or None)
    # The caller's QueryParam keeps its history as given.
    assert param.conversation_history == _HISTORY
