"""``with_llm_fallback``: which failures move a call to the next function."""

from __future__ import annotations

import asyncio

import pytest

from lightrag.exceptions import PipelineCancelledException
from lightrag.llm.fallback import with_llm_fallback
from lightrag.llm_roles import _supports_cache_system_prompt

pytestmark = pytest.mark.offline


class Candidate:
    """A model function that records its calls and answers or raises."""

    def __init__(self, name, *, answer=None, error=None):
        self.__qualname__ = name
        self.answer = answer
        self.error = error
        self.calls: list[tuple[tuple, dict]] = []

    async def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.error is not None:
            raise self.error
        return self.answer


def test_failed_primary_falls_back_with_the_same_arguments(lightrag_log_records):
    primary = Candidate("primary", error=ConnectionError("primary is down"))
    backup = Candidate("backup", answer="backup answer")
    chain = with_llm_fallback(primary, backup)

    result = asyncio.run(chain("question", system_prompt="sys", hashing_kv="kv"))

    assert result == "backup answer"
    expected_call = (("question",), {"system_prompt": "sys", "hashing_kv": "kv"})
    assert primary.calls == [expected_call]
    assert backup.calls == [expected_call]
    warnings = [
        r.getMessage() for r in lightrag_log_records if r.levelname == "WARNING"
    ]
    assert any(
        "primary failed (ConnectionError: primary is down); trying backup" in m
        for m in warnings
    )


def test_last_error_is_raised_unchanged_with_earlier_failures_as_notes():
    first = Candidate("first", error=TimeoutError("first timed out"))
    second = Candidate("second", error=ConnectionError("second refused"))
    third_error = KeyError("third broke")
    third = Candidate("third", error=third_error)

    with pytest.raises(KeyError) as raised:
        asyncio.run(with_llm_fallback(first, second, third)("q"))

    assert raised.value is third_error
    assert raised.value.__notes__ == [
        "LLM fallback: first failed first (TimeoutError: first timed out)",
        "LLM fallback: second failed first (ConnectionError: second refused)",
    ]


@pytest.mark.parametrize(
    ("error", "should_fallback"),
    [
        pytest.param(PipelineCancelledException(), None, id="user-cancel-default"),
        pytest.param(
            ValueError("bad request"),
            lambda e: isinstance(e, ConnectionError),
            id="custom-predicate-declines",
        ),
    ],
)
def test_declined_error_is_raised_without_calling_the_fallback(error, should_fallback):
    primary = Candidate("primary", error=error)
    backup = Candidate("backup", answer="never")
    kwargs = {} if should_fallback is None else {"should_fallback": should_fallback}

    with pytest.raises(type(error)) as raised:
        asyncio.run(with_llm_fallback(primary, backup, **kwargs)("q"))

    assert raised.value is error
    assert backup.calls == []


async def _stream(chunks, error_after=None):
    for index, chunk in enumerate(chunks):
        if index == error_after:
            raise ConnectionError("stream dropped")
        yield chunk


async def _collect(stream):
    return [chunk async for chunk in stream]


def test_stream_failing_before_its_first_chunk_falls_back():
    async def primary(prompt, **kwargs):
        return _stream(["never"], error_after=0)

    async def backup(prompt, **kwargs):
        return _stream(["b1", "b2"])

    async def run():
        return await _collect(await with_llm_fallback(primary, backup)("q"))

    assert asyncio.run(run()) == ["b1", "b2"]


def test_stream_failing_after_its_first_chunk_is_raised():
    backup = Candidate("backup", answer="never")

    async def primary(prompt, **kwargs):
        return _stream(["p1", "p2"], error_after=1)

    received: list[str] = []

    async def run():
        stream = await with_llm_fallback(primary, backup)("q")
        async for chunk in stream:
            received.append(chunk)

    with pytest.raises(ConnectionError, match="stream dropped"):
        asyncio.run(run())
    assert received == ["p1"]
    assert backup.calls == []


def test_cache_system_prompt_reaches_only_functions_that_declare_it():
    seen: dict[str, dict] = {}

    async def openai_like(prompt, **kwargs):
        seen["openai_like"] = kwargs
        raise ConnectionError("down")

    async def anthropic_like(prompt, cache_system_prompt=None, **kwargs):
        seen["anthropic_like"] = {"cache_system_prompt": cache_system_prompt, **kwargs}
        return "ok"

    chain = with_llm_fallback(openai_like, anthropic_like)
    # The role layer's seed gate inspects the signature: the chain must
    # declare the parameter when one of its functions does.
    assert _supports_cache_system_prompt(chain)
    assert not _supports_cache_system_prompt(
        with_llm_fallback(openai_like, openai_like)
    )

    assert asyncio.run(chain("q", cache_system_prompt=True, temperature=0.1)) == "ok"
    assert seen["openai_like"] == {"temperature": 0.1}
    assert seen["anthropic_like"] == {"cache_system_prompt": True, "temperature": 0.1}
