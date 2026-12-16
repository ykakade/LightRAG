"""Fall back to another LLM function when one fails.

:func:`with_llm_fallback` chains model functions into one function with the
usual model-function signature, so it can be used as ``llm_model_func`` or as
``RoleLLMConfig(func=...)``. The design notes (timeout budget, cache, why the
last error is the one raised) are in ``docs/design/LLMFallback.md``.
"""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator
from typing import Any, Callable

from lightrag.exceptions import PipelineCancelledException
from lightrag.utils import logger

__all__ = ["default_should_fallback", "with_llm_fallback"]

_CACHE_SYSTEM_PROMPT = "cache_system_prompt"


def default_should_fallback(error: BaseException) -> bool:
    """Fall back on every ``Exception`` except a user cancellation.

    ``asyncio.CancelledError`` is not an ``Exception``, so it never reaches
    this check and is always raised at once.
    """
    return isinstance(error, Exception) and not isinstance(
        error, PipelineCancelledException
    )


def _candidate_name(func: Callable[..., object]) -> str:
    inner = getattr(func, "func", func)  # unwrap functools.partial
    return getattr(inner, "__qualname__", None) or repr(inner)


def _declares_cache_system_prompt(func: Callable[..., object]) -> bool:
    try:
        return _CACHE_SYSTEM_PROMPT in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


async def _chain_stream(
    first_chunk: Any, stream: AsyncIterator[Any]
) -> AsyncIterator[Any]:
    yield first_chunk
    async for chunk in stream:
        yield chunk


def with_llm_fallback(
    primary: Callable[..., object],
    *fallbacks: Callable[..., object],
    should_fallback: Callable[[BaseException], bool] = default_should_fallback,
) -> Callable[..., object]:
    """Return a model function that tries ``primary``, then each fallback.

    Rules for callers:

    - Every candidate gets the same positional and keyword arguments,
      ``hashing_kv`` and the role's model kwargs included. Bind a candidate's
      own settings (model, host, API key) with ``functools.partial`` or a
      small wrapper; do not rely on ``llm_model_kwargs`` for them.
    - ``cache_system_prompt`` is passed only to the candidates that declare
      that parameter, so a role's prompt-cache seed still reaches an
      Anthropic or Bedrock candidate and never leaks into another SDK call.
    - A streamed answer falls back only when the stream fails before its
      first chunk. Once a chunk has been returned, a later failure is raised.
    - When ``should_fallback(error)`` is false, or the last candidate fails,
      that error is raised unchanged, so callers still classify it by type.
      The earlier failures are added to it as exception notes.
    - The role queue's execution limit covers the whole chain, not each
      candidate: see ``docs/design/LLMFallback.md``.
    """
    candidates = (primary, *fallbacks)
    if not fallbacks:
        raise ValueError("with_llm_fallback needs at least one fallback function")
    for candidate in candidates:
        if not callable(candidate):
            raise TypeError(
                f"with_llm_fallback expects callables, got {type(candidate)!r}"
            )
    declares_cache = tuple(_declares_cache_system_prompt(c) for c in candidates)
    names = tuple(_candidate_name(c) for c in candidates)

    async def llm_with_fallback(*args: Any, **kwargs: Any) -> Any:
        cache_flag_set = _CACHE_SYSTEM_PROMPT in kwargs
        cache_flag = kwargs.pop(_CACHE_SYSTEM_PROMPT, None)
        earlier_failures: list[str] = []
        last_index = len(candidates) - 1
        for index, candidate in enumerate(candidates):
            call_kwargs = dict(kwargs)
            if cache_flag_set and declares_cache[index]:
                call_kwargs[_CACHE_SYSTEM_PROMPT] = cache_flag
            try:
                result = await candidate(*args, **call_kwargs)
                if isinstance(result, AsyncIterator):
                    # Pull the first chunk here, so a stream that cannot
                    # start still falls back to the next candidate.
                    try:
                        first_chunk = await anext(result)
                    except StopAsyncIteration:
                        return _empty_stream()
                    result = _chain_stream(first_chunk, result)
                if earlier_failures:
                    logger.info(
                        f"LLM fallback: {names[index]} answered after "
                        f"{len(earlier_failures)} failed candidate(s)"
                    )
                return result
            except Exception as error:
                if index == last_index or not should_fallback(error):
                    for note in earlier_failures:
                        error.add_note(note)
                    raise
                summary = f"{type(error).__name__}: {error}"
                earlier_failures.append(
                    f"LLM fallback: {names[index]} failed first ({summary})"
                )
                logger.warning(
                    f"LLM fallback: {names[index]} failed ({summary}); "
                    f"trying {names[index + 1]}"
                )
        raise AssertionError("unreachable")  # pragma: no cover

    if any(declares_cache):
        # Declare the parameter, so the role layer's
        # {ROLE}_LLM_CACHE_SYSTEM_PROMPT seed is not dropped for the chain.
        llm_with_fallback.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
            [
                inspect.Parameter("args", inspect.Parameter.VAR_POSITIONAL),
                inspect.Parameter(
                    _CACHE_SYSTEM_PROMPT,
                    inspect.Parameter.KEYWORD_ONLY,
                    default=None,
                ),
                inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD),
            ]
        )
    llm_with_fallback.__qualname__ = f"with_llm_fallback({', '.join(names)})"
    return llm_with_fallback


async def _empty_stream() -> AsyncIterator[Any]:
    return
    yield  # pragma: no cover - makes this an async generator
