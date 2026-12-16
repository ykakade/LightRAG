"""Per-stage latency of one query, reported when ``QueryParam.include_timings``.

``aquery_data`` and ``aquery_llm`` open a recorder with ``record_query_timings``
and attach its report as ``metadata["timings"]``. The query code marks its
stages with ``timed_stage`` (or ``begin_stage`` / ``end_stage`` where a block
has early returns) and its LLM cache hits with ``mark_cache_hit``. With no
recorder open, each of those is one ``ContextVar.get()`` and does nothing.

Rules for callers:

- Stages are exclusive: a stage that ends inside another stage of the same
  task is subtracted from it, so ``sum(stages_ms) + unattributed_ms`` equals
  ``total_ms``. Nest stages only where they run sequentially. A stage that
  runs in a task spawned inside another stage (``asyncio.gather``) is still
  recorded but not subtracted, since concurrent children overlap.
- A stage that runs more than once adds up under one name.
- A stage that never ran is absent from the report, not reported as 0.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import time
from contextlib import contextmanager
from typing import Any, Awaitable, Callable, Iterator, TypeVar

__all__ = [
    "QueryTimings",
    "begin_stage",
    "end_stage",
    "mark_cache_hit",
    "record_query_timings",
    "reports_query_timings",
    "timed_stage",
]

_F = TypeVar("_F", bound=Callable[..., Awaitable[Any]])

# Module-level so tests can drive a fake clock without patching ``time``.
_now = time.perf_counter


def _current_task() -> asyncio.Task | None:
    try:
        return asyncio.current_task()
    except RuntimeError:  # no running event loop
        return None


class QueryTimings:
    """Stage durations and LLM cache hits of one query."""

    def __init__(self) -> None:
        self._started = _now()
        self._finished: float | None = None
        self._stages: dict[str, float] = {}
        self._cache_hits: list[str] = []

    def reserve(self, stage: str) -> None:
        self._stages.setdefault(stage, 0.0)

    def add(self, stage: str, seconds: float) -> None:
        self._stages[stage] = self._stages.get(stage, 0.0) + seconds

    def mark_cache_hit(self, step: str) -> None:
        if step not in self._cache_hits:
            self._cache_hits.append(step)

    def finish(self) -> None:
        """Fix ``total_ms``. Later calls keep the first end time."""
        if self._finished is None:
            self._finished = _now()

    def to_dict(self) -> dict[str, Any]:
        """The report: ``total_ms``, ``stages_ms`` (in the order the stages
        first ran), ``unattributed_ms`` and ``cache_hits``."""
        end = self._finished if self._finished is not None else _now()
        total = end - self._started
        attributed = sum(self._stages.values())
        return {
            "total_ms": _ms(total),
            "stages_ms": {name: _ms(sec) for name, sec in self._stages.items()},
            "unattributed_ms": _ms(max(total - attributed, 0.0)),
            "cache_hits": list(self._cache_hits),
        }


def _ms(seconds: float) -> float:
    return round(max(seconds, 0.0) * 1000.0, 1)


class _OpenStage:
    __slots__ = ("name", "recorder", "started", "child_seconds", "parent", "token")

    def __init__(
        self,
        name: str,
        recorder: QueryTimings,
        parent: "_OpenStage | None",
    ) -> None:
        self.name = name
        self.recorder = recorder
        self.started = _now()
        self.child_seconds = 0.0
        self.parent = parent
        self.token: contextvars.Token | None = None


_RECORDER: contextvars.ContextVar[QueryTimings | None] = contextvars.ContextVar(
    "lightrag_query_timings", default=None
)
# The innermost open stage, with the task that opened it: a stage subtracts
# itself from its parent only when both run in the same task.
_OPEN_STAGE: contextvars.ContextVar[tuple[_OpenStage, Any] | None] = (
    contextvars.ContextVar("lightrag_query_timings_open_stage", default=None)
)


@contextmanager
def record_query_timings(enabled: bool) -> Iterator[QueryTimings | None]:
    """Open a recorder for the block when ``enabled``; yield it, or None.

    The recorder is finished when the block exits. Read its report after the
    block, or call ``finish()`` first when the report is built inside it.
    """
    if not enabled:
        yield None
        return
    recorder = QueryTimings()
    token = _RECORDER.set(recorder)
    stage_token = _OPEN_STAGE.set(None)
    try:
        yield recorder
    finally:
        recorder.finish()
        _OPEN_STAGE.reset(stage_token)
        _RECORDER.reset(token)


def begin_stage(name: str) -> _OpenStage | None:
    """Start timing ``name``. Pass the handle to ``end_stage`` in the same task.

    Returns None, and costs one lookup, when no recorder is open.
    """
    recorder = _RECORDER.get()
    if recorder is None:
        return None
    task = _current_task()
    open_parent = _OPEN_STAGE.get()
    parent = None
    if open_parent is not None and open_parent[1] is task:
        parent = open_parent[0]
    # Reserve the slot now, so the report lists stages in the order they began.
    recorder.reserve(name)
    stage = _OpenStage(name, recorder, parent)
    stage.token = _OPEN_STAGE.set((stage, task))
    return stage


def end_stage(stage: _OpenStage | None) -> None:
    """Stop timing a stage from ``begin_stage``. None and a second call are no-ops."""
    if stage is None or stage.token is None:
        return
    elapsed = _now() - stage.started
    try:
        _OPEN_STAGE.reset(stage.token)
    except ValueError:
        # Ended in another context than it began in. The durations are still
        # recorded; only that context's open-stage marker is left as it is.
        pass
    stage.token = None
    stage.recorder.add(stage.name, max(elapsed - stage.child_seconds, 0.0))
    if stage.parent is not None:
        stage.parent.child_seconds += elapsed


@contextmanager
def timed_stage(name: str) -> Iterator[None]:
    """Time the block as stage ``name`` (see the module docstring)."""
    stage = begin_stage(name)
    try:
        yield
    finally:
        end_stage(stage)


def mark_cache_hit(step: str) -> None:
    """Record that ``step`` (``"keywords"``, ``"answer"``) came from the LLM cache."""
    recorder = _RECORDER.get()
    if recorder is not None:
        recorder.mark_cache_hit(step)


def reports_query_timings(method: _F) -> _F:
    """Decorate a ``LightRAG`` query method that returns a result dict.

    The method takes the query as its first argument after ``self`` and its
    ``QueryParam`` as the second (positional or ``param=``). When
    ``param.include_timings`` is set, the call runs under a recorder and the
    returned dict gets ``metadata["timings"]``. Otherwise nothing is recorded.
    """

    @functools.wraps(method)
    async def wrapper(self: Any, query: Any, *args: Any, **kwargs: Any) -> Any:
        param = kwargs["param"] if "param" in kwargs else (args[0] if args else None)
        if not getattr(param, "include_timings", False):
            return await method(self, query, *args, **kwargs)
        with record_query_timings(True) as recorder:
            result = await method(self, query, *args, **kwargs)
        if isinstance(result, dict) and recorder is not None:
            metadata = result.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
                result["metadata"] = metadata
            metadata["timings"] = recorder.to_dict()
        return result

    return wrapper  # type: ignore[return-value]
