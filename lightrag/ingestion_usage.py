"""Per-attempt token accounting across the ingestion pipeline's async workers."""

from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from lightrag.utils import TokenTracker

_DOCUMENT: ContextVar[dict[str, _Stage] | None] = ContextVar(
    "ingestion_usage", default=None
)
_CALL: ContextVar[_Call | None] = ContextVar("ingestion_call", default=None)


class _Stage:
    def __init__(self, tracker: TokenTracker):
        self.tracker = tracker
        self.unreported_calls = 0

    def snapshot(self) -> dict[str, int]:
        return {**self.tracker.get_usage(), "unreported_calls": self.unreported_calls}


class _Call:
    """Each invocation may produce zero, one or several provider reports."""

    def __init__(self, name: str, stage: _Stage):
        self.name = name
        self.stage = stage
        self.reported = False
        # An in-flight call is still unreported if a sibling fails and the
        # pipeline snapshots the attempt before cancellation has settled.
        stage.unreported_calls += 1

    def add_usage(self, counts: dict) -> None:
        # A malformed usage payload must not turn a successful response
        # into a retry or partially mutate the accumulated counts.
        if (
            not counts
            or any(
                value is not None and (not isinstance(value, int) or value < 0)
                for value in counts.values()
            )
            or all(
                counts.get(key) is None
                for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            )
        ):
            return
        self.stage.tracker.add_usage(counts)
        if not self.reported:
            self.stage.unreported_calls -= 1
            self.reported = True


@asynccontextmanager
async def document_usage():
    """Collect only the current document's process stage and its child tasks."""
    from lightrag.utils import TokenTracker

    stages = {
        name: _Stage(TokenTracker())
        for name in ("extraction", "gleaning", "merge_summary", "embedding")
    }

    def snapshot():
        report = {name: stage.snapshot() for name, stage in stages.items()}
        # Deferred vector stores can flush several documents together. The
        # provider gives one batch count, with no per-vector breakdown.
        return {
            **report,
            "embedding": {**report["embedding"], "attribution": "calling_attempt"},
        }

    token = _DOCUMENT.set(stages)
    try:
        yield snapshot
    finally:
        _DOCUMENT.reset(token)


@contextmanager
def usage_call(stage: str | None):
    """Keep per-call state isolated across concurrent chunks and documents."""
    document = _DOCUMENT.get()
    if document is None or stage is None:
        yield
        return
    token = _CALL.set(_Call(stage, document[stage]))
    try:
        yield
    finally:
        _CALL.reset(token)


class _CombinedTracker:
    def __init__(self, caller, call):
        self.caller = caller
        self.call = call

    def add_usage(self, counts):
        self.call.add_usage(counts)
        self.caller.add_usage(counts)


def ingestion_tracker(token_tracker: Any = None) -> Any:
    """Let a completion binding report to ingestion alongside its caller."""
    call = _CALL.get()
    if call is None or call.name == "embedding":
        return token_tracker
    return call if token_tracker is None else _CombinedTracker(token_tracker, call)


def record_embedding_tokens(tokens: int) -> None:
    call = _CALL.get()
    if call is not None and call.name == "embedding":
        call.add_usage({"prompt_tokens": tokens})
