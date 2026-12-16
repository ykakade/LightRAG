"""The per-stage query latency recorder (``lightrag.query_timings``).

A fake clock replaces the module's ``_now`` so every duration is exact and
nothing waits on real time.
"""

import asyncio
from types import SimpleNamespace

import pytest

import lightrag.query_timings as qt
from lightrag.base import QueryParam

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr(qt, "_now", fake)
    return fake


async def test_nested_stage_is_subtracted_and_the_rest_is_unattributed(clock):
    with qt.record_query_timings(True) as recorder:
        clock.advance(0.004)  # before any stage: unattributed
        with qt.timed_stage("context_build"):
            clock.advance(0.010)
            with qt.timed_stage("rerank"):
                clock.advance(0.250)
            clock.advance(0.020)
        # A repeated stage adds up under its name.
        with qt.timed_stage("context_build"):
            clock.advance(0.003)
        qt.mark_cache_hit("keywords")
        qt.mark_cache_hit("keywords")

    report = recorder.to_dict()
    # Rerank is NOT counted again inside context_build, and the stages are
    # listed in the order they began although rerank ended first.
    assert report["stages_ms"] == {"context_build": 33.0, "rerank": 250.0}
    assert list(report["stages_ms"]) == ["context_build", "rerank"]
    assert report["unattributed_ms"] == 4.0
    assert report["total_ms"] == 287.0
    assert report["cache_hits"] == ["keywords"]
    # The block has exited: the total no longer moves.
    clock.advance(5)
    assert recorder.to_dict()["total_ms"] == 287.0


async def test_a_stage_in_a_gathered_task_is_not_subtracted_from_its_parent(clock):
    async def branch(name: str, seconds: float) -> None:
        with qt.timed_stage(name):
            clock.advance(seconds)

    with qt.record_query_timings(True) as recorder:
        with qt.timed_stage("kg_search"):
            # Gathered tasks run in a copy of the context and may overlap, so
            # subtracting them could drive the parent below zero.
            await asyncio.gather(branch("a", 0.030), branch("b", 0.040))

    stages = recorder.to_dict()["stages_ms"]
    assert stages == {"kg_search": 70.0, "a": 30.0, "b": 40.0}


async def test_begin_end_survives_an_early_return_and_a_second_end(clock):
    async def build(drop_all: bool) -> str | None:
        stage = qt.begin_stage("context_build")
        clock.advance(0.012)
        if drop_all:
            qt.end_stage(stage)
            return None
        clock.advance(0.008)
        qt.end_stage(stage)
        qt.end_stage(stage)  # a second end is a no-op
        clock.advance(0.5)
        return "ctx"

    with qt.record_query_timings(True) as early:
        assert await build(drop_all=True) is None
    with qt.record_query_timings(True) as full:
        assert await build(drop_all=False) == "ctx"

    assert early.to_dict()["stages_ms"] == {"context_build": 12.0}
    assert full.to_dict()["stages_ms"] == {"context_build": 20.0}
    assert full.to_dict()["unattributed_ms"] == 500.0


async def test_without_a_recorder_nothing_is_recorded(clock):
    with qt.record_query_timings(False) as recorder:
        assert recorder is None
        assert qt.begin_stage("kg_search") is None
        with qt.timed_stage("kg_search"):
            clock.advance(1)
        qt.mark_cache_hit("answer")
    # Nothing leaked into a recorder opened afterwards.
    with qt.record_query_timings(True) as later:
        pass
    assert later.to_dict()["stages_ms"] == {}
    assert later.to_dict()["cache_hits"] == []


class _Rag:
    def __init__(self, clock: _Clock, result: dict) -> None:
        self.clock = clock
        self.result = result

    @qt.reports_query_timings
    async def aquery_data(self, query, param=QueryParam()):
        with qt.timed_stage("kg_search"):
            self.clock.advance(0.040)
        return dict(self.result)


@pytest.mark.parametrize(
    ("call", "enabled"),
    [
        ("positional", True),
        ("keyword", True),
        ("keyword", False),
        ("default", False),
    ],
)
async def test_decorator_attaches_timings_only_when_requested(clock, call, enabled):
    rag = _Rag(clock, {"status": "success", "metadata": {"query_mode": "mix"}})
    param = QueryParam(include_timings=enabled)
    if call == "positional":
        result = await rag.aquery_data("q", param)
    elif call == "keyword":
        result = await rag.aquery_data("q", param=param)
    else:
        result = await rag.aquery_data("q")

    if enabled:
        assert result["metadata"]["query_mode"] == "mix"
        assert result["metadata"]["timings"]["stages_ms"] == {"kg_search": 40.0}
    else:
        assert result["metadata"] == {"query_mode": "mix"}


async def test_decorator_adds_metadata_to_a_result_without_it(clock):
    rag = _Rag(clock, {"status": "success", "metadata": None})
    result = await rag.aquery_data("q", param=SimpleNamespace(include_timings=True))
    assert result["metadata"]["timings"]["total_ms"] == 40.0
