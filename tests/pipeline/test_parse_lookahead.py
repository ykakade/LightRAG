"""Exercise initial routing with real parse workers and a stalled parser."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag.base import DocProcessingStatus, DocStatus
from lightrag.constants import FULL_DOCS_FORMAT_PENDING_PARSE
from lightrag.pipeline import _PipelineMixin

pytestmark = pytest.mark.offline


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_saturated_mineru_allows_native_progress_with_bounded_reads(
    monkeypatch, cancel
):
    # One active, one queued and one deferred MinerU doc. The next native
    # doc must start before the active MinerU call returns. Another blocked
    # MinerU admission must then stop the router reading the rest of the page.
    docs = {
        key: DocProcessingStatus("", 0, f"{key}.pdf", DocStatus.PENDING, "", "")
        for key in ("m0", "m1", "m2", "native", "m3", "m4")
    }
    status = {"history_messages": []}
    release = asyncio.Event()
    native_started = asyncio.Event()
    window_full = asyncio.Event()
    reads = []
    parsed = []

    async def read(key):
        reads.append(key)
        if key == "m3":
            window_full.set()
        if key == "native":
            return {"content": key}
        return {
            "parse_format": FULL_DOCS_FORMAT_PENDING_PARSE,
            "parse_engine": "mineru",
        }

    async def parse(ctx):
        parsed.append(ctx.doc_id)
        if ctx.doc_id == "native":
            native_started.set()
        else:
            await release.wait()
        return SimpleNamespace(to_dict=lambda: {"content": ctx.doc_id})

    monkeypatch.setattr(
        "lightrag.pipeline.get_parser", lambda *a, **kw: SimpleNamespace(parse=parse)
    )
    rag = _PipelineMixin()
    rag.queue_size_parse = rag.queue_size_analyze = rag.queue_size_insert = 1
    rag.max_parallel_parse_native = rag.max_parallel_parse_mineru = 1
    rag.max_parallel_analyze = rag.max_parallel_insert = 1
    rag.full_docs = SimpleNamespace(get_by_id=read)
    rag.doc_status = SimpleNamespace(get_by_id=AsyncMock(return_value=None))
    rag._upsert_doc_status_transition = AsyncMock()
    # End successful documents at the duplicate check, before analysis.
    rag._mark_duplicate_after_parse = AsyncMock(return_value=True)
    rag._mark_doc_cancelled_in_stage = AsyncMock()
    rag._pipeline_feeder = AsyncMock()
    batch = asyncio.create_task(
        rag._run_pipeline_batch(
            docs,
            pipeline_status=status,
            pipeline_status_lock=asyncio.Lock(),
            ingress=None,
        )
    )
    try:
        await asyncio.wait_for(
            asyncio.gather(native_started.wait(), window_full.wait()), 3
        )
        assert "m4" not in reads
        assert parsed == ["m0", "native"]
        rag._pipeline_feeder.assert_not_awaited()
        status["cancellation_requested"] = cancel
    finally:
        release.set()
        await asyncio.wait_for(batch, 3)

    rag._pipeline_feeder.assert_awaited_once()
    cancelled = [
        call.kwargs["doc_id"]
        for call in rag._mark_doc_cancelled_in_stage.await_args_list
    ]
    slow = [key for key in docs if key != "native"]
    if cancel:
        assert parsed == ["m0", "native"]
        assert cancelled == slow
    else:
        assert cancelled == []
        assert [key for key in parsed if key != "native"] == slow
        assert rag._mark_duplicate_after_parse.await_count == len(docs)
