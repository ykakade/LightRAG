"""Tests for the optional OpenTelemetry tracing in ``lightrag.tracing``.

Spans go to an in-memory exporter through a private tracer provider patched
into ``tracing._tracer``. The global provider is never set here: OpenTelemetry
allows setting it only once per process, and other tests share the process.
"""

import asyncio

import pytest

pytest.importorskip("opentelemetry.sdk")

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)
from opentelemetry.trace import SpanKind, StatusCode  # noqa: E402

from lightrag import tracing  # noqa: E402
from lightrag import utils as lr_utils  # noqa: E402
from lightrag.base import QueryParam  # noqa: E402

pytestmark = pytest.mark.offline


@pytest.fixture
def exporter(monkeypatch):
    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    monkeypatch.setattr(
        tracing, "_tracer", lambda: provider.get_tracer(tracing.INSTRUMENTATION_NAME)
    )
    yield memory
    provider.shutdown()


def _by_name(exporter):
    return {span.name: span for span in exporter.get_finished_spans()}


async def test_traced_sets_attributes_and_records_failures(exporter):
    @tracing.traced(
        "test.query",
        lambda a: {
            **tracing.query_span_attributes(a.arguments["param"]),
            "test.ignored": None,
        },
    )
    async def run(query, param, fail=None):
        if fail is not None:
            raise fail
        return query.upper()

    param = QueryParam(mode="naive", top_k=7, stream=True)
    assert await run("q", param) == "Q"
    ok = exporter.get_finished_spans()[-1]
    assert ok.name == "test.query"
    assert ok.status.status_code is StatusCode.UNSET
    assert ok.attributes["lightrag.query.mode"] == "naive"
    assert ok.attributes["lightrag.query.top_k"] == 7
    assert ok.attributes["lightrag.query.stream"] is True
    assert "test.ignored" not in ok.attributes
    # The query text itself is never an attribute.
    assert "q" not in ok.attributes.values()

    with pytest.raises(ValueError, match="boom"):
        await run("q", param, fail=ValueError("boom"))
    failed = exporter.get_finished_spans()[-1]
    assert failed.status.status_code is StatusCode.ERROR
    assert [event.name for event in failed.events] == ["exception"]

    with pytest.raises(asyncio.CancelledError):
        await run("q", param, fail=asyncio.CancelledError())
    cancelled = exporter.get_finished_spans()[-1]
    assert cancelled.status.status_code is StatusCode.UNSET
    assert cancelled.attributes["lightrag.cancelled"] is True
    assert cancelled.events == ()


async def test_queued_call_span_nests_under_the_caller_span(exporter):
    calls = []

    async def embed(texts):
        with tracing.span("test.provider"):
            calls.append(texts)
        return len(texts)

    wrapped = lr_utils.priority_limit_async_func_call(
        1, queue_name="Embedding func", concurrency_group=None
    )(embed)
    try:
        # Start the persistent worker outside any span, so a call that ran
        # in the worker's own context would have no parent.
        assert await wrapped(["warm"]) == 1
        exporter.clear()
        with tracing.span("test.request"):
            assert await wrapped(["a", "b"]) == 2
    finally:
        await wrapped.shutdown()

    spans = _by_name(exporter)
    request, call, provider = (
        spans["test.request"],
        spans["lightrag.call"],
        spans["test.provider"],
    )
    assert call.parent.span_id == request.context.span_id
    assert provider.parent.span_id == call.context.span_id
    assert call.attributes["lightrag.queue.name"] == "Embedding func"
    assert "lightrag.queue.group" not in call.attributes
    assert call.attributes["lightrag.queue.wait_ms"] >= 0


def test_middleware_continues_incoming_trace_and_names_route(exporter):
    app = FastAPI()

    @app.get("/documents/{doc_id}")
    async def get_document(doc_id: str):
        if doc_id == "broken":
            raise HTTPException(status_code=503, detail="down")
        return {"doc_id": doc_id}

    app.add_middleware(tracing.TracingMiddleware)
    client = TestClient(app)

    incoming_trace = "4bf92f3577b34da6a3ce929d0e0e4736"
    response = client.get(
        "/documents/doc-1",
        headers={"traceparent": f"00-{incoming_trace}-00f067aa0ba902b7-01"},
    )
    assert response.status_code == 200
    assert response.headers["x-trace-id"] == incoming_trace

    span = exporter.get_finished_spans()[-1]
    assert span.kind is SpanKind.SERVER
    assert span.name == "GET /documents/{doc_id}"
    assert format(span.context.trace_id, "032x") == incoming_trace
    assert span.parent.span_id == 0x00F067AA0BA902B7
    assert span.attributes["http.route"] == "/documents/{doc_id}"
    assert span.attributes["url.path"] == "/documents/doc-1"
    assert span.attributes["http.response.status_code"] == 200
    assert span.status.status_code is StatusCode.UNSET

    response = client.get("/documents/broken")
    assert response.status_code == 503
    span = exporter.get_finished_spans()[-1]
    assert span.status.status_code is StatusCode.ERROR
    assert span.parent is None
    assert response.headers["x-trace-id"] == format(span.context.trace_id, "032x")


def test_configure_tracing_rejects_unknown_exporter(monkeypatch):
    monkeypatch.setattr(tracing, "_configured_provider", None)
    set_calls = []
    monkeypatch.setattr(
        tracing._otel_trace, "set_tracer_provider", lambda p: set_calls.append(p)
    )
    assert tracing.configure_tracing(exporter="zipkin") is False
    assert set_calls == []
    assert tracing._configured_provider is None


def test_configure_tracing_installs_provider_once(monkeypatch):
    monkeypatch.setattr(tracing, "_configured_provider", None)
    monkeypatch.delenv("OTEL_SERVICE_NAME", raising=False)
    set_calls = []
    monkeypatch.setattr(
        tracing._otel_trace, "set_tracer_provider", lambda p: set_calls.append(p)
    )
    memory = InMemorySpanExporter()
    assert tracing.configure_tracing("svc-test", span_exporter=memory) is True
    assert tracing.configure_tracing("other", span_exporter=memory) is True
    assert len(set_calls) == 1
    provider = set_calls[0]
    assert provider.resource.attributes["service.name"] == "svc-test"

    provider.get_tracer("t").start_span("s").end()
    tracing.shutdown_tracing()
    assert [span.name for span in memory.get_finished_spans()] == ["s"]
