"""Optional OpenTelemetry tracing for LightRAG.

LightRAG emits spans through the OpenTelemetry API when the
``opentelemetry-api`` package is installed (it ships with the
``observability`` extra). Without a configured tracer provider the API hands
out non-recording spans, so the instrumentation costs a context-manager entry
per traced call and nothing is exported. Two ways to turn it on:

* Embedded use: configure a tracer provider in the host application (any
  OpenTelemetry SDK setup). LightRAG's spans join the host's traces.
* LightRAG Server: set ``ENABLE_TRACING=true``. The server calls
  :func:`configure_tracing`, which installs an SDK tracer provider with an
  OTLP/HTTP exporter (or a console exporter) configured from the standard
  ``OTEL_*`` environment variables, and adds an ASGI middleware that opens one
  server span per HTTP request.

Span attributes never carry document text, prompts, queries or LLM output:
only identifiers, counts, modes and timings. See ``docs/Tracing.md``.
"""

from __future__ import annotations

import functools
import inspect
import logging
import os
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Mapping

# lightrag.utils imports this module, so share its logger by name instead of
# importing it from there.
logger = logging.getLogger("lightrag")

try:  # pragma: no cover - exercised implicitly by the import below
    from opentelemetry import trace as _otel_trace
    from opentelemetry.trace import Status, StatusCode

    _OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    _otel_trace = None
    Status = StatusCode = None
    _OTEL_AVAILABLE = False

INSTRUMENTATION_NAME = "lightrag"

# Types accepted as OpenTelemetry attribute values.
_SCALAR_TYPES = (str, bool, int, float)

_configured_provider: Any = None


def tracing_available() -> bool:
    """Return True when the OpenTelemetry API package can be imported."""
    return _OTEL_AVAILABLE


def _tracer():
    # Resolved per call on purpose: the global provider may be set after
    # this module is imported (by the server or by a host application), and
    # the API's ProxyTracer only delegates to a provider set later when the
    # tracer was fetched through the global helper, which this is.
    return _otel_trace.get_tracer(INSTRUMENTATION_NAME)


def _clean_attributes(attributes: Mapping[str, Any] | None) -> dict[str, Any]:
    """Drop None values and coerce values OpenTelemetry would reject."""
    cleaned: dict[str, Any] = {}
    if not attributes:
        return cleaned
    for key, value in attributes.items():
        if value is None:
            continue
        if isinstance(value, _SCALAR_TYPES):
            cleaned[key] = value
        elif isinstance(value, (list, tuple)) and all(
            isinstance(item, _SCALAR_TYPES) for item in value
        ):
            cleaned[key] = list(value)
        else:
            cleaned[key] = str(value)
    return cleaned


class _NoopSpan:
    """Stand-in yielded when the OpenTelemetry API is not installed."""

    def is_recording(self) -> bool:
        return False

    def set_attribute(self, key: str, value: Any) -> None:
        return None

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        return None


_NOOP_SPAN = _NoopSpan()


@contextmanager
def span(
    name: str,
    attributes: Mapping[str, Any] | None = None,
    *,
    kind: Any = None,
) -> Iterator[Any]:
    """Open a span named ``name`` as the current span for the block.

    An exception leaving the block is recorded on the span, which is marked
    as an error, and then re-raised unchanged. ``asyncio.CancelledError`` is
    recorded as a cancellation, not an error. Yields the span (or a no-op
    stand-in when OpenTelemetry is not installed) so callers can add
    attributes they only learn inside the block.
    """
    if not _OTEL_AVAILABLE:
        yield _NOOP_SPAN
        return
    tracer = _tracer()
    kwargs: dict[str, Any] = {
        "record_exception": False,
        "set_status_on_exception": False,
    }
    if kind is not None:
        kwargs["kind"] = kind
    with tracer.start_as_current_span(name, **kwargs) as current:
        if attributes and current.is_recording():
            current.set_attributes(_clean_attributes(attributes))
        try:
            yield current
        except BaseException as exc:
            _record_exception(current, exc)
            raise


def _record_exception(current: Any, exc: BaseException) -> None:
    if not current.is_recording():
        return
    # Late import keeps asyncio out of the import path of this module's
    # tiny public surface; asyncio is already loaded by any caller anyway.
    import asyncio

    if isinstance(exc, asyncio.CancelledError):
        current.set_attribute("lightrag.cancelled", True)
        return
    current.record_exception(exc)
    current.set_status(Status(StatusCode.ERROR, type(exc).__name__))


def traced(
    name: str,
    attributes: Callable[[inspect.BoundArguments], Mapping[str, Any]] | None = None,
):
    """Decorate an ``async def`` so every call runs inside a span.

    ``attributes`` receives the call's bound arguments (defaults applied) and
    returns the span attributes. It is only evaluated when the span records,
    and a failure inside it is logged at debug level and ignored: tracing must
    never break the traced call.
    """

    def decorator(func):
        if not inspect.iscoroutinefunction(func):
            raise TypeError(f"traced() needs an async function, got {func!r}")
        if not _OTEL_AVAILABLE:
            return func
        signature = inspect.signature(func)

        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            with span(name) as current:
                if attributes is not None and current.is_recording():
                    try:
                        bound = signature.bind_partial(*args, **kwargs)
                        bound.apply_defaults()
                        current.set_attributes(_clean_attributes(attributes(bound)))
                    except Exception as exc:  # pragma: no cover - defensive
                        logger.debug(f"tracing: attributes for {name} failed: {exc}")
                return await func(*args, **kwargs)

        return wrapper

    return decorator


def query_span_attributes(param: Any) -> dict[str, Any]:
    """Span attributes describing a ``QueryParam`` (never the query text)."""
    if param is None:
        return {}
    return {
        "lightrag.query.mode": getattr(param, "mode", None),
        "lightrag.query.top_k": getattr(param, "top_k", None),
        "lightrag.query.chunk_top_k": getattr(param, "chunk_top_k", None),
        "lightrag.query.stream": getattr(param, "stream", None),
        "lightrag.query.enable_rerank": getattr(param, "enable_rerank", None),
        "lightrag.query.only_need_context": getattr(param, "only_need_context", None),
    }


def queue_call_span(queue_name: str, concurrency_group: str | None, queued_s: float):
    """Span for one call a priority-limited queue worker executes.

    Opened inside the enqueuer's context, so the span is a child of whatever
    span was current when the caller submitted the call (a query, a document
    extraction). ``queued_s`` is how long the call waited for a worker.
    """
    return span(
        "lightrag.call",
        {
            "lightrag.queue.name": queue_name,
            "lightrag.queue.group": concurrency_group,
            "lightrag.queue.wait_ms": round(max(queued_s, 0.0) * 1000, 3),
        },
    )


# ---------------------------------------------------------------------------
# Server-side configuration
# ---------------------------------------------------------------------------

_SUPPORTED_EXPORTERS = ("otlp", "console", "none")


def configure_tracing(
    service_name: str | None = None,
    *,
    exporter: str | None = None,
    span_exporter: Any = None,
) -> bool:
    """Install an SDK tracer provider as the global provider.

    Returns True when tracing is configured, False when the OpenTelemetry SDK
    or the requested exporter is not installed (a warning is logged and the
    server keeps running untraced). Calling it again is a no-op.

    ``exporter`` defaults to ``OTEL_TRACES_EXPORTER`` (``otlp`` when unset):
    ``otlp`` sends spans over OTLP/HTTP using the standard
    ``OTEL_EXPORTER_OTLP_*`` variables, ``console`` prints them to stdout and
    ``none`` records spans without exporting them. ``span_exporter`` overrides
    the choice with an exporter instance (used by tests). Sampling follows
    ``OTEL_TRACES_SAMPLER`` / ``OTEL_TRACES_SAMPLER_ARG`` as read by the SDK.
    """
    global _configured_provider
    if _configured_provider is not None:
        return True
    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import (
            BatchSpanProcessor,
            ConsoleSpanExporter,
        )
    except ImportError:
        logger.warning(
            "ENABLE_TRACING is set but the OpenTelemetry SDK is not installed; "
            "tracing is off. Install lightrag-hku[observability]."
        )
        return False

    if span_exporter is None:
        exporter = (
            (exporter or os.environ.get("OTEL_TRACES_EXPORTER") or "otlp")
            .strip()
            .lower()
        )
        # OTEL_TRACES_EXPORTER may list several exporters; use the first one.
        exporter = exporter.split(",")[0].strip()
        if exporter not in _SUPPORTED_EXPORTERS:
            logger.warning(
                f"Unsupported OTEL_TRACES_EXPORTER {exporter!r}; expected one of "
                f"{', '.join(_SUPPORTED_EXPORTERS)}. Tracing is off."
            )
            return False
        if exporter == "otlp":
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    OTLPSpanExporter,
                )
            except ImportError:
                logger.warning(
                    "ENABLE_TRACING is set but opentelemetry-exporter-otlp-proto-http "
                    "is not installed; tracing is off. Install "
                    "lightrag-hku[observability]."
                )
                return False
            span_exporter = OTLPSpanExporter()
        elif exporter == "console":
            span_exporter = ConsoleSpanExporter()
    else:
        exporter = type(span_exporter).__name__

    attributes = {}
    if service_name and not os.environ.get("OTEL_SERVICE_NAME"):
        attributes["service.name"] = service_name
    provider = TracerProvider(resource=Resource.create(attributes))
    if span_exporter is not None:
        provider.add_span_processor(BatchSpanProcessor(span_exporter))
    _otel_trace.set_tracer_provider(provider)
    _configured_provider = provider
    logger.info(f"OpenTelemetry tracing enabled (exporter: {exporter})")
    return True


def shutdown_tracing() -> None:
    """Flush and shut down the provider :func:`configure_tracing` installed."""
    global _configured_provider
    provider = _configured_provider
    if provider is None:
        return
    try:
        provider.shutdown()
    except Exception as exc:  # pragma: no cover - exporter dependent
        logger.warning(f"Tracing shutdown failed: {exc}")


class TracingMiddleware:
    """ASGI middleware that opens a server span for each HTTP request.

    The span continues an incoming W3C ``traceparent`` header, is named
    ``"<METHOD> <route template>"`` once routing has resolved the route (so
    ``/documents/{doc_id}`` is one span name, not one per id), records the
    response status and marks 5xx responses as errors. The response carries
    the trace id in an ``X-Trace-Id`` header so a client can look the request
    up in its tracing backend.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not _OTEL_AVAILABLE:
            await self.app(scope, receive, send)
            return

        from opentelemetry.propagate import extract
        from opentelemetry.trace import SpanKind

        carrier = {
            key.decode("latin-1"): value.decode("latin-1")
            for key, value in scope.get("headers") or []
        }
        method = scope.get("method", "GET")
        path = scope.get("path", "")
        tracer = _tracer()
        with tracer.start_as_current_span(
            method,
            context=extract(carrier),
            kind=SpanKind.SERVER,
            record_exception=False,
            set_status_on_exception=False,
        ) as current:
            recording = current.is_recording()
            trace_id_header: bytes | None = None
            if recording:
                current.set_attributes(
                    {
                        "http.request.method": method,
                        "url.path": path,
                        "url.scheme": scope.get("scheme", "http"),
                    }
                )
                trace_id_header = format(
                    current.get_span_context().trace_id, "032x"
                ).encode("ascii")
            status_code: int | None = None

            async def send_wrapper(message):
                nonlocal status_code
                if message["type"] == "http.response.start":
                    status_code = message["status"]
                    if trace_id_header is not None:
                        headers = list(message.get("headers") or [])
                        headers.append((b"x-trace-id", trace_id_header))
                        message = {**message, "headers": headers}
                await send(message)

            try:
                await self.app(scope, receive, send_wrapper)
            except BaseException as exc:
                if recording:
                    _record_exception(current, exc)
                raise
            finally:
                if recording:
                    route = scope.get("route")
                    template = getattr(route, "path", None)
                    if template:
                        current.set_attribute("http.route", template)
                        current.update_name(f"{method} {template}")
                    if status_code is not None:
                        current.set_attribute("http.response.status_code", status_code)
                        if status_code >= 500:
                            current.set_status(Status(StatusCode.ERROR))
