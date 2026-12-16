# OpenTelemetry Tracing

LightRAG can emit [OpenTelemetry](https://opentelemetry.io/) spans for HTTP
requests, queries, document processing, and every LLM, embedding, and rerank
call. Send them to any OTLP backend (Jaeger, Grafana Tempo, Honeycomb, Datadog,
an OpenTelemetry Collector) to see where a slow query or a slow document spends
its time. You can also use them to follow one upload from the HTTP request to
the provider calls it caused.

Tracing is off by default. When it is off, the instrumentation does not export
anything.

## LightRAG Server

Install the `observability` extra. The official Docker images already include
it.

```bash
pip install "lightrag-hku[api,observability]"
```

Enable tracing and point the exporter at your collector:

```bash
ENABLE_TRACING=true
OTEL_SERVICE_NAME=lightrag-server              # default: lightrag-server
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
```

The server reads the standard OpenTelemetry SDK variables:

| Variable | Effect |
| --- | --- |
| `OTEL_TRACES_EXPORTER` | `otlp` (default, OTLP over HTTP/protobuf), `console` (prints spans to stdout), or `none` (records spans without exporting them). |
| `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, `OTEL_EXPORTER_OTLP_HEADERS`, ... | Where to send spans, and the auth headers to send with them. |
| `OTEL_SERVICE_NAME`, `OTEL_RESOURCE_ATTRIBUTES` | Service name and resource attributes. |
| `OTEL_TRACES_SAMPLER`, `OTEL_TRACES_SAMPLER_ARG` | Sampling, for example `parentbased_traceidratio` with `0.1`. |

If the SDK or the OTLP exporter is not installed, the server logs a warning and
runs without tracing.

To try it locally, run Jaeger and open <http://localhost:16686>:

```bash
docker run --rm -p 16686:16686 -p 4318:4318 jaegertracing/all-in-one
```

### HTTP requests

Each request gets a `SERVER` span named `<METHOD> <route template>`, for
example `POST /query` or `DELETE /documents/{doc_id}`. The span:

- continues the trace of an incoming W3C `traceparent` header, so a client or
  gateway that traces its own calls sees LightRAG inside its trace;
- records `http.request.method`, `http.route`, `url.path`, and
  `http.response.status_code`, and is marked as an error for 5xx responses;
- covers the whole middleware stack, so requests that auth, admission control,
  or body limits refuse are traced too.

The response carries the trace id in an `X-Trace-Id` header (exposed to CORS
clients). Use it to look up the trace of a request a user reports.

## Embedded use (Python API)

LightRAG uses the OpenTelemetry API only. It never installs a tracer provider
itself unless the server's `ENABLE_TRACING` path does it. When your application
configures a provider, LightRAG's spans join your traces:

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
trace.set_tracer_provider(provider)

# ... build LightRAG as usual; rag.aquery(...) and rag.ainsert(...) now emit spans
```

## Spans

| Span | Where | Attributes |
| --- | --- | --- |
| `lightrag.query` | `aquery_llm` (also behind `aquery` and `/query`) | `lightrag.query.mode`, `.top_k`, `.chunk_top_k`, `.stream`, `.enable_rerank`, `.only_need_context` |
| `lightrag.query.data` | `aquery_data` (`/query/data`) | same as above |
| `lightrag.query.kg`, `lightrag.query.naive` | Graph-mode and naive retrieval | same as above |
| `lightrag.query.keywords` | Keyword extraction (LLM call or keywords given by the caller) | |
| `lightrag.query.context` | Building the graph and chunk context | |
| `lightrag.query.rerank` | `apply_rerank_if_enabled` | `lightrag.rerank.enabled`, `.documents`, `.top_n` |
| `lightrag.document.parse` | Parser stage of the pipeline | `lightrag.doc_id`, `lightrag.file_path`, `lightrag.track_id`, `lightrag.parse.engine` |
| `lightrag.document.analyze` | Multimodal analysis stage | `lightrag.doc_id`, `lightrag.file_path` |
| `lightrag.document.process` | Chunking, extraction, merge, and storage writes for one document | `lightrag.doc_id`, `lightrag.file_path`, `lightrag.track_id` |
| `lightrag.document.extract` | Entity and relation extraction | `lightrag.chunks` |
| `lightrag.document.merge` | Merging extracted nodes and edges into the graph | `lightrag.doc_id`, `lightrag.chunk_results` |
| `lightrag.call` | Every call through a role LLM, embedding, or rerank queue | `lightrag.queue.name`, `lightrag.queue.group`, `lightrag.queue.wait_ms` |

`lightrag.queue.wait_ms` is how long the call waited for a free worker in its
concurrency queue (`MAX_ASYNC`, `EMBEDDING_FUNC_MAX_ASYNC`, ...). The span
duration is the provider call itself. A high wait with a short call means the
queue limit, not the provider, is the bottleneck.

A failed operation is marked as an error and has the exception recorded on its
span. A cancelled operation (for example a cancelled pipeline) gets
`lightrag.cancelled=true` instead.

Example: one document and one `mix` query:

```text
lightrag.document.parse              doc_id=doc-3c9b...  parse.engine=passthrough
lightrag.document.analyze            doc_id=doc-3c9b...
lightrag.document.process            doc_id=doc-3c9b...
  lightrag.document.extract          chunks=1
    lightrag.call                    queue.name="extract LLM func"
  lightrag.document.merge            doc_id=doc-3c9b...
  lightrag.call                      queue.name="Embedding func"
POST /query/data
  lightrag.query.data                query.mode=mix
    lightrag.query.kg                query.mode=mix
      lightrag.query.keywords
        lightrag.call                queue.name="keyword LLM func"
      lightrag.query.context
        lightrag.call                queue.name="Embedding func"
```

## What is not traced

- **No content.** Span attributes never carry document text, chunks, prompts,
  queries, or LLM output. They carry only ids, file paths, counts, modes, and
  timings. Use Langfuse (also in the `observability` extra) to record prompts
  and completions.
- **Pipeline stages are separate traces.** The pipeline runs its parse, analyze,
  and process stages in separate background workers, after the upload request
  has returned. Each stage therefore starts its own trace. Filter on
  `lightrag.doc_id` or `lightrag.track_id` (the `track_id` the upload response
  returns) to collect one document's stages.
- **Streaming answers.** With `stream=true`, the `lightrag.query` span ends when
  the stream is handed back, before the last token is sent. The HTTP span still
  covers the whole streamed response.
- **Gunicorn.** Each worker exports its own spans. The SDK's batch processor
  restarts its export thread in each forked worker.
